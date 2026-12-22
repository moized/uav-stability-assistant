"""CLIP-perception hybrid (decision 35): the frozen CLIP image embedding is mapped by an MLP to the planform, and the
same physics and centre-of-gravity steps as the U-Net hybrid turn that planform into a static margin. The CLIP
end-to-end model and this path then share the image encoder, so the difference between them is the physics step.

Planform targets: iha.segment.geometry_from_classes on the true class mask of each training drawing, divided by the
wingspan in pixels (11 dimensionless numbers: fuselage length; for the wing and the horizontal tail the leading
edge at root and tip, the root and tip chords and the semi-span). The MLP follows the end-to-end model's procedure
(iha.end2end): standardised inputs and targets, AdamW, early stopping and the choice among the same regularisation
grid on 10 % of the training geometries held out; seeds 0, 1 and 2. Each seed is compared, record by record, with
the end-to-end model trained with the same seed (results/baselines_v2, _seed1, _seed2).

Run: python -m iha.clip_hybrid --data data/iha_v1 --out results/clip_hybrid_v1
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

FIELDS = [("fus_len", None)] + [(p, a) for p in ("wing", "htail")
                                 for a in ("x_le_root", "chord_root", "x_le_tip", "chord_tip", "semi_span")]
# The end-to-end and U-Net hybrid predictions of the same seed, CLIP loaded with QuickGELU (v3).
PRED_DIRS = {0: "results/baselines_v3", 1: "results/baselines_v3_seed1", 2: "results/baselines_v3_seed2"}


def to_vector(g: dict) -> np.ndarray:
    """A planform in pixels (geometry_from_classes) as 11 numbers divided by the wingspan in pixels."""
    s = g["span_px"]
    return np.array([(g[p] if a is None else getattr(g[p], a)) / s for p, a in FIELDS], dtype=np.float64)


def from_vector(v: np.ndarray) -> dict:
    """The inverse of to_vector with the span set to 1; chords and semi-spans are kept positive."""
    from iha.geometry import Trapezoid
    d = dict(zip(FIELDS, np.asarray(v, dtype=float).tolist()))              # Python floats: the answer is written as JSON
    out = {"fus_len": max(d[("fus_len", None)], 1e-3), "span_px": 1.0}
    for p in ("wing", "htail"):
        out[p] = Trapezoid(d[(p, "x_le_root")], max(d[(p, "chord_root")], 1e-3), d[(p, "x_le_tip")],
                           max(d[(p, "chord_tip")], 1e-3), max(d[(p, "semi_span")], 1e-3))
    return out


def targets(data: Path, records: list, style: str) -> np.ndarray:
    """Planform vectors read from the true masks (NaN rows where the reader fails); one read per drawing."""
    from PIL import Image

    from iha.segment import geometry_from_classes
    seen, Y = {}, []
    for r in records:
        m = r["masks"][style]
        if m not in seen:
            g = geometry_from_classes(np.array(Image.open(data / m)))
            seen[m] = to_vector(g) if g is not None else np.full(len(FIELDS), np.nan)
        Y.append(seen[m])
    return np.stack(Y)


class _Net(nn.Module):
    def __init__(self, d_in: int, d_out: int, hidden: int, p: float):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(p),
                                 nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(p),
                                 nn.Linear(hidden // 2, d_out))

    def forward(self, x):
        return self.net(x)


class PlanformMLP:
    """CLIP embedding -> planform vector, with the end-to-end model's grid, hold-out and early stopping."""

    def __init__(self, seed: int = 0, epochs: int = 400, patience: int = 40, lr: float = 1e-3, batch: int = 128,
                 grid: list | None = None):
        from iha.end2end import GRID
        self.seed, self.epochs, self.patience, self.lr, self.batch = seed, epochs, patience, lr, batch
        self.grid = GRID if grid is None else grid

    def _features(self, E: np.ndarray, cfg: dict, fit: bool = False) -> torch.Tensor:
        if fit:
            self.e_mu = E.mean(0)
            k = cfg["pca"]
            self.V = np.linalg.svd(E - self.e_mu, full_matrices=False)[2][:k].T if k else None
        X = (E - self.e_mu) @ self.V if self.V is not None else E - self.e_mu
        if fit:
            self.x_sd = X.std(0) + 1e-6
        return torch.tensor((X / self.x_sd).astype(np.float32))

    def _train(self, cfg, Xt, yt, Xv, yv):
        torch.manual_seed(self.seed)
        net = _Net(Xt.shape[1], yt.shape[1], cfg["hidden"], cfg["dropout"])
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=cfg["wd"])
        best, best_ep, state, ep = np.inf, -1, None, 0
        for ep in range(self.epochs):
            net.train()
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), self.batch):
                idx = perm[i:i + self.batch]
                loss = nn.functional.mse_loss(net(Xt[idx]), yt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                v = float(nn.functional.l1_loss(net(Xv), yv))
            if v < best - 1e-6:
                best, best_ep = v, ep
                state = {k: t.detach().clone() for k, t in net.state_dict().items()}
            elif ep - best_ep >= self.patience:
                break
        net.load_state_dict(state)
        net.eval()
        return net, best, best_ep, ep + 1

    def fit(self, E: np.ndarray, Y: np.ndarray, groups: list) -> "PlanformMLP":
        rng = np.random.default_rng(self.seed)
        g = np.array(sorted(set(groups)))
        hold = set(rng.choice(g, size=max(1, len(g) // 10), replace=False).tolist())
        va = np.array([x in hold for x in groups])
        self.y_mu, self.y_sd = Y[~va].mean(0), Y[~va].std(0) + 1e-9
        yt = torch.tensor(((Y[~va] - self.y_mu) / self.y_sd).astype(np.float32))
        yv = torch.tensor(((Y[va] - self.y_mu) / self.y_sd).astype(np.float32))
        tried, t0 = [], time.perf_counter()
        for cfg in self.grid:
            Xt = self._features(E[~va], cfg, fit=True)
            Xv = self._features(E[va], cfg)
            net, mae, best_ep, run = self._train(cfg, Xt, yt, Xv, yv)
            tried.append((mae, cfg, net, best_ep, run, self.e_mu, self.V, self.x_sd))
        mae, self.cfg, self.net, best_ep, run, self.e_mu, self.V, self.x_sd = min(tried, key=lambda c: c[0])
        self.fit_info = {"holdout_mae_standardised": mae, "chosen": self.cfg, "best_epoch": best_ep,
                         "epochs_run": run, "n_fit": int((~va).sum()), "n_holdout": int(va.sum()),
                         "grid_holdout_mae": [[c[1], c[0]] for c in tried], "seconds": time.perf_counter() - t0}
        return self

    def predict(self, E: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self.net(self._features(E, self.cfg)).numpy() * self.y_sd + self.y_mu


def margins(records: list, V: np.ndarray, z_ratio: float, style: str) -> dict:
    """Static margin with the formula and with the VLM from predicted planform vectors (as the U-Net hybrid)."""
    from iha.baselines import _cg, perceived_positions, uav_from_perceived
    from iha.classical import analytic_neutral_point, scale_geometry
    from iha.physics import neutral_point
    from iha.text import parse
    out = {k: [] for k in ("formula", "vlm", "x_np_vlm", "x_cg", "mac")}
    vlm = {}
    for r, v in zip(records, V):
        parsed = parse(r["text"])
        G = scale_geometry(from_vector(v), parsed["span"])
        x_cg, mac = _cg(parsed, perceived_positions(G)), G["wing"].mac()
        key = (r["images"][style], parsed["span"])
        if key not in vlm:
            vlm[key] = neutral_point(uav_from_perceived(G, z_ratio))
        x_np_f = analytic_neutral_point(G["wing"], G["htail"])
        out["formula"].append((x_np_f - x_cg) / mac)
        out["vlm"].append((vlm[key] - x_cg) / mac)
        out["x_np_vlm"].append(vlm[key])
        out["x_cg"].append(x_cg)
        out["mac"].append(mac)
    return {k: np.array(v, dtype=float) for k, v in out.items()}


def mask_oracle(data: Path, style: str = "sketch") -> dict:
    """The same steps fed with the planform read from the true masks: the error left when perception is perfect
    (trapezoid fit, assumed tail height and structural positions remain). Checks the chain behind this path."""
    from iha.baselines import load, tail_height_ratio
    z_ratio = tail_height_ratio(load(data, "train"))
    out = {}
    for split in ("test", "ood"):
        recs = load(data, split)
        Y = targets(data, recs, style)
        ok = ~np.isnan(Y).any(axis=1)
        recs = [r for r, o in zip(recs, ok) if o]
        y = np.array([r["static_margin"] for r in recs])
        m = margins(recs, Y[ok], z_ratio, style)
        out[split] = {"n": len(recs), "vlm_sm_medae_pct_mac": float(np.median(np.abs(m["vlm"] - y)) * 100),
                      "formula_sm_medae_pct_mac": float(np.median(np.abs(m["formula"] - y)) * 100)}
    return out


def _pred_column(pred_dir: Path, split: str, style: str, col: str) -> dict:
    with open(pred_dir / f"predictions_{split}_{style}.csv", encoding="utf-8") as fh:
        return {r["id"]: float(r[col]) if r[col] not in ("", "nan") else np.nan for r in csv.DictReader(fh)}


def run(data: Path, out: Path, style: str = "sketch", seeds=(0, 1, 2), n_boot: int = 5000) -> dict:
    from iha.baselines import load, tail_height_ratio
    from iha.end2end import embed
    from iha.eval_claim import reduction
    from iha.stats import boot_ci, boot_ci_median
    torch.set_num_threads(4)
    train = load(data, "train")
    E_tr, _ = embed(data, train, style)
    Y_tr = targets(data, train, style)
    ok = ~np.isnan(Y_tr).any(axis=1)
    z_ratio = tail_height_ratio(train)
    res = {"what": __doc__.split("\n\n")[0], "style": style, "seeds": list(seeds),
           "config": {"data": str(data), "targets": [f"{p}.{a}" if a else p for p, a in FIELDS],
                      "n_train": int(ok.sum()), "n_train_unreadable_masks": int((~ok).sum()),
                      "tail_height_ratio_assumed": z_ratio, "bootstrap": "paired, clustered by geometry_id",
                      "bootstrap_resamples": n_boot},
           "fit": {}, "splits": {}}
    rows = []
    models = {}
    for s in seeds:
        models[s] = PlanformMLP(seed=s).fit(E_tr[ok], Y_tr[ok], [r["geometry_id"] for r, o in zip(train, ok) if o])
        res["fit"][s] = models[s].fit_info
    for split in ("test", "ood"):
        recs = load(data, split)
        E, _ = embed(data, recs, style)
        Y = targets(data, recs, style)
        y = np.array([r["static_margin"] for r in recs])
        groups = np.array([r["geometry_id"] for r in recs])
        x_np, x_cg, mac = (np.array([r[k] for r in recs]) for k in ("x_np", "x_cg", "mac"))
        per_seed = {}
        for s in seeds:
            V = models[s].predict(E)
            m = margins(recs, V, z_ratio, style)
            e2e = _pred_column(Path(PRED_DIRS[s]), split, style, "end2end")
            unet = _pred_column(Path(PRED_DIRS[s]), split, style, "hybrid_unet_vlm")
            p_e2e = np.array([e2e[r["id"]] for r in recs])
            p_unet = np.array([unet[r["id"]] for r in recs])
            rng = np.random.default_rng(0)
            d = {}
            for name, p in (("clip_hybrid_vlm", m["vlm"]), ("clip_hybrid_formula", m["formula"]),
                            ("end2end", p_e2e), ("hybrid_unet_vlm", p_unet)):
                err = np.abs(p - y) * 100
                d[name] = {"sm_medae_pct_mac": float(np.median(err)), "sm_mae_pct_mac": float(err.mean()),
                           "sm_medae_95ci": boot_ci_median(err, rng, 2000, groups),
                           "sm_mae_95ci": boot_ci(err, rng, 2000, groups),
                           "stable_acc": float(((p > 0) == (y > 0)).mean())}
            err_e2e = np.abs(p_e2e - y) * 100
            for name in ("clip_hybrid_vlm", "clip_hybrid_formula"):
                p = m["vlm"] if name.endswith("vlm") else m["formula"]
                d[name]["reduction_vs_end2end"] = reduction(np.abs(p - y) * 100, err_e2e,
                                                            np.random.default_rng(0), n_boot, groups)
            # Stage-wise: how well CLIP reads the planform (true values from the record).
            d["perception"] = {"mac_rel_error_median_pct": float(np.median(np.abs(m["mac"] / mac - 1)) * 100),
                               "np_error_median_pct_mac": float(np.median(np.abs(m["x_np_vlm"] - x_np) / mac) * 100),
                               "np_bias_median_pct_mac": float(np.median((m["x_np_vlm"] - x_np) / mac) * 100),
                               "cg_error_median_pct_mac": float(np.median(np.abs(m["x_cg"] - x_cg) / mac) * 100),
                               "target_mae_standardised": float(np.nanmean(np.abs((V - Y) / models[s].y_sd)))}
            per_seed[s] = d
            for r, a, b, c, n_, g_ in zip(recs, m["vlm"], m["formula"], m["x_np_vlm"], m["x_cg"], m["mac"]):
                rows.append([split, s, r["id"], r["geometry_id"], r["static_margin"], a, b, e2e[r["id"]],
                             unet[r["id"]], r["x_np"], c, r["x_cg"], n_, r["mac"], g_])
        summ = {}
        for name in ("clip_hybrid_vlm", "clip_hybrid_formula", "end2end", "hybrid_unet_vlm"):
            v = [per_seed[s][name]["sm_medae_pct_mac"] for s in seeds]
            summ[name] = {"sm_medae_mean": float(np.mean(v)), "sm_medae_sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}
        for name in ("clip_hybrid_vlm", "clip_hybrid_formula"):
            v = [per_seed[s][name]["reduction_vs_end2end"]["reduction"] for s in seeds]
            summ[name]["reduction_vs_end2end_mean"] = float(np.mean(v))
            summ[name]["reduction_vs_end2end_range"] = [float(min(v)), float(max(v))]
        res["splits"][split] = {"n": len(recs), "per_seed": per_seed, "over_seeds": summ}
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"predictions_{style}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "seed", "id", "geometry_id", "static_margin", "clip_hybrid_vlm", "clip_hybrid_formula",
                    "end2end", "hybrid_unet_vlm", "x_np", "clip_hybrid:x_np_vlm", "x_cg", "clip_hybrid:x_cg", "mac",
                    "clip_hybrid:mac"])
        w.writerows(rows)
    res["mask_oracle"] = mask_oracle(data, style)
    (out / f"summary_{style}.json").write_text(json.dumps(res, indent=1, default=str))
    return res


def relabel_intervals(out: Path, style: str = "sketch") -> dict:
    """Correct the error intervals of a saved run (17 December): stats.boot_ci gives the mean's interval, which the
    run stored as "sm_medae_95ci". Recomputed from the saved predictions: "sm_medae_95ci" is now the median's
    interval and "sm_mae_95ci" the mean's. Medians, accuracies and reductions are unchanged."""
    from iha.stats import boot_ci, boot_ci_median
    f = out / f"summary_{style}.json"
    res = json.loads(f.read_text())
    rows = list(csv.DictReader(open(out / f"predictions_{style}.csv", encoding="utf-8")))
    for split, d in res["splits"].items():
        for s, per in d["per_seed"].items():
            sel = [r for r in rows if r["split"] == split and str(r["seed"]) == str(s)]
            y = np.array([float(r["static_margin"]) for r in sel])
            groups = np.array([r["geometry_id"] for r in sel])
            for name in ("clip_hybrid_vlm", "clip_hybrid_formula", "end2end", "hybrid_unet_vlm"):
                e = np.abs(np.array([float(r[name]) for r in sel]) - y) * 100
                assert abs(float(np.median(e)) - per[name]["sm_medae_pct_mac"]) < 1e-9, (split, s, name)
                per[name]["sm_medae_95ci"] = boot_ci_median(e, np.random.default_rng(0), 2000, groups)
                per[name]["sm_mae_95ci"] = boot_ci(e, np.random.default_rng(0), 2000, groups)
    res["intervals_relabelled"] = "17 December 2026: sm_medae_95ci is the median's interval, sm_mae_95ci the mean's"
    f.write_text(json.dumps(res, indent=1, default=str))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/iha_v1")
    ap.add_argument("--out", default="results/clip_hybrid_v1")
    ap.add_argument("--style", default="sketch")
    ap.add_argument("--add-mask-oracle", action="store_true", help="only add the true-mask check to a saved summary")
    ap.add_argument("--relabel-intervals", action="store_true", help="only correct the intervals of a saved summary")
    a = ap.parse_args()
    if a.relabel_intervals:
        relabel_intervals(Path(a.out), a.style)
        return
    if a.add_mask_oracle:
        f = Path(a.out) / f"summary_{a.style}.json"
        r = json.loads(f.read_text())
        r["mask_oracle"] = mask_oracle(Path(a.data), a.style)
        f.write_text(json.dumps(r, indent=1, default=str))
        print(json.dumps(r["mask_oracle"], indent=1))
        return
    r = run(Path(a.data), Path(a.out), a.style)
    print(json.dumps({k: v["over_seeds"] for k, v in r["splits"].items()}, indent=1))


if __name__ == "__main__":
    main()
