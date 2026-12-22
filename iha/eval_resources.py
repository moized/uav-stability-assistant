"""Resource accounting (rubric item 5, K3): memory per path, model sizes, image and text inputs, time per query.

Each path runs in its own Python process, so its peak resident memory (ru_maxrss) is not mixed with another path's:
  classical  silhouette reading + wing-tail formula (no learned model; `assess(..., unet=None, solver="analytic")`)
  hybrid     the assistant as shipped: U-Net reading, reading-quality gate, VLM neutral point, centre of gravity
  end2end    CLIP ViT-B/32 image embedding + an MLP of the end-to-end path's largest grid size. The trained MLP is not
             saved (iha.baselines retrains it), so the MLP here has untrained weights: its memory and time do not
             depend on the weight values, and it is a small part of the path next to CLIP.
Peak memory is read after the imports, after loading the models and after the queries; resident memory (VmRSS)
also after loading and after the queries, to tell a transient during loading from what stays. Time per query is measured
in the same process; the first query is reported apart (warm-up) and left out of P50/P95.

Run: python -m iha.eval_resources --data data/iha_v1 --unet results/seg_v3/unet.pt --out results/resources_v1
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

try:
    import resource
except ImportError:                                        # Windows: this measurement needs Linux or macOS
    resource = None

PATHS = ("classical", "hybrid", "end2end")
# decision 56: the dense CLIP reader with its own gate (iha.eval_clip_path); decision 58: the two-tower model, which
# reads the drawing and the list, with its own gate (iha.eval_multimodal)
EXTRA_PATHS = ("clip_dense", "clip_multimodal")


def peak_mib() -> float:
    """Peak resident memory of this process so far, MiB (ru_maxrss is in KiB on Linux, in bytes on macOS)."""
    if resource is None:
        raise SystemExit("iha.eval_resources measures memory with Python's resource module, which Windows does not have")
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024 * 1024) if sys.platform == "darwin" else r / 1024


def rss_mib() -> float:
    """Resident memory now, MiB (Linux /proc; NaN elsewhere). Peak minus this shows a transient during loading."""
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return float("nan")


def _child(which: str, data: Path, unet_path: Path, n: int, style: str, threads: int,
           dense_weights: Path | None = None, dense_gate: Path | None = None) -> dict:
    out = {"path": which, "n_queries": n}
    import torch
    torch.set_num_threads(threads)
    from PIL import Image

    from iha.assistant import GATE_FILE, assess
    from iha.baselines import load, text_features
    recs = load(data, "test")[:n]
    if which == "end2end":
        from iha.end2end import MLP, clip_model
    elif which == "hybrid":
        from iha.gate import load_thresholds
        from iha.segment import load_unet
    elif which == "clip_dense":
        from iha.clip_dense import DenseReader
        from iha.gate import load_thresholds
    elif which == "clip_multimodal":
        from iha.assistant import MODEL_FILE, MODEL_GATE_FILE
        from iha.gate import load_thresholds
        from iha.multimodal import MultimodalReader
    out["peak_mib_after_imports"], out["rss_mib_after_imports"] = peak_mib(), rss_mib()

    models = {}
    if which == "hybrid":
        unet, gate = load_unet(unet_path), load_thresholds(GATE_FILE)
        models["unet_params"] = int(sum(p.numel() for p in unet.parameters()))
        models["unet_file_mib"] = unet_path.stat().st_size / 2**20
    elif which == "clip_dense":
        from iha.weights import DENSE, ensure  # the repository stores the seed-0 weights in parts
        if Path(dense_weights).resolve() == DENSE:
            ensure(DENSE)
        reader, gate = DenseReader(dense_weights, threads=threads), load_thresholds(dense_gate)
        models["dense_params"] = int(sum(p.numel() for p in reader.model.parameters()))
        models["dense_file_mib"] = Path(dense_weights).stat().st_size / 2**20
    elif which == "clip_multimodal":
        from iha.weights import ensure
        ensure(MODEL_FILE)
        reader, gate = MultimodalReader(MODEL_FILE, threads=threads), load_thresholds(MODEL_GATE_FILE)
        m = reader.model
        count = lambda *mods: int(sum(p.numel() for q in mods for p in q.parameters()))
        sizes = [int((reader.lists([r["text"]])["tokens"] > 0).sum()) for r in recs]
        models.update(params=int(sum(p.numel() for p in m.parameters())), image_tower_params=count(m.image.visual),
                      text_tower_params=count(m.transformer, m.token_embedding, m.ln_final) + m.positional_embedding.numel(),
                      file_mib=MODEL_FILE.stat().st_size / 2**20, visual_tokens=int(m.image.visual.positional_embedding.shape[0]),
                      looks_per_drawing=reader.meta["looks"], text_tokens_per_list_median=float(np.median(sizes)))
    elif which == "end2end":
        clip, prep = clip_model()
        n_text = len(text_features(recs[0]["text"]))
        mlp = MLP(512 + n_text, hidden=256).eval()
        models.update(clip_visual_params=int(sum(p.numel() for p in clip.visual.parameters())),
                      clip_total_params=int(sum(p.numel() for p in clip.parameters())),
                      visual_tokens=int(clip.visual.positional_embedding.shape[0]),
                      mlp_params=int(sum(p.numel() for p in mlp.parameters())), text_numbers=n_text)
    out["models"] = models
    out["peak_mib_after_models"], out["rss_mib_after_models"] = peak_mib(), rss_mib()

    times = []
    for r in recs:
        img, text = data / r["images"][style], r["text"]
        t0 = time.perf_counter()
        if which == "classical":
            assess(img, text, None, "analytic")
        elif which == "hybrid":
            assess(img, text, unet, "vlm", gate=gate)
        elif which in ("clip_dense", "clip_multimodal"):
            assess(img, text, None, "vlm", gate=gate, reader=reader)
        else:
            with torch.no_grad():
                e = clip.encode_image(prep(Image.open(img).convert("RGB")).unsqueeze(0))
                e = e / e.norm(dim=-1, keepdim=True)
                x = torch.cat([e, torch.tensor(text_features(text), dtype=torch.float32)[None]], dim=1)
                mlp(x)
        times.append(time.perf_counter() - t0)
    out["peak_mib_after_queries"], out["rss_mib_after_queries"] = peak_mib(), rss_mib()
    t = np.array(times[1:]) * 1000
    out["query_ms"] = {"first": times[0] * 1000, "p50": float(np.percentile(t, 50)), "p95": float(np.percentile(t, 95))}
    return out


def run(data: Path, unet: Path, n: int = 30, style: str = "sketch", threads: int = 4, paths=PATHS,
        dense_weights: Path | None = None, dense_gate: Path | None = None) -> dict:
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    res = {"what": "peak resident memory and time per query, each path in its own process", "style": style,
           "split": "test", "config": {"data": str(data), "unet": str(unet), "torch_threads": threads,
                                       "cpu_count": os.cpu_count(), "platform": platform.platform(),
                                       "python": platform.python_version()},
           "paths": {}}
    for which in paths:
        cmd = [sys.executable, "-m", "iha.eval_resources", "--child", which, "--data", str(data), "--unet", str(unet),
               "--n", str(n), "--style", style, "--threads", str(threads)]
        if which == "clip_dense":
            cmd += ["--dense-weights", str(dense_weights), "--dense-gate", str(dense_gate)]
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)
        res["paths"][which] = json.loads(p.stdout.strip().splitlines()[-1])
    import torch
    res["config"]["versions"] = {"torch": torch.__version__, "numpy": np.__version__}
    res["inputs"] = {"retries": 0, "external_services": "none (CPU only, no API calls)",
                     "text": "parsed by a template parser into numbers; no text encoder and no text tokens"}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/iha_v1")
    ap.add_argument("--unet", default="results/seg_v3/unet.pt")
    ap.add_argument("--out", default="results/resources_v1")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--style", default="sketch")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--paths", nargs="+", choices=PATHS + EXTRA_PATHS, default=list(PATHS))
    ap.add_argument("--dense-weights", default="weights/clip_dense_blocks8_final_seed0.pt")
    ap.add_argument("--dense-gate", default="results/clip_path_v1/gate_thresholds.json")
    ap.add_argument("--child", choices=PATHS + EXTRA_PATHS, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        print(json.dumps(_child(a.child, Path(a.data), Path(a.unet), a.n, a.style, a.threads,
                                Path(a.dense_weights), Path(a.dense_gate))))
        return
    r = run(Path(a.data), Path(a.unet), a.n, a.style, a.threads, tuple(a.paths), Path(a.dense_weights),
            Path(a.dense_gate))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"resources_{a.style}.json"
    f.write_text(json.dumps(r, indent=1))
    for k, v in r["paths"].items():
        print(k, {q: round(v[q]) for q in ("peak_mib_after_imports", "rss_mib_after_imports", "peak_mib_after_models",
                                           "peak_mib_after_queries",
                                           "rss_mib_after_models", "rss_mib_after_queries")},
              {q: round(x) for q, x in v["query_ms"].items()})
    print("wrote", f)


if __name__ == "__main__":
    main()
