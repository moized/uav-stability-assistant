"""Tests for the stability-assistant data pipeline: geometry, physics labels, text, rendering, dataset."""
import json
from pathlib import Path

import numpy as np
import pytest

from iha.geometry import sample_uav
from iha.physics import (battery_position_for_margin, build_airplane, centre_of_gravity, neutral_point, payload,
                         static_margin, structural_masses)
from iha.render import CLASSES, render
from iha.text import describe, parse


@pytest.fixture(scope="module")
def uavs():
    rng = np.random.default_rng(3)
    return [sample_uav(rng, fam) for fam in ("classic", "t_tail", "classic")]


def test_geometry_matches_aerosandbox(uavs):
    for u in uavs:
        assert u.wing.area() == pytest.approx(u.span ** 2 / u.params["aspect_ratio"], rel=1e-9)
        w = build_airplane(u).wings[0]
        assert u.wing.mac() == pytest.approx(w.mean_aerodynamic_chord(), rel=1e-6)
        assert u.wing.x_frac_mac(0.25) == pytest.approx(float(w.aerodynamic_center()[0]), abs=1e-6)
        assert u.params["vh"] == pytest.approx(u.htail.area() * u.params["l_t"] / (u.wing.area() * u.wing.mac()), rel=0.02)


def test_fin_does_not_move_neutral_point(uavs):
    u = uavs[0]
    assert abs(neutral_point(u, with_fin=True) - neutral_point(u)) / u.wing.mac() < 0.005


def test_battery_recommendation_hits_target(uavs):
    rng = np.random.default_rng(0)
    u = uavs[1]
    x_np = neutral_point(u)
    sm_, comps = structural_masses(u, rng), payload(u, rng)
    x_b = battery_position_for_margin(u, sm_, comps, x_np, 0.10)
    comps["battery"] = (comps["battery"][0], x_b)
    _, x_cg = centre_of_gravity(u, sm_, comps)
    assert static_margin(x_np, x_cg, u.wing.mac()) == pytest.approx(0.10, abs=1e-9)


def test_text_round_trip(uavs):
    rng = np.random.default_rng(1)
    u = uavs[2]
    sm_, comps = structural_masses(u, rng), payload(u, rng)
    p = parse(describe(u.span, sm_, comps))
    assert p["span"] == pytest.approx(u.span, abs=0.005)
    assert set(p["struct"]) == set(sm_) and set(p["comps"]) == set(comps)
    for k, (m, x) in comps.items():
        assert p["comps"][k][0] == pytest.approx(m, abs=0.0005) and p["comps"][k][1] == pytest.approx(x, abs=0.005)


def test_render_and_mask(uavs):
    for style in ("drawing", "sketch"):
        img, mask = render(uavs[0], style, rng=np.random.default_rng(7))
        img2, mask2 = render(uavs[0], style, rng=np.random.default_rng(7))
        m = np.array(mask)
        assert img.size == (256, 256) and np.array_equal(np.array(img), np.array(img2))
        assert set(np.unique(m)) <= set(CLASSES.values())
        assert (m == CLASSES["wing"]).sum() > (m == CLASSES["htail"]).sum() > 0
        assert (m == CLASSES["fuselage"]).sum() > 0


def test_dataset_small(tmp_path):
    from iha.dataset import build
    s = build(tmp_path, n=6, n_ood=2, layouts=2, seed=1, workers=2)
    recs = [json.loads(l) for l in open(tmp_path / "records.jsonl")]
    assert s["n_records"] == len(recs)
    assert sum(r["split"] == "ood" for r in recs if r["conflict"] is None) == 4
    assert all((tmp_path / r["images"]["sketch"]).exists() for r in recs)
    c = [r for r in recs if r["conflict"]]
    assert c and all(r["split"] in ("val", "test", "ood") for r in c)
    for r in recs:
        if r["conflict"] is None:
            assert r["stable"] == (r["static_margin"] > 0)


def test_classical_baseline_on_clean_drawing(uavs):
    from iha.classical import analytic_neutral_point, extract_geometry, scale_geometry
    u = uavs[0]
    img, _ = render(u, "drawing", rng=np.random.default_rng(0))
    g = extract_geometry(img)
    assert g is not None
    G = scale_geometry(g, u.span)
    assert abs(G["fus_len"] - u.fus_len) / u.fus_len < 0.06
    assert abs(G["wing"].mac() - u.wing.mac()) / u.wing.mac() < 0.10
    x_np = neutral_point(u)
    assert abs(analytic_neutral_point(G["wing"], G["htail"]) - x_np) / u.wing.mac() < 0.08


def test_unet_shapes_and_oracle_geometry(uavs):
    import torch
    from iha.classical import analytic_neutral_point, scale_geometry
    from iha.segment import UNet, geometry_from_classes
    out = UNet()(torch.zeros(2, 3, 128, 128))
    assert out.shape == (2, 5, 128, 128)
    u = uavs[1]
    _, mask = render(u, "sketch", rng=np.random.default_rng(4))      # rotated sketch: tests the deskew
    g = geometry_from_classes(np.array(mask))
    G = scale_geometry(g, u.span)
    assert abs(analytic_neutral_point(G["wing"], G["htail"]) - neutral_point(u)) / u.wing.mac() < 0.08


def test_baselines_harness_runs(tmp_path):
    """Structure only (tiny data): every method returns a prediction per test record and saves files."""
    pytest.importorskip("open_clip")
    from iha.baselines import run, text_features
    from iha.dataset import build
    build(tmp_path, n=14, n_ood=0, layouts=2, seed=2, workers=2)
    res = run(tmp_path, None, "val", tmp_path / "out", style="drawing", seed=0)
    assert set(res["methods"]) >= {"text_only", "image_only", "classical", "oracle_geom", "shuffled", "end2end",
                                   "end2end_no_text", "end2end_no_image", "hybrid_unet_vlm"}
    assert (tmp_path / "out" / "predictions_val_drawing.csv").exists()
    assert res["methods"]["oracle_geom"]["stable_acc"] > 0.9          # oracle reproduces the label
    assert res["methods"]["oracle_geom"]["sm_mae_pct_mac"] < 1.0      # ... up to the rounding of the text
    assert res["methods"]["end2end"]["coverage"] == 1.0
    assert res["config"]["tail_height_ratio_assumed"] > 0
    assert text_features("Wingspan 200 cm. Structure: wing 400 g, horizontal tail 50 g, fin 20 g, fuselage 300 g. "
                         "Equipment: motor 100 g at 2 cm from the nose; battery 300 g at 20 cm from the nose.").shape == (21,)


def test_a_drawing_on_any_sheet_keeps_its_proportions(tmp_path):
    """The readers shrink every picture to a square, which used to squeeze a wide or a tall one: an unstable aircraft on a 4:3
    sheet was called stable. The assistant now lays the drawing on a square sheet first. A transparent background becomes
    white, a phone's rotation mark is applied, and square drawings, those of all evaluations among them, pass untouched."""
    from PIL import Image

    from iha.assistant import READER, SHEET, UNET_FILE, assess, drawn_box, sheet
    from iha.geometry import sample_uav
    from iha.physics import payload, structural_masses
    from iha.render import render
    from iha.segment import load_unet
    from iha.text import describe
    for f in (Path(__file__).resolve().parents[1] / "examples").glob("**/uav_sketch.png"):
        assert sheet(f) is f
    rng = np.random.default_rng(5)
    u = sample_uav(rng, "classic")
    img = render(u, "drawing", rng=rng)[0].convert("RGB")
    img.save(tmp_path / "d.png")
    text, unet, w = describe(u.span, structural_masses(u, rng), payload(u, rng)), load_unet(UNET_FILE), img.size[0]
    size = lambda b: (b[2] - b[0], b[3] - b[1])
    (a, b), square = size(drawn_box(img)), assess(tmp_path / "d.png", text, unet)["static_margin"]
    assert sheet(tmp_path / "d.png") == tmp_path / "d.png"
    for fw, fh in ((1.5, 1.0), (1.0, 1.4), (2.0, 2.0)):                 # landscape, portrait, a small drawing on a large sheet
        other = Image.new("RGB", (round(fw * w), round(fh * w)), "white")
        other.paste(img, ((other.size[0] - w) // 2, (other.size[1] - w) // 3))
        s = sheet(other)
        assert s.size == (READER, READER) and size(drawn_box(s)) == (a, b)                  # the same pixels, moved
        assert assess(other, text, unet)["static_margin"] == pytest.approx(square, abs=0.04)
        large = sheet(other.resize((3 * other.size[0], 3 * other.size[1]), Image.BILINEAR))
        p, q = size(drawn_box(large))
        assert large.size[0] == large.size[1] and p / q == pytest.approx(a / b, rel=0.02) and max(p, q) / large.size[0] == pytest.approx(1 / SHEET, rel=0.02)
    gray = np.asarray(img.convert("L"))
    ink = Image.fromarray(np.dstack([0 * gray] * 3 + [255 - gray]), "RGBA")                    # black lines, nothing behind them
    ink.save(tmp_path / "clear.png")
    assert np.abs(np.asarray(sheet(tmp_path / "clear.png").convert("L"), float) - gray).max() <= 2
    mark = Image.Exif()
    mark[0x0112] = 6                                                                # "turn me by 90 degrees to see me upright"
    img.rotate(90, expand=True).save(tmp_path / "phone.jpg", exif=mark, quality=95)
    assert np.abs(np.asarray(sheet(tmp_path / "phone.jpg").convert("L"), float) - gray).mean() < 3
    assert drawn_box(Image.new("RGB", (300, 200), "white")) is None and sheet(Image.new("RGB", (300, 200), "white")).size[0] >= 300


def test_assistant_end_to_end_on_a_known_design(tmp_path):
    """The user-facing assistant on a rendered design with known physics: the static margin is close to the
    label, and moving the battery where it says brings the true margin close to the 10 % target."""
    from iha.assistant import assess
    from iha.geometry import sample_uav
    from iha.physics import centre_of_gravity, neutral_point, payload, structural_masses
    from iha.render import render
    from iha.text import describe
    rng = np.random.default_rng(5)
    u = sample_uav(rng, "classic")
    img, _ = render(u, "drawing", rng=rng)
    img.save(tmp_path / "d.png")
    struct, comps = structural_masses(u, rng), payload(u, rng)
    x_np = neutral_point(u)
    sm_true = (x_np - centre_of_gravity(u, struct, comps)[1]) / u.wing.mac()
    r = assess(tmp_path / "d.png", describe(u.span, struct, comps), solver="analytic")
    assert r["ok"] and abs(r["static_margin"] - sm_true) < 0.08
    moved = dict(comps, battery=(comps["battery"][0], r["battery"]["x_for_target_m"]))
    sm_after = (x_np - centre_of_gravity(u, struct, moved)[1]) / u.wing.mac()
    assert abs(sm_after - 0.10) < 0.08
    assert r["conflicts"] == [] and "Static margin" in r["message"]
    c = r["cg_range"]                      # the range's ends give 25 % and 5 %, the ideal point gives 10 %
    for x, target in ((c["forward_limit_m"], 0.25), (c["aft_limit_m"], 0.05), (c["ideal_m"], 0.10)):
        assert abs((r["x_np_m"] - x) / r["mac_m"] - target) < 1e-12
    assert "ideal" in r["message"]
    far = dict(comps, camera=(0.1, 3.0 * u.fus_len))                    # a part placed behind the tail
    assert assess(tmp_path / "d.png", describe(u.span, struct, far), solver="analytic")["conflicts"]
    # Decision 32: without the fuselage's own position the assistant says what it assumed, and stops saying it
    # once the text gives the position.
    assert r["notes"] and "45 % of its length" in r["message"]
    text_x = describe(u.span, struct, comps).replace(
        f"fuselage {round(1000 * struct['fuselage'])} g", f"fuselage {round(1000 * struct['fuselage'])} g at 30 cm from the nose")
    r2 = assess(tmp_path / "d.png", text_x, solver="analytic")
    assert r2["ok"] and r2["notes"] == [] and "Note:" not in r2["message"]


def test_system_evaluation_known_case(tmp_path):
    """Leaving the battery where it is reproduces the label; the system evaluation runs and saves its files."""
    from iha.baselines import load
    from iha.dataset import build
    from iha.eval_system import run, true_margin_after
    build(tmp_path, n=10, n_ood=0, layouts=2, seed=3, workers=2)
    r = load(tmp_path, "train")[0]
    assert abs(true_margin_after(r, r["comps"]["battery"][1]) - r["static_margin"]) < 1e-9
    res = run(tmp_path, None, "train", tmp_path / "sys", style="drawing", solver="analytic")
    assert 0.0 <= res["success_in_band"] <= 1.0 and res["n"] == len(load(tmp_path, "train"))
    assert (tmp_path / "sys" / "system_train_drawing_classical_analytic.json").exists()


def test_report_tables_from_saved_results():
    """Tables are built from a saved summary only; every method present becomes one row."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("make_tables", Path(__file__).parents[1] / "report" / "make_tables.py")
    mt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mt)
    r = {"coverage": 1.0, "sm_mae_pct_mac": 2.0, "sm_mae_95ci": [1.5, 2.5], "sm_medae_pct_mac": 1.0,
         "stable_acc": 0.9, "stable_acc_95ci": [0.85, 0.95], "band_acc": 0.8, "band_acc_95ci": [0.7, 0.9],
         "latency_ms_p50": 1.0, "latency_ms_p95": 2.0}
    t = mt.baselines_table({"split": "val", "style": "sketch", "n": 10, "seed": 0,
                            "methods": {"text_only": r, "oracle_geom": r}})
    assert t.count("\n| ") == 3 and "| 90.0 [85.0, 95.0] |" in t


def test_template_text_keeps_non_ascii_and_battery_names():
    """A part named with Turkish letters is kept, battery synonyms map to the battery, an unreadable part is reported
    (before 17 December "akü 470 g at 90 cm from the nose" was dropped without a word)."""
    txt = (Path(__file__).parents[1] / "examples" / "uav_text.txt").read_text(encoding="utf-8")
    for name in ("akü", "LiPo", "Li-Po pack"):
        p = parse(txt.replace("battery", name))
        assert p["comps"]["battery"] == pytest.approx((0.47, 0.9)) and p["missing"] == []
    p = parse(txt.replace("camera", "kamera kontrol ünitesi"))
    assert p["comps"]["kamera kontrol ünitesi"] == pytest.approx((0.533, 0.34))
    p = parse(txt.replace("battery 470 g at 90 cm from the nose", "gyro 30 g at ninety cm"))
    assert any("gyro 30 g at ninety cm" in m for m in p["missing"])


def test_answer_picture(tmp_path):
    """A full answer can be drawn (planform, CG, neutral point, allowed range, battery); a partial one cannot."""
    from PIL import Image
    from iha.assistant import assess, draw_answer
    ex = Path(__file__).parents[1] / "examples"
    text = (ex / "uav_text.txt").read_text(encoding="utf-8").strip()
    r = assess(None, text + " " + (ex / "uav_planform.txt").read_text(encoding="utf-8").strip())
    assert set(r["planform_m"]) == {"wing", "htail", "fuselage_length"}
    assert Image.open(draw_answer(r, tmp_path / "a.png")).size[0] > 600
    with pytest.raises(ValueError):
        draw_answer(assess(None, text), tmp_path / "b.png")      # no planform and no drawing: no full answer


def test_clip_ft_hybrid_head_and_columns(tmp_path):
    """Decision 47: the planform head maps a 512-d embedding to the 11 planform numbers; saved predictions are
    read by split and seed."""
    import torch
    from torch import nn
    from iha.clip_ft_hybrid import PlanformCLIP, _column
    from iha.clip_hybrid import FIELDS

    class Fake(nn.Module):
        def forward(self, x):
            return x.flatten(1)[:, :512]
    assert PlanformCLIP(Fake(), len(FIELDS))(torch.rand(3, 3, 16, 16)).shape == (3, len(FIELDS))

    class FakeTokens(nn.Module):              # the tower's (embedding, patch tokens) output, as with output_tokens
        output_tokens, grid_size = False, (7, 7)
        transformer = type("T", (), {"width": 768})()

        def forward(self, x):
            e = x.flatten(1)[:, :512]
            return (e, torch.ones(x.shape[0], 49, 768)) if self.output_tokens else e
    for head in ("tokens", "attn"):            # decisions 48 and 51
        m = PlanformCLIP(FakeTokens(), len(FIELDS), head=head)
        assert m(torch.rand(3, 3, 16, 16)).shape == (3, len(FIELDS)) and m.head_parameters()
    from iha.clip_ft_hybrid import interpolate   # WiSE-FT (decision 51): the halfway point of two weight sets
    a, b = {"w": torch.zeros(2), "n": torch.tensor([3])}, {"w": torch.ones(2), "n": torch.tensor([5])}
    mid = interpolate(a, b, 0.5)
    assert torch.allclose(mid["w"], torch.full((2,), 0.5)) and int(mid["n"]) == 5
    f = tmp_path / "p.csv"
    f.write_text("split,seed,id,x\ntest,0,a,1.5\nood,0,a,2.5\ntest,1,a,3.5\n", encoding="utf-8")
    assert _column(str(f), "x", "test", 0) == {"a": 1.5}
    assert _column(str(tmp_path / "missing.csv"), "x", "test") == {}


def test_leakage_check_finds_a_planted_leak(tmp_path):
    """Decision 48: a clean dataset shares nothing between splits; a training record copied into test is caught."""
    from iha.dataset import build
    from iha.eval_leakage import check
    build(tmp_path, n=12, n_ood=2, layouts=2, seed=4, workers=2)
    r = check(tmp_path)
    assert r["no_shared_data"] and r["checks"]["ood_outside_training_ranges"]["ood_within_both_training_maxima"] == 0
    assert r["checks"]["ood_outside_training_ranges"]["ood_not_beyond_on_some_axis"] == 0
    lines = (tmp_path / "records.jsonl").read_text(encoding="utf-8").splitlines()
    leaked = json.loads(next(line for line in lines if json.loads(line)["split"] == "train"))
    leaked["split"] = "test"
    (tmp_path / "records.jsonl").write_text("\n".join(lines + [json.dumps(leaked)]) + "\n", encoding="utf-8")
    r = check(tmp_path)
    assert not r["no_shared_data"] and r["checks"]["geometries_shared"]["train-test"] == 1
    assert r["checks"]["texts_shared"]["train-test"] == 1


def test_formula_bias_and_tail_height_diagnostics(tmp_path):
    """The two diagnostics behind report sentences (review R4): the formula's signed bias on the true planform and
    the effect of the assumed tail height, both in % MAC and finite on a small dataset."""
    from iha.dataset import build
    from iha.eval_mapping import formula_bias
    from iha.eval_sensitivity import tail_height
    build(tmp_path / "d", n=12, n_ood=2, layouts=2, seed=4, workers=2)
    fb = formula_bias(tmp_path / "d", tmp_path / "out")
    assert (tmp_path / "out" / "formula_np_bias.json").exists()
    assert all(fb[s]["n"] > 0 and np.isfinite(fb[s]["median"]) and fb[s]["median_abs"] >= 0 for s in ("test", "ood"))
    th = tail_height(tmp_path / "d", tmp_path / "out", split="val")
    assert th and all(np.isfinite(v) for v in _numbers(th))


def _numbers(x):
    """Every number in a nested result."""
    if isinstance(x, dict):
        return [v for y in x.values() for v in _numbers(y)]
    if isinstance(x, (list, tuple)):
        return [v for y in x for v in _numbers(y)]
    return [x] if isinstance(x, (int, float)) and not isinstance(x, bool) else []


def test_leakage_check_on_a_combined_folder(tmp_path):
    """Decision 50 (review R4): with a second dataset's training records added under x2_/, the check still reads every
    drawing, finds nothing shared, and no training aircraft is a copy of another."""
    from iha.dataset import build
    from iha.eval_leakage import check
    from iha.eval_range_split import combined_data
    build(tmp_path / "a", n=12, n_ood=2, layouts=2, seed=4, workers=2)
    build(tmp_path / "b", n=12, n_ood=2, layouts=2, seed=5, workers=2)
    out, n = combined_data(tmp_path / "a", tmp_path / "b", tmp_path / "ab")
    r = check(out)
    assert n > 0 and r["no_shared_data"]
    assert r["checks"]["nearest_training_geometry"]["train-train (leave one out)"]["min"] > 0


def test_range_split_shape_numbers_and_parts(tmp_path):
    """Decision 49: the shape numbers match the generator's, and the split puts the highest aspect ratios outside."""
    from dataclasses import asdict
    from iha.dataset import build
    from iha.eval_range_split import shape_numbers, split
    rng = np.random.default_rng(7)
    for fam in ("classic", "t_tail") * 5:
        u = sample_uav(rng, fam)
        ar, sweep, vh = shape_numbers({"span": u.span, "wing": asdict(u.wing), "htail": asdict(u.htail)})
        assert ar == pytest.approx(u.params["aspect_ratio"], rel=1e-9)
        assert sweep == pytest.approx(u.params["sweep_deg"], abs=1e-6)
        assert vh == pytest.approx(u.params["vh"], rel=0.02)     # the generator's tail arm is a two-pass estimate
    build(tmp_path, n=20, n_ood=0, layouts=2, seed=5, workers=2)
    sp = split(tmp_path)
    assert not set(sp["inner"]) & set(sp["outer"]) and sp["n_outer"] > 0 and sp["n_inner"] > sp["n_outer"]
    r = sp["ranges_min_median_max"]["aspect_ratio"]
    assert r["inner"][2] <= r["outer"][0]


def test_report_numeric_tables_match_saved_results():
    """Every numeric table of report/report.md is rebuilt from the saved result files and matches cell by cell."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("make_tables", Path(__file__).parents[1] / "report" / "make_tables.py")
    mt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mt)
    report = Path(__file__).parents[1] / "report" / "report.md"
    numeric = {head for head, _ in mt.report_tables()}
    assert len(numeric) == len(mt.REPORT_TABLES) == 12
    # the only other tables of the report are in words: the alternatives and the course's evaluation package
    assert sorted(h.split("|")[1].strip() for h in mt.tables_in(report) if h not in numeric) == [
        "Alternative", "Item of the course's minimum evaluation package"]
    problems = mt.check(report)
    assert problems == [], "\n".join(problems)
    # report/tables.md (the full generated tables the report points to) holds the same tables (review R4)
    problems = mt.check(Path(__file__).parents[1] / "report" / "tables.md")
    assert problems == [], "report/tables.md is stale; rerun make_tables.py --report-tables\n" + "\n".join(problems)


def test_assistant_abstains_on_missing_text(tmp_path):
    """Missing scale or a part without a position: the assistant says what is missing instead of guessing."""
    from iha.assistant import assess
    from iha.render import render
    from iha.text import parse
    u = sample_uav(np.random.default_rng(6), "classic")
    render(u, "drawing", rng=np.random.default_rng(6))[0].save(tmp_path / "d.png")
    full = ("Wingspan 200 cm. Structure: wing 400 g, horizontal tail 50 g, fin 20 g, fuselage 300 g. "
            "Equipment: motor 100 g at 2 cm from the nose; battery 300 g at 20 cm from the nose.")
    assert parse(full)["missing"] == []
    r = assess(tmp_path / "d.png", full.replace("Wingspan 200 cm. ", ""), solver="analytic")
    assert not r["ok"] and "wingspan" in r["message"]
    r = assess(tmp_path / "d.png", full.replace("battery 300 g at 20 cm from the nose", "battery 300 g"),
               solver="analytic")
    assert not r["ok"] and "position of the battery" in r["message"]


def test_corruptions_and_corrupted_view(tmp_path):
    """Every corruption keeps the image size and changes it; the view corrupts only the chosen split."""
    from iha.dataset import build
    from iha.eval_robustness import KINDS, corrupt, make_view
    from PIL import Image
    build(tmp_path / "d", n=10, n_ood=0, layouts=1, seed=4, workers=2)
    recs = [json.loads(line) for line in open(tmp_path / "d" / "records.jsonl", encoding="utf-8")]
    img = Image.open(tmp_path / "d" / recs[0]["images"]["sketch"]).convert("RGB")
    for k in KINDS:
        c = corrupt(img, k, np.random.default_rng(0))
        assert c.size == img.size and np.abs(np.asarray(c, float) - np.asarray(img, float)).mean() > 0.1, k
    v = make_view(tmp_path / "d", "val", "blur", tmp_path / "views")
    val = next(r for r in recs if r["split"] == "val")
    train = next(r for r in recs if r["split"] == "train")
    assert not (v / val["images"]["sketch"]).is_symlink() and (v / train["images"]["sketch"]).is_symlink()
    assert (v / val["masks"]["sketch"]).is_symlink()          # ground-truth masks are never corrupted


def test_stage_decomposition_known_errors():
    """A method whose only error is a neutral point 0.02 m aft (MAC 0.2 m) shows +10 % MAC in the NP stage and in
    the static margin, nothing in the CG and MAC stages."""
    from iha.eval_stages import decompose
    rows = []
    for i in range(5):
        x_np, x_cg, mac = 0.30 + 0.01 * i, 0.28, 0.2
        rows.append({"x_np": x_np, "x_cg": x_cg, "mac": mac, "hybrid_unet:x_np": x_np + 0.02,
                     "hybrid_unet:x_cg": x_cg, "hybrid_unet:mac": mac})
    d = decompose(rows, "hybrid_unet")
    assert abs(d["np_error"]["median"] - 10.0) < 1e-9 and abs(d["sm_error_only_np"]["median"] - 10.0) < 1e-9
    assert d["cg_error"]["median_abs"] == 0.0 and d["sm_error_only_mac"]["median_abs"] == 0.0
    assert d["decision_flip_rate"] == 0.0


def test_runnable_example_with_pinned_weights():
    """The README example runs with the pinned U-Net weights and lands near the physics answer."""
    from iha.assistant import assess
    from iha.segment import load_unet
    root = Path(__file__).parents[1]
    truth = json.loads((root / "examples" / "uav_truth.json").read_text())
    r = assess(root / "examples" / "uav_sketch.png", (root / "examples" / "uav_text.txt").read_text().strip(),
               load_unet(root / "results" / "seg_v3" / "unet.pt"))
    assert r["ok"] and abs(r["static_margin"] - truth["true_static_margin"]) < 0.05
    assert abs(r["battery"]["x_for_target_m"] - truth["true_battery_x_for_10pct_margin_m"]) < 0.10


def test_real_aircraft_physics_matches_the_team():
    """External check on a real aircraft (VIPER, DBF 2025): the extracted wing reproduces the reported MAC, and our
    VLM neutral point is within 2 % MAC of the team's own vortex-lattice result (SURFACES, 43.4 % MAC)."""
    from iha.real_examples import VIPER, physics_check
    r = physics_check(VIPER)
    assert abs(r["mac_in"] - 14.6) < 0.05
    ours = r["ours"]["VLM (AeroSandbox)"]
    assert abs(ours["np_pct_mac"] - VIPER["reported"]["np_pct_mac"]["SURFACES"]) < 2.0
    assert abs(ours["static_margin_pct_at_reported_cg"] - VIPER["reported"]["static_margin_pct"]["SURFACES"]) < 2.0


def test_parser_keeps_other_parts():
    """Real parts lists name other parts; they enter the centre of gravity instead of being dropped."""
    from iha.text import parse
    t = ("Wingspan 183 cm. Structure: wing 1869 g, horizontal tail 136 g, fin 163 g, fuselage 1052 g. Equipment: "
         "motor 871 g at 5 cm from the nose; main landing gear 254 g at 67 cm from the nose; "
         "flight controller and receiver 844 g at 18 cm from the nose; battery 708 g at 33 cm from the nose.")
    p = parse(t)
    assert p["missing"] == [] and set(p["comps"]) == {"motor", "main landing gear", "avionics", "battery"}
    assert p["comps"]["main landing gear"] == (0.254, 0.67)


def test_claim_reduction_known_case():
    """A hybrid with exactly half the end-to-end error gives a 50 % reduction with a tight interval."""
    from iha.eval_claim import reduction
    e = np.linspace(1, 10, 200)
    r = reduction(e / 2, e, np.random.default_rng(0), n=500)
    assert abs(r["reduction"] - 0.5) < 1e-12 and r["ci95"][0] > 0.49 and r["ci95"][1] < 0.51


def test_structural_positions_from_text_override_the_estimate():
    """Decision 21: a structural part's centre of mass written in the text replaces the shape-based estimate."""
    from iha.baselines import _cg
    from iha.text import parse
    base = ("Wingspan 200 cm. Structure: wing 400 g, horizontal tail 50 g, fin 20 g, fuselage 300 g. "
            "Equipment: motor 100 g at 2 cm from the nose; battery 300 g at 20 cm from the nose.")
    given = base.replace("fuselage 300 g", "fuselage 300 g at 30 cm from the nose")
    pos = {"wing": 0.40, "htail": 1.10, "vtail": 1.10, "fuselage": 0.45}
    p0, p1 = parse(base), parse(given)
    assert p0["struct"] == p1["struct"] and p0["struct_x"] == {} and p1["struct_x"] == {"fuselage": 0.30}
    assert abs((_cg(p0, pos) - _cg(p1, pos)) - 0.300 * (0.45 - 0.30) / 1.17) < 1e-12      # total mass 1.17 kg


def test_sensitivity_zero_shift_and_direction(tmp_path):
    """The sensitivity script reproduces the labels with the labels' own assumptions, and moving the fuselage's
    centre of mass forward raises the static margin."""
    from iha.baselines import load
    from iha.dataset import build
    from iha.eval_sensitivity import margin, shifted_positions
    from iha.geometry import UAV, structural_cg_positions
    build(tmp_path, n=6, n_ood=0, layouts=1, seed=5, workers=2)
    r = load(tmp_path, "train")[0]
    u = UAV.from_dict(r["geometry"])
    assert abs(margin(r, structural_cg_positions(u)) - r["static_margin"]) < 1e-9
    assert margin(r, shifted_positions(u, "fuselage", 0.35)) > r["static_margin"]


def test_cluster_bootstrap_widens_interval_for_duplicated_records():
    """Decision 27: two records per geometry are not independent. If every value appears twice, resampling whole
    geometries gives an interval about sqrt(2) wider than resampling records, and draws whole groups."""
    from iha.stats import boot_ci, geometry_of, resample_indices
    rng = np.random.default_rng(1)
    base = rng.normal(0, 1, 300)
    v, groups = np.repeat(base, 2), np.repeat(np.arange(300), 2)
    rec = boot_ci(v, np.random.default_rng(0), 4000)
    clu = boot_ci(v, np.random.default_rng(0), 4000, groups)
    ratio = (clu[1] - clu[0]) / (rec[1] - rec[0])
    assert 1.2 < ratio < 1.7
    for idx in resample_indices(len(v), np.random.default_rng(2), 20, groups):
        assert len(idx) == 600 and np.all(np.bincount(groups[idx], minlength=300) % 2 == 0)
    assert geometry_of("g00002_l1") == "g00002"
    from iha.eval_claim import reduction
    e = np.linspace(1, 10, 200)
    r = reduction(e / 2, e, np.random.default_rng(0), n=300, groups=np.repeat(np.arange(100), 2))
    assert abs(r["reduction"] - 0.5) < 1e-12 and r["ci95"][0] > 0.49 and r["ci95"][1] < 0.51


def test_avl_label_scoring_known_case(tmp_path):
    """Decision 30: predictions are scored against (x_np_avl - x_cg) / MAC; a method that predicts exactly the AVL
    margin has zero error and the end-to-end model's error is kept, so the claim reduction is 100 %."""
    import csv as _csv
    from iha.eval_avl_labels import METHODS, run
    pred = tmp_path / "pred"
    pred.mkdir()
    recs = []
    for split in ("test", "ood"):
        rows = []
        for i in range(40):
            gid = f"g{i:05d}"
            for lay in (0, 1):
                rid, x_cg, mac, x_np, x_avl = f"{gid}_l{lay}", 0.5 + 0.01 * lay, 0.2, 0.55 + 0.001 * i, 0.54 + 0.001 * i
                recs.append({"id": rid, "split": split, "conflict": None, "x_np_avl": x_avl})
                sm_avl = (x_avl - x_cg) / mac
                r = {"id": rid, "geometry_id": gid, "static_margin": (x_np - x_cg) / mac, "x_cg": x_cg, "mac": mac}
                r.update({k: sm_avl for k in METHODS})
                r["end2end"] = sm_avl + 0.1 * (1 + (i % 3))
                rows.append(r)
        with open(pred / f"predictions_{split}_sketch.csv", "w", newline="") as f:
            w = _csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (tmp_path / "records.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    res = run(tmp_path, pred, tmp_path / "out", n=200)
    s = res["splits"]["ood"]
    assert s["methods"]["hybrid_unet_vlm"]["sm_medae_pct_mac"] < 1e-9
    assert abs(s["methods"]["end2end"]["sm_medae_pct_mac"] - 20.0) < 1e-6
    assert abs(s["label_difference"]["median_signed_avl_minus_vlm_pct_mac"] + 5.0) < 1e-6
    assert abs(s["claim_I2"]["hybrid_unet_vlm"]["reduction"] - 1.0) < 1e-9 and res["claim_I2_holds_on_avl_labels"]


def test_gate_scores_flag_noise_scatter_and_asymmetry(uavs):
    """Decision 25: the gate's scores separate a clean drawing from a noisy one, a scattered class map from a
    whole one, and a lopsided planform from a symmetric one; failing scores give an abstention message."""
    from PIL import Image as _Image
    from iha.gate import check, mask_scores, message, noise_level
    img, mask = render(uavs[0], "sketch", rng=np.random.default_rng(7))
    clean = noise_level(img)
    a = np.asarray(img, dtype=np.float32) + np.random.default_rng(0).normal(0, 25, np.asarray(img).shape)
    noisy = noise_level(_Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)))
    assert noisy > 2 * clean + 3
    cls = np.asarray(mask).astype(np.uint8)
    whole = mask_scores(cls)
    assert whole["fragments"] < 0.005 and whole["asymmetry"] < 0.25
    scat = cls.copy()
    rr = np.random.default_rng(1)
    for y, x in zip(rr.integers(0, 256, 300), rr.integers(0, 256, 300)):
        scat[y, x] = 2
    assert mask_scores(scat)["fragments"] > 0.005
    lop = cls.copy()
    lop[:, :128][lop[:, :128] == 2] = 0          # remove the left wing
    assert mask_scores(lop)["asymmetry"] > whole["asymmetry"] + 0.1
    thr = {"noise": 8.0, "fragments": 0.005, "asymmetry": 0.2}
    assert check({"noise": 3.0, "fragments": 0.0, "asymmetry": 0.05}, thr) == []
    failed = check({"noise": 20.0, "fragments": 0.0, "asymmetry": 0.05}, thr)
    assert failed == ["noise"] and "could not be read reliably" in message(failed)


def test_mapping_planform_numbers_are_scale_free(uavs):
    """Decision 31: the learned neutral-point model sees dimensionless planform numbers, so the same shape at
    twice the size gives the same input (the neutral point in MAC does not depend on size)."""
    from dataclasses import replace
    from iha.eval_mapping import planform
    u = uavs[0]
    s = lambda t: replace(t, x_le_root=2 * t.x_le_root, chord_root=2 * t.chord_root, x_le_tip=2 * t.x_le_tip,
                          chord_tip=2 * t.chord_tip, semi_span=2 * t.semi_span)
    a = planform(u.wing, u.htail, u.fus_len)
    b = planform(s(u.wing), s(u.htail), 2 * u.fus_len)
    assert a.shape == (10,) and np.allclose(a, b)


def test_cg_stage_with_table_positions_reproduces_the_table():
    """Decision 26: written as a team would (g, cm, rounded), a parts list with every position gives the table's
    centre of gravity within half a percent of the MAC for each real aircraft in the CG stage."""
    from iha.real_examples import cg_stage
    for name, r in cg_stage().items():
        assert abs(r["ours_positions_from_table_pct_mac_error"]) < 0.5, name


def test_wing_loading_rule_flags_a_wrong_wingspan(uavs):
    """A wingspan written 0.6x too small shrinks the wing area 0.36x, so the wing loading leaves a range that
    holds the true value; the correct text stays inside, and the 'outside the fuselage' rule is not affected."""
    from iha.eval_conflict import detect
    u, rng = uavs[0], np.random.default_rng(4)
    struct, comps = structural_masses(u, rng), payload(u, rng)
    m = sum(struct.values()) + sum(c[0] for c in comps.values())
    wl = m / u.wing.area()
    band = [wl / 2, wl * 2]
    rec = {"text": describe(u.span, struct, comps), "geometry": u.to_dict(), "span": u.span}
    ok = detect(rec, Path("."), "oracle", "sketch", band)
    bad = detect({**rec, "text": describe(0.6 * u.span, struct, comps)}, Path("."), "oracle", "sketch", band)
    assert ok == {"outside": False, "wing_loading": False}
    assert bad["wing_loading"] is True


def test_seed_spread_and_the_seed_free_check(tmp_path):
    from iha.eval_seeds import run, spread
    s = spread([1.0, 2.0, 3.0])
    assert s["mean"] == 2.0 and abs(s["std"] - 1.0) < 1e-12 and (s["min"], s["max"]) == (1.0, 3.0)

    def make(d, seed, red, classical):
        d.mkdir()
        for sp in ("test", "ood"):
            meth = {m: {"sm_medae_pct_mac": v, "sm_mae_pct_mac": v, "stable_acc": 1.0, "band_acc": 1.0}
                    for m, v in (("classical", classical), ("oracle_geom", 0.2), ("end2end", 8.0 + seed))}
            (d / f"summary_{sp}_sketch.json").write_text(json.dumps(
                {"split": sp, "n": 10, "seed": seed, "config": {"data": "x", "n_train": 5, "unet_sha256": f"h{seed}"},
                 "methods": meth}))
        (d / "claim_I2.json").write_text(json.dumps(
            {"threshold": 0.3, "holds": red - 0.05 > 0.3, "results": {"ood:hybrid_unet_vlm": {
                "reduction": red, "ci95": [red - 0.05, red + 0.05], "median_hybrid": 1.0, "median_end2end": 2.0}}}))
        return d

    dirs = [make(tmp_path / f"s{i}", i, r, 3.0) for i, r in enumerate((0.50, 0.45, 0.55))]
    r = run(dirs)
    assert r["checks"]["seed_free_unchanged"] and r["checks"]["ood_distinct_unets"] and r["checks"]["distinct_seeds"]
    red = r["claim"]["results"]["ood:hybrid_unet_vlm"]["reduction"]
    assert abs(red["mean"] - 0.50) < 1e-12 and abs(red["std"] - 0.05) < 1e-12
    assert r["claim"]["holds_in_every_seed"] and r["claim"]["point_above_threshold_in_every_seed"]
    assert r["methods"]["ood"]["end2end"]["sm_medae_pct_mac"]["values"] == [8.0, 9.0, 10.0]
    # A method without a seed that moves between runs means the runs are not comparable.
    bad = make(tmp_path / "s3", 3, 0.50, 3.5)
    assert not run(dirs[:2] + [bad])["checks"]["seed_free_unchanged"]


def test_peak_memory_sees_a_known_allocation():
    import subprocess
    import sys
    pytest.importorskip("resource", reason="the memory measurement needs Linux or macOS")
    code = ("from iha.eval_resources import peak_mib, rss_mib; import numpy as np; r0 = rss_mib(); "
            "x = np.ones(25_000_000); print(r0, rss_mib(), peak_mib())")
    r0, r1, peak = map(float, subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                             check=True).stdout.split())
    assert 180 < r1 - r0 < 230        # 25e6 float64 values = 190.7 MiB
    assert peak >= r1 - 1             # the peak is never below the memory held now


def test_error_example_rules_pick_the_expected_records():
    from iha.error_examples import right, select

    def row(i, sm, h, e):
        return {"id": i, "static_margin": sm, "hybrid_unet_vlm": h, "end2end": e, "oracle_geom": sm}
    ood = [row("a", 0.10, 0.09, 0.08), row("b", 0.20, 0.05, 0.10), row("c", 0.30, 0.25, -0.10),
           row("d", 0.10, 0.10, 0.10)]
    test = [row("e", 0.01, -0.10, 0.02), row("f", -0.001, 0.001, 0.05), row("g", 0.10, 0.10, 0.10)]
    s = select(test, ood)
    assert s["perception_ood"] == "b"        # nearest the 95th percentile of the hybrid's error
    assert s["hybrid_wins_ood"] == "c"       # end-to-end calls it unstable, the hybrid stable, truth stable
    assert s["e2e_wins_test"] == "e"         # the reverse
    assert s["small_error_wrong"] == "f"     # 0.2 % MAC off, but on the other side of zero
    assert not right({"static_margin": 0.1, "x": "nan"}, "x")


def test_clip_hybrid_planform_round_trip_and_a_learnable_map(uavs):
    """Decision 35: the planform vector loses nothing, and the planform MLP recovers a known linear map."""
    from iha.classical import scale_geometry
    from iha.clip_hybrid import PlanformMLP, from_vector, to_vector
    from iha.segment import geometry_from_classes
    _, mask = render(uavs[0], "sketch", rng=np.random.default_rng(4))
    g = geometry_from_classes(np.array(mask))
    a, b = scale_geometry(g, 2.0), scale_geometry(from_vector(to_vector(g)), 2.0)
    for k in ("wing", "htail"):
        assert abs(a[k].mac() - b[k].mac()) < 1e-12 and abs(a[k].x_le_root - b[k].x_le_root) < 1e-12
    assert abs(a["fus_len"] - b["fus_len"]) < 1e-12
    rng = np.random.default_rng(0)
    E = rng.normal(size=(400, 16))
    Y = E @ rng.normal(size=(16, 11))
    m = PlanformMLP(seed=0, epochs=300, patience=30, grid=[dict(hidden=64, dropout=0.0, wd=1e-4, pca=None)])
    m.fit(E[:300], Y[:300], [f"g{i // 2}" for i in range(300)])
    assert np.abs(m.predict(E[300:]) - Y[300:]).mean() / np.abs(Y[300:]).mean() < 0.2


def test_band_shares_count_the_stated_target_ranges(tmp_path):
    from iha.eval_system import band_shares
    f = tmp_path / "s.csv"
    f.write_text("ok,sm_true_after,sm_true_before\nTrue,0.10,0.30\nTrue,0.18,0.01\nTrue,0.22,0.12\nTrue,0.30,0.10\n"
                 "False,0.10,0.10\n")
    b = band_shares(f)["bands"]
    assert b["5-25 %"]["after"] == 0.75 and b["5-20 %"]["after"] == 0.5 and b["5-15 %"]["after"] == 0.25
    assert b["5-15 %"]["before"] == 0.5


def test_technical_style_is_seeded_and_leaves_the_mask_to_the_parts(uavs):
    """Decision 36: the randomised technical drawing is reproducible, differs from the clean drawing, and its mask
    holds only the part classes (propeller, dimensions and labels are background)."""
    a, ma = render(uavs[0], "technical", rng=np.random.default_rng(3))
    b, mb = render(uavs[0], "technical", rng=np.random.default_rng(3))
    assert np.array_equal(np.asarray(a), np.asarray(b)) and np.array_equal(np.asarray(ma), np.asarray(mb))
    assert set(np.unique(np.asarray(ma))) <= {0, 1, 2, 3, 4}
    d, _ = render(uavs[0], "drawing", rng=np.random.default_rng(3))
    assert not np.array_equal(np.asarray(a), np.asarray(d))
    outside = 0                                               # dimensions, labels, propeller: ink outside the parts
    for s in range(10):
        img, m = render(uavs[0], "technical", rng=np.random.default_rng(s))
        outside += int(((np.asarray(img.convert("L")) < 128) & (np.asarray(m) == 0)).sum() > 20)
    assert outside >= 5


def test_clip_finetune_trains_only_the_tail_of_the_image_tower():
    """Decision 38: only the last blocks, the final norm and the projection of the image tower are trainable."""
    import torch
    from torch import nn

    from iha.clip_finetune import FineTunedCLIP, trainable_tail

    class Tower(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Linear(4, 8)
            self.transformer = nn.Module()
            self.transformer.resblocks = nn.ModuleList([nn.Linear(8, 8) for _ in range(6)])
            self.ln_post = nn.LayerNorm(8)
            self.proj = nn.Parameter(torch.randn(8, 512))

        def forward(self, x):
            h = self.stem(x)
            for b in self.transformer.resblocks:
                h = b(h)
            return self.ln_post(h) @ self.proj

    t = Tower()
    params = trainable_tail(t, 2)
    trainable = {n for n, p in t.named_parameters() if p.requires_grad}
    assert trainable == {"transformer.resblocks.4.weight", "transformer.resblocks.4.bias",
                         "transformer.resblocks.5.weight", "transformer.resblocks.5.bias",
                         "ln_post.weight", "ln_post.bias", "proj"}
    assert len(params) == len(trainable)
    m = FineTunedCLIP(t, n_text=21)
    assert m(torch.randn(3, 4), torch.randn(3, 21)).shape == (3,)


def test_demo_text_edits():
    from iha.demo import drop_wingspan, move_battery
    t = "Wingspan 288 cm. Structure: wing 942 g. Equipment: battery 470 g at 90 cm from the nose; camera 533 g at 34 cm from the nose."
    assert "battery 470 g at 57 cm" in move_battery(t, 57) and "camera 533 g at 34 cm" in move_battery(t, 57)
    assert drop_wingspan(t).startswith("Structure:")


def test_demo_scenes(tmp_path):
    """The five demo scenes on the example aircraft (decision 29); scene 5 is a documented failure, only run."""
    from iha.assistant import GATE_FILE
    from iha.demo import scenes
    from iha.gate import load_thresholds
    from iha.segment import load_unet
    rows = scenes(load_unet(Path("results/seg_v3/unet.pt")), load_thresholds(Path(GATE_FILE)), tmp_path)
    r = {row["scene"]: row["result"] for row in rows}
    assert r[1]["ok"] and not r[1]["stable"]              # unstable as given
    assert r[2]["ok"] and r[2]["in_band"] and abs(r[2]["static_margin"] - 0.10) < 0.01   # advice followed
    assert "already where" in r[2]["message"]
    assert not r[3]["ok"] and "wingspan" in r[3]["message"]
    assert r[4].get("abstained") and "noise" in r[4]["gate_failed"]
    assert "message" in r[5]
    assert r[6].get("partial") and "ideal_frac_length" in r[6]["balance"]        # drawing only: balance range
    assert r[7]["ok"] and r[7]["geometry_source"] == "text" and not r[7]["stable"]   # text only: unstable, as the truth
    assert abs(r[7]["static_margin"] - (-0.0789)) < 0.03


def _mean_planform_reader():
    """A stand-in for the CLIP reader (its weights are 352 MB): it always reads the mean training planform."""
    from iha.clip_hybrid import from_vector
    s = json.loads(Path("results/clip_ft_hybrid_v1/variants/pooled_blocks8_epochs30_seed0_scaling.json").read_text())

    class Mean:
        def read(self, path):
            return from_vector(np.asarray(s["y_mu"], dtype=float))
    return Mean()


def test_true_margin_after_move_matches_eval_system():
    """The CLIP demo's linear rule gives the true margin that iha.eval_system saved for the U-Net's advice."""
    from iha.demo import true_margin_after_move
    truth = json.loads(Path("examples/uav_truth.json").read_text())
    assert abs(true_margin_after_move(truth, 0.5674499589493986) - 0.07109092017962432) < 1e-9
    assert abs(true_margin_after_move(truth, truth["battery_x_now_m"]) - truth["true_static_margin"]) < 1e-12


def test_assess_with_a_planform_reader():
    """A reader replaces the U-Net (the CLIP demo); it has no reading-quality gate, so a gate given is not used."""
    from iha.assistant import GATE_FILE, assess
    from iha.gate import load_thresholds
    text = Path("examples/uav_text.txt").read_text().strip()
    r = assess(Path("examples/uav_sketch.png"), text, gate=load_thresholds(Path(GATE_FILE)),
               reader=_mean_planform_reader())
    assert r["ok"] and r["perception"] == "clip" and "abstained" not in r and "battery" in r
    assert any("CLIP" in n for n in r["notes"])


def test_demo_clip_scenes(tmp_path):
    """The CLIP demo's seven scenes run; the U-Net appears only next to CLIP's failures, and its gate refuses the noisy
    drawing that the CLIP reader answers."""
    from iha.assistant import GATE_FILE
    from iha.demo import clip_scenes
    from iha.gate import load_thresholds
    from iha.segment import load_unet
    rows = clip_scenes(_mean_planform_reader(), load_unet(Path("results/seg_v3/unet.pt")),
                       load_thresholds(Path(GATE_FILE)), tmp_path)
    r = {row["scene"]: row["result"] for row in rows}
    assert sorted(r) == list(range(1, 8))
    assert all(r[k]["perception"] == "clip" for k in (1, 2, 3, 4, 6)) and r[5]["perception"] == "unet"
    assert r[3].get("partial") and r[7].get("abstained") and "noise" in r[7]["gate_failed"]


def test_typical_order():
    """The CLIP demo's rule for its new shape: nearest to both medians first, ties by id, only ids in both."""
    from iha.demo import typical_order
    order, med_c, med_u = typical_order({"a": 1.0, "b": 5.0, "c": 9.0}, {"a": 2.0, "b": 3.0, "c": 10.0, "d": 0.0})
    assert (order, med_c, med_u) == (["b", "a", "c"], 5.0, 3.0)


def test_ood_example_follows_the_rule():
    """The committed new shape (examples/ood/) is the first record of the fixed rule on the saved predictions; the
    gate passed it, so no record was skipped."""
    from iha.demo import saved_errors, typical_order
    order, med_c, _ = typical_order(*saved_errors())
    truth = json.loads(Path("examples/ood/uav_truth.json").read_text())
    assert truth["selection"]["skipped_by_the_gate"] == [] and len(order) == truth["selection"]["n_records"]
    assert truth["source"].split("record ")[1].startswith(order[0] + ",")
    assert abs(med_c - truth["selection"]["median_error_clip_pct_mac"]) < 1e-9


@pytest.mark.skipif(not Path("weights/clip_reader_seed0.pt").exists(),
                    reason="the CLIP reader's weights (352 MB) are not in the repository; see the README")
def test_clip_reader_reproduces_saved_predictions():
    """The saved CLIP reader in the assistant gives the margins saved by iha.clip_ft_hybrid (seed 0) for both demo
    aircraft; the assistant's tail-height ratio is rounded to three digits, hence the tolerance."""
    import csv
    from iha.assistant import assess
    from iha.clip_ft_hybrid import ClipReader
    with open("results/clip_ft_hybrid_v1/predictions_sketch_seed0_pooled_blocks8_epochs30.csv") as f:
        saved = {r["id"]: float(r["clip_ft_hybrid_vlm"]) for r in csv.DictReader(f)}
    reader = ClipReader()
    for d in (Path("examples"), Path("examples/ood")):
        record = json.loads((d / "uav_truth.json").read_text())["source"].split("record ")[1].split(",")[0]
        r = assess(d / "uav_sketch.png", (d / "uav_text.txt").read_text().strip(), reader=reader)
        assert abs(r["static_margin"] - saved[record]) < 1e-4


def test_freetext_frozen_cases():
    """The frozen free-text test set (written before the parser): at least 99 % of the fields read correctly."""
    from iha.eval_freetext import CASES, score_case
    from iha.freetext import parse_free
    cases = json.loads(CASES.read_text(encoding="utf-8"))["cases"]
    rows = [r for c in cases for r in score_case(parse_free(c["text"]), c["expected"])]
    assert sum(r["correct"] for r in rows) / len(rows) >= 0.99


def test_freetext_turkish_and_units():
    from iha.freetext import parse_free
    r = parse_free("Kanat açıklığı 2,4 m. Kanat 1,2 kg, yatay kuyruk 150 gr, dikey kuyruk 60 g, gövde 900 g. "
                   "Pil 650 gram ve burundan 35 cm'de duruyor; motor 200 g, burundan 50 mm.")
    assert abs(r["span"] - 2.4) < 1e-9 and abs(r["struct"]["wing"] - 1.2) < 1e-9
    assert abs(r["comps"]["battery"][0] - 0.65) < 1e-9 and abs(r["comps"]["battery"][1] - 0.35) < 1e-9
    assert abs(r["comps"]["motor"][1] - 0.05) < 1e-9 and r["missing"] == []


def test_freetext_three_digit_decimal_comma():
    """A Turkish decimal comma before three digits is not read as an English thousands separator (review R3)."""
    from iha.freetext import parse_free
    r = parse_free("Kanat açıklığı 1,830 m. Pil 0,470 kg burundan 90 cm. Motor 1,150 kg burundan 5 cm.")
    assert abs(r["span"] - 1.83) < 1e-9
    assert abs(r["comps"]["battery"][0] - 0.47) < 1e-9 and abs(r["comps"]["motor"][0] - 1.15) < 1e-9
    e = parse_free("Wingspan 1,830 mm. Battery 2,200 g at 90 cm from the nose.")   # English thousands stay
    assert abs(e["span"] - 1.83) < 1e-9 and abs(e["comps"]["battery"][0] - 2.2) < 1e-9


def test_text_only_known_aircraft():
    """VIPER from text only (its published planform and mission-2 parts list): the team reports 17.8-18.4 %."""
    from iha.real_examples import text_only_stage
    r = text_only_stage()["VIPER M2"]
    assert r["ours_sm_pct"] is not None and abs(r["ours_sm_pct"] - 18.1) < 1.5


def test_assistant_asks_for_planform_without_drawing():
    from iha.assistant import assess
    r = assess(None, "Battery 470 g at 90 cm from the nose.")
    assert not r["ok"] and "wing root chord" in " ".join(r["missing"]) and "For example" in r["message"]


def test_typed_planform_matches_direct_geometry():
    """The planform typed in the text gives the same neutral point as the same trapezoids built directly."""
    from iha.baselines import uav_from_perceived
    from iha.freetext import parse_free, planform_trapezoids
    from iha.physics import neutral_point
    p = parse_free("Wingspan 200 cm. Wing: root chord 30 cm, tip chord 20 cm, leading edge 40 cm from the nose. "
                   "Horizontal tail: span 60 cm, chord 15 cm, leading edge 140 cm from the nose.")
    G = planform_trapezoids(p["planform"], p["span"])
    assert abs(G["wing"].mac() - 2 / 3 * 0.30 * (1 + 2 / 3 + 4 / 9) / (1 + 2 / 3)) < 1e-9
    assert abs(G["wing"].x_le_tip - (0.40 + 0.25 * 0.10)) < 1e-9          # unswept quarter-chord line
    x_np = neutral_point(uav_from_perceived(G, 0.157))
    assert G["wing"].x_le_root < x_np < G["htail"].x_le_root


def test_assistant_explains_a_wrong_drawing_file(tmp_path):
    """A student's typo in the file name gives one clear line, not a traceback (self-critique E3)."""
    import subprocess
    import sys
    import io
    from PIL import Image
    bad = tmp_path / "notes.png"
    bad.write_text("not an image", encoding="utf-8")
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "white").save(buf, "JPEG")
    cut = tmp_path / "cut.jpg"                          # a truncated JPEG passes Image.verify() (review R4)
    cut.write_bytes(buf.getvalue()[:-200])
    for path, words in ((tmp_path / "missing.png", "drawing not found"), (bad, "cannot read"), (cut, "cannot read")):
        r = subprocess.run([sys.executable, "-m", "iha.assistant", "--image", str(path), "--text", "Wingspan 2 m."],
                           capture_output=True, text=True, timeout=120)
        assert r.returncode == 2 and words in r.stderr and "Traceback" not in r.stderr


TEXT_ONLY_TR = ("Kanat açıklığı 183 cm. Kanat kök veteri 43 cm, uç veteri 30 cm, hücum kenarı burundan 48 cm. Yatay "
                "kuyruk açıklığı 61 cm, veteri 25 cm, hücum kenarı burundan 150 cm. Ağırlık merkezi burundan 59 cm.")


def test_text_only_answer_says_what_it_used(tmp_path):
    """Text only: no drawing was read, no mass was given, and the assumed fuselage end is named (review R3);
    the U-Net file is not needed (review R4)."""
    import subprocess
    import sys
    from iha.assistant import assess
    r = assess(None, TEXT_ONLY_TR)
    assert r["ok"] and r["perception"] == "none" and r["mass_kg"] is None
    assert any("fuselage length was not given" in n for n in r["notes"])
    p = subprocess.run([sys.executable, "-m", "iha.assistant", "--text", TEXT_ONLY_TR, "--unet",
                        str(tmp_path / "no_unet.pt"), "--brief"], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0 and p.stdout.startswith("Static margin")
    assert "\n" not in p.stdout.strip()                       # --brief: the sentence for a person, no JSON after it


def test_template_with_other_units_keeps_every_part():
    """A template edited by hand ("0.9 m", "0.942 kg") falls back to the free-text reading (review R3)."""
    from iha.assistant import _read_text
    t = (Path(__file__).parents[1] / "examples" / "uav_text.txt").read_text(encoding="utf-8")
    p = _read_text(t.replace("battery 470 g at 90 cm", "battery 470 g at 0.9 m").replace("wing 942 g", "wing 0.942 kg"))
    assert p["missing"] == [] and abs(p["struct"]["wing"] - 0.942) < 1e-9
    assert abs(p["comps"]["battery"][0] - 0.47) < 1e-9 and abs(p["comps"]["battery"][1] - 0.9) < 1e-9
    assert _read_text(t)["missing"] == [] and np.allclose(_read_text(t)["comps"]["battery"], p["comps"]["battery"])



def test_data_curve_subsets_are_nested_and_the_exam_is_fixed(tmp_path):
    """Decision 50: smaller training sets lie inside larger ones, and the exam never changes."""
    from iha.eval_range_split import curve_split
    base = {"inner": [f"g{i:05d}" for i in range(40)], "outer": ["o1", "o2"], "z_cut": 10.0}
    small, large = curve_split(tmp_path, base, 10), curve_split(tmp_path, base, 30)
    assert small["inner"] == large["inner"][:10] and len(set(large["inner"])) == 30
    assert small["outer"] == large["outer"] == base["outer"] and not set(large["inner"]) & set(base["outer"])
    with pytest.raises(ValueError):            # no second dataset here: 41 aircraft cannot be had (review R4)
        (tmp_path / "records.jsonl").write_text("", encoding="utf-8")
        curve_split(tmp_path, base, 41)


def test_combined_data_takes_only_training_records_of_the_second_dataset(tmp_path):
    """Decision 50: the combined folder keeps every base record and adds only the second dataset's clean training
    records, prefixed; re-running with another second dataset relinks its images (review R4)."""
    from iha.eval_range_split import EXTRA, combined_data

    def dataset(root, tag):
        (root / "img").mkdir(parents=True)
        recs = [{"id": f"{tag}{i}", "geometry_id": f"g{i}", "split": sp, "conflict": cf,
                 "images": {"sketch": f"img/{tag}{i}.png"}, "masks": {"sketch": f"img/{tag}{i}_m.png"}}
                for i, (sp, cf) in enumerate((("train", None), ("train", "span"), ("test", None), ("ood", None)))]
        (root / "records.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
        return root

    base, extra, other = dataset(tmp_path / "a", "a"), dataset(tmp_path / "b", "b"), dataset(tmp_path / "c", "c")
    out, n = combined_data(base, extra, tmp_path / "ab")
    recs = [json.loads(line) for line in (out / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    added = [r for r in recs if r["id"].startswith(EXTRA)]
    assert n == 1 and len(recs) == 5 and added[0]["split"] == "train" and added[0]["conflict"] is None
    assert added[0]["geometry_id"] == EXTRA + "g0" and added[0]["images"]["sketch"] == "x2_/img/b0.png"
    combined_data(base, other, out)
    assert (out / "x2_").resolve() == other.resolve()
    with pytest.raises(ValueError):
        combined_data(base, extra, base)


def test_mesh_refinement(tmp_path):
    """The panel-refinement check on the real aircraft (results/real_v3/mesh_refinement.json): the labels' 12 x 6
    panels give the saved neutral points, and a finer mesh (16 x 8 here, quicker than the saved 40 x 14) moves them by
    less than 3 % MAC."""
    from iha.real_examples import mesh_refinement
    saved = json.loads(Path("results/real_v3/mesh_refinement.json").read_text())
    r = mesh_refinement(tmp_path, fine=(16, 8))
    assert set(r["aircraft"]) == set(saved["aircraft"])
    assert all(abs(v["np_pct_mac_coarse"] - saved["aircraft"][k]["np_pct_mac_coarse"]) < 1e-6
               for k, v in r["aircraft"].items())
    assert r["max_abs_change"] < 3.0


def _unet_class_reader():
    """A stand-in for the dense CLIP reader (its weights are 353 MB): a reader with classes() that returns the pinned
    U-Net's class map, so the dense path must give exactly the U-Net path's answers."""
    from iha.segment import load_unet, predict_classes
    unet = load_unet(Path("results/seg_v3/unet.pt"))

    class Maps:
        def classes(self, path):
            return predict_classes(unet, Path(path))
    return Maps(), unet


def test_assess_with_a_class_map_reader():
    """Decision 54: a reader with classes() goes through the U-Net's measurement and reading-quality gate."""
    from iha.assistant import GATE_FILE, assess
    from iha.gate import load_thresholds
    reader, unet = _unet_class_reader()
    gate = load_thresholds(Path(GATE_FILE))
    img, text = Path("examples/uav_sketch.png"), Path("examples/uav_text.txt").read_text().strip()
    r_d, r_u = assess(img, text, gate=gate, reader=reader), assess(img, text, unet, gate=gate)
    assert r_d["ok"] and r_d["perception"] == "clip_dense" and r_u["perception"] == "unet"
    assert r_d["static_margin"] == r_u["static_margin"]
    assert any("dense CLIP" in n for n in r_d["notes"])


def test_demo_dense_scenes(tmp_path):
    """The dense CLIP demo: the U-Net demo's seven scenes with the reader in the U-Net's place (its gate refuses the
    noisy drawing), then the new shape."""
    from iha.assistant import GATE_FILE
    from iha.demo import dense_scenes
    from iha.gate import load_thresholds
    reader, _ = _unet_class_reader()
    rows = dense_scenes(reader, load_thresholds(Path(GATE_FILE)), tmp_path)
    r = {row["scene"]: row["result"] for row in rows}
    assert sorted(r) == list(range(1, 9))
    assert all(r[k]["perception"] == "clip_dense" for k in (1, 2, 5, 8)) and r[7]["perception"] == "none"
    assert r[3].get("partial") and r[4].get("abstained") and "noise" in r[4]["gate_failed"]
    assert "x_battery_m" in rows[1]


def test_weight_parts_join_and_check(tmp_path):
    """The dense CLIP reader's weights are stored in parts (iha.weights, decision 56): the parts join into the original
    file, a damaged part is refused and nothing is written, and without file or parts the answer is False."""
    import hashlib
    import pytest
    from iha import weights as w
    f = tmp_path / "w.pt"
    data = bytes(range(256)) * 1000
    f.write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    ps = w.split(f, 3)
    f.unlink()
    assert [p.name for p in w.parts(f)] == ["w.pt.part1", "w.pt.part2", "w.pt.part3"]
    assert w.ensure(f, sha) and f.read_bytes() == data
    f.unlink()
    b = bytearray(ps[1].read_bytes())
    b[0] ^= 1
    ps[1].write_bytes(bytes(b))
    with pytest.raises(RuntimeError):
        w.ensure(f, sha)
    assert not f.exists() and not w.ensure(tmp_path / "none.pt", sha)


def test_assistant_refuses_a_missing_gate_file():
    """A --gate path that does not exist is an error, not a silent "no gate" (Gemini's G8 review, 21 December)."""
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "-m", "iha.assistant", "--image", "examples/uav_sketch.png", "--text",
                        Path("examples/uav_text.txt").read_text(encoding="utf-8"), "--unet", "results/seg_v3/unet.pt",
                        "--gate", "no_such_gate.json"], capture_output=True, text=True, timeout=300)
    assert r.returncode == 2 and "gate thresholds not found" in r.stderr
