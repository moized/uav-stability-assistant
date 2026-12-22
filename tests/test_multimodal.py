"""Tests of the two-tower model's parts (decision 58). No trained weights and no download are needed: the network tests
build CLIP's architecture with random weights."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from iha.dataset import OOD_RANGES                                              # noqa: E402
from iha.geometry import sample_uav                                             # noqa: E402
from iha.partslist import (CLASSES, HELD_OUT, NAMES, assemble, find_numbers,     # noqa: E402
                           sentences, value, write_list)
from iha.physics import payload, structural_masses                               # noqa: E402
from iha.soft_measure import measure                                             # noqa: E402
from iha.text import describe, parse                                             # noqa: E402


def _uav(seed: int, ood: bool = False):
    return sample_uav(np.random.default_rng(seed), ranges=OOD_RANGES if ood else None)


def _masks(uavs, rot: float = 4.0, ss: int = 4) -> "torch.Tensor":
    """Exact class coverage of each aircraft's drawing (anti-aliased), rotated a little like the sketches."""
    from PIL import Image, ImageDraw

    from iha.render import CLASSES as MASK, DRAW_ORDER, _transform
    out = []
    for u in uavs:
        polys, to_px, _ = _transform(u, 256, 12, rot, (3.0, -4.0), 0.95)
        big = Image.new("L", (256 * ss, 256 * ss), 0)
        d = ImageDraw.Draw(big)
        for part in DRAW_ORDER:
            for poly in polys[part]:
                d.polygon([((x + 0.5) * ss - 0.5, (y + 0.5) * ss - 0.5) for x, y in (to_px(*p) for p in poly)], fill=MASK[part])
        a = np.asarray(big)
        out.append(np.stack([(a == c).reshape(256, ss, 256, ss).mean((1, 3)) for c in range(5)]))
    return torch.from_numpy(np.stack(out)).float()


@pytest.mark.parametrize("ood", [False, True])
def test_measurement_is_below_a_pixel(ood):
    from iha.clip_landmarks import physical_vector
    uavs = [_uav(s, ood) for s in range(12)]
    v, span, ok, fin = measure(_masks(uavs), with_fin=True)
    assert bool(ok.all())
    err = (v.numpy() - np.stack([physical_vector(u) for u in uavs])) * span.numpy()[:, None]
    assert np.abs(err).max() < 1.0 and np.sqrt((err ** 2).mean()) < 0.3          # pixels of the 256 px drawing
    c_v = np.array([u.vtail.chord_root / u.span for u in uavs])
    assert np.corrcoef(fin.numpy(), c_v)[0, 1] > 0.9


def test_measurement_passes_gradients_and_flags_an_empty_drawing():
    p = _masks([_uav(1)]).requires_grad_()
    v, _, ok = measure(p)
    v[:, 1:].sum().backward()
    assert bool(ok[0]) and torch.isfinite(p.grad).all() and float(p.grad.abs().sum()) > 0
    empty = torch.zeros(1, 5, 256, 256)
    empty[:, 0] = 1
    assert not bool(measure(empty)[2][0])


def test_numbers_and_units():
    assert value("0,878", "kg") == (0.878, "mass") and value("1,234", "g") == (1.234, "mass")
    assert value("2,53", "m") == (2.53, "length") and value("463", "mm")[0] == pytest.approx(0.463)
    t = "It cruises at 15 m/s with a 0.5 m2 wing. Battery 470 g at 30 cm; motor 3.3oz, burundan 2,5cm."
    assert [(round(n["value"], 4), n["kind"]) for n in find_numbers(t)] == [
        (0.47, "mass"), (0.3, "length"), (0.0936, "mass"), (0.025, "length")]


def test_labels_of_written_lists_give_the_values_back():
    rng = np.random.default_rng(0)
    for i in range(60):
        u = _uav(i)
        st, comps = structural_masses(u, rng), payload(u, rng)
        w = write_list(rng, u.span, st, comps, held_out=i % 4 == 0)
        assert len(w["numbers"]) == len(w["classes"]) and set(w["classes"]) <= set(CLASSES)
        cut = sentences(w["text"])
        piece = [next(k for k, (a, b) in enumerate(cut) if a <= n["start"] < b) for n in w["numbers"]]
        got = assemble(w["numbers"], w["classes"], piece)
        assert got["span"] == pytest.approx(u.span, rel=0.02) and set(got["struct"]) == set(st)
        for k in st:
            assert got["struct"][k] == pytest.approx(st[k], rel=0.03, abs=0.003), w["text"]
        for k, (m, x) in comps.items():
            assert got["comps"][k] == (pytest.approx(m, rel=0.03, abs=0.003), pytest.approx(x, rel=0.02, abs=0.013)), w["text"]


def test_held_out_names_are_not_training_names():
    for lang, groups in HELD_OUT.items():
        train = {n.lower() for names in NAMES[lang].values() for n in names}
        assert not {n.lower() for names in groups.values() for n in names} & train


def test_template_classes_match_the_rule_based_parser():
    rng = np.random.default_rng(1)
    u = _uav(3)
    st, comps = structural_masses(u, rng), payload(u, rng)
    text = describe(u.span, st, comps)
    w = write_list(rng, u.span, st, comps, template=1.0)
    assert w["text"] == text
    cut = sentences(text)
    piece = [next(k for k, (a, b) in enumerate(cut) if a <= n["start"] < b) for n in w["numbers"]]
    got, want = assemble(w["numbers"], w["classes"], piece), parse(text)
    from iha.multimodal import same_list
    assert same_list(got, want) and list(got["comps"]) == list(want["comps"])


@pytest.fixture(scope="module")
def model():
    import logging

    open_clip = pytest.importorskip("open_clip")

    from iha.end2end import CLIP_NAME, QUICK_GELU
    from iha.multimodal import TwoTowerCLIP
    logging.disable(logging.WARNING)
    torch.manual_seed(0)
    clip, _, _ = open_clip.create_model_and_transforms(CLIP_NAME, pretrained=None, force_quick_gelu=QUICK_GELU)
    logging.disable(logging.NOTSET)
    return TwoTowerCLIP(clip).float().eval()


def test_every_number_is_found_among_the_tokens():
    from iha.multimodal import Lists
    lists, rng = Lists(), np.random.default_rng(2)
    texts = []
    for i in range(20):
        u = _uav(i)
        texts.append(write_list(rng, u.span, structural_masses(u, rng), payload(u, rng))["text"])
    # one sentence far beyond CLIP's 77 tokens: nothing may be cut
    texts.append("Equipment: " + ", ".join(f"servo number {k} {10 + k} g at {20 + k} cm from the nose" for k in range(20)))
    b = lists(texts)
    flat = [(t, n) for t, nums in zip(texts, b["numbers"]) for n in nums]
    assert len(flat) == len(b["at"]) == sum(len(find_numbers(t)) for t in texts) and b["tokens"].shape[1] <= 77
    for (t, n), at, piece in zip(flat, b["at"].tolist(), b["piece"].tolist()):
        assert lists.tok.decode([int(b["tokens"][piece, at])]).strip() == t[n["end"] - 1]


def test_reading_does_not_depend_on_the_batch(model):
    from iha.multimodal import Lists
    lists = Lists()
    texts = ["Battery 470 g at 30 cm from the nose.", "Wingspan 180 cm. Structure: wing 700 g, fin 30 g; motor 90 g at 2 cm."]
    both = lists(texts)
    with torch.no_grad():
        q = model.read(both["tokens"], both["at"], both["piece"])
        one = lists(texts[:1])
        a = model.read(one["tokens"], one["at"], one["piece"])
    assert torch.allclose(q[:2], a, atol=0.15 * float(a.abs().mean()) + 1e-3)


def test_training_starts_from_the_dense_reader(model):
    """The detail branch's last layer starts at zero: before training the mask is the dense reader's, with the class
    weights of its loss taken out."""
    x, gray = torch.randn(2, 3, 224, 224), torch.randn(2, 1, 256, 256)
    with torch.no_grad():
        got, _ = model.see(x, gray)
        want = model.image(x) - model.log_w
    assert float((got - want).abs().mean()) < 0.1 * float(want.std())


def test_scale_check_follows_the_size(model):
    """The implied wingspan is equivariant: an aircraft twice as long, with areas' masses four times and lengths'
    masses twice as large, gives twice the wingspan. The written wingspan plays no part."""
    from iha.clip_landmarks import physical_vector
    from iha.multimodal import implied_span
    u = _uav(5)
    rng = np.random.default_rng(3)
    st, comps = structural_masses(u, rng), payload(u, rng)
    items = {"span": u.span, "struct": st, "comps": comps}
    big = {"span": 1.0, "struct": {k: m * (2 if k == "fuselage" else 4) for k, m in st.items()},
           "comps": {k: (m, 2 * x) for k, (m, x) in comps.items()}}
    v = physical_vector(u)
    assert implied_span(model, v, big)[0] == pytest.approx(2 * implied_span(model, v, items)[0], rel=1e-4)


def test_a_tail_that_measures_zero_does_not_stop_training():
    """Early in training a redrawn drawing can be read without a tail; its chords are then zero."""
    from iha.multimodal import height_features, scale_features
    v = np.array([1.0, 0.3, 0.2, 0.32, 0.1, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
    items = {"struct": {"wing": 1.0, "htail": 0.1, "vtail": 0.05, "fuselage": 0.8}, "comps": {"battery": (0.4, 0.3)}, "span": 2.0}
    assert np.isfinite(height_features(v, 0.0, None)).all() and np.isfinite(height_features(v, 0.0, items)).all()
    assert np.isfinite(scale_features(v, items)).all()


def test_differentiable_physics_matches_the_formula():
    from iha.baselines import _cg, perceived_positions
    from iha.classical import analytic_neutral_point, scale_geometry
    from iha.clip_hybrid import from_vector
    from iha.clip_landmarks import physical_vector
    from iha.multimodal import formula_margin
    rng = np.random.default_rng(4)
    for s in range(5):
        u = _uav(s, ood=s % 2 == 1)
        st, comps = structural_masses(u, rng), payload(u, rng)
        p = parse(describe(u.span, st, comps))
        v = physical_vector(u)
        G = scale_geometry(from_vector(v), p["span"])
        want = 100 * (analytic_neutral_point(G["wing"], G["htail"]) - _cg(p, perceived_positions(G))) / G["wing"].mac()
        assert formula_margin(v, {**p, "cg_x": None}) == pytest.approx(want, abs=1e-6)


def test_margin_error_reaches_both_towers(model):
    """One backward pass of the static-margin error gives gradients to the image tower and to the text tower."""
    from iha.multimodal import Lists, neutral_point, soft_cg, trainable
    u = _uav(7)
    rng = np.random.default_rng(5)
    w = write_list(rng, u.span, structural_masses(u, rng), payload(u, rng), template=1.0)
    groups = trainable(model)
    b = {**Lists()([w["text"]], [w["numbers"]]), "classes": torch.tensor([CLASSES.index(c) for c in w["classes"]]),
         "span": torch.tensor([u.span], dtype=torch.float64), "texts": [w["text"]]}
    logits, patch = model.see(torch.randn(1, 3, 224, 224), torch.randn(1, 1, 256, 256))
    # an untrained mask has no planform, so the true mask is blended in; the gradient path is the model's own
    prob = 0.999 * _masks([u]) + 0.001 * logits.softmax(1)
    z = model.match(model.read(b["tokens"], b["at"], b["piece"]), model.regions(patch, prob), b["owner"])
    v, _, ok = measure(prob)
    assert bool(ok[0])
    x_np, mac = neutral_point(v)
    cg, has = soft_cg(b, z, v)
    ((x_np - cg) / mac).sum().backward()
    assert bool(has[0])
    for tower in ("image_tower", "text_tower", "decoder"):
        assert sum(float(p.grad.abs().sum()) for p in groups[tower] if p.grad is not None) > 0, tower
    model.zero_grad(set_to_none=True)


def _two_drawings_one_without_a_tail(model):
    """A batch of two aircraft with their lists; in the second drawing no pixel is read as tail."""
    from iha.multimodal import Lists, exact_vector
    us, rng = [_uav(7), _uav(8)], np.random.default_rng(5)
    ws = [write_list(rng, u.span, structural_masses(u, rng), payload(u, rng), template=1.0) for u in us]
    b = {**Lists()([w["text"] for w in ws], [w["numbers"] for w in ws]), "classes": torch.tensor([CLASSES.index(c) for w in ws for c in w["classes"]]),
         "span": torch.tensor([u.span for u in us], dtype=torch.float64), "texts": [w["text"] for w in ws],
         "v": torch.from_numpy(np.stack([exact_vector({"geometry": u.to_dict()}) for u in us]))}
    prob = _masks(us)
    prob[1, 0] += prob[1, 3]                                                   # the second tail becomes background
    prob[1, 3] = 0
    z = torch.randn(len(b["classes"]), len(CLASSES), requires_grad=True)
    return b, prob.clone().requires_grad_(True), z


def test_a_drawing_without_a_tail_does_not_poison_the_gradients(model):
    """Seed 1 of the final test met one early in training: its tail chord was zero, the physics divided by it, and every weight
    became NaN although the aircraft did not count."""
    from iha.multimodal import huber, margin_errors
    b, prob, z = _two_drawings_one_without_a_tail(model)
    v, _, ok = measure(prob)
    assert ok.tolist() == [True, False] and v[1, 7].item() == 0
    e, keep = margin_errors(b, z, v, ok)
    assert keep.tolist() == [True, False]
    huber(e[keep], 3.0).mean().backward()
    assert torch.isfinite(prob.grad).all() and torch.isfinite(z.grad).all()
    assert float(prob.grad[0].abs().sum()) > 0 and float(prob.grad[1].abs().sum()) == 0


def test_range_split_aircraft_never_overlap():
    f = Path("results/range_split_v1/split.json")
    sp = json.loads(f.read_text(encoding="utf-8"))
    assert not set(sp["inner"]) & set(sp["outer"])


class _FakeModel:
    """The two-tower model's interface (iha.multimodal.MultimodalReader) with a true planform and rule-based reading, so
    the assistant's own logic can be tested without weights."""

    def __init__(self, uav, wrong_list: bool = False):
        self.uav, self.wrong_list = uav, wrong_list

    def look(self, image):
        from iha.multimodal import exact_vector
        return {"v": exact_vector({"geometry": self.uav.to_dict()}), "span_px": 200.0, "ok": True, "fin": 0.05,
                "regions": None, "classes": np.zeros((256, 256), np.uint8)}

    def read(self, text, seen=None):
        p = parse(text)
        if self.wrong_list:
            p["struct"]["wing"] *= 2
        return {**{k: p[k] for k in ("span", "struct", "struct_x", "comps")}, "cg_x": None, "unplaced": []}

    def height(self, seen, items):
        return self.uav.htail.z / self.uav.params["l_t"]

    def check(self, seen, items):
        b = self.uav.span
        out = {"implied_span_m": b, "low_m": 0.9 * b, "high_m": 1.1 * b}
        if items.get("span"):
            out.update(z=0.0, threshold=3.0, agrees=bool(abs(np.log(items["span"] / b)) < 0.2))
        return out


def test_a_shape_that_is_no_aircraft_is_refused(tmp_path, monkeypatch):
    """An upside-down drawing is read as an aircraft with its tail ahead of the wing, with next to no tail, or with a wingspan
    that could be anything. The assistant asks whether the nose is up instead of answering (or dividing by zero)."""
    import iha.multimodal as mm
    from iha.assistant import assess
    from iha.physics import neutral_point, realistic_layout
    u = _uav(3)
    st, comps, _ = realistic_layout(u, neutral_point(u), np.random.default_rng(0))
    text, img = describe(u.span, st, comps), Image.new("RGB", (256, 256), "white")
    good = _FakeModel(u).look(img)
    assert assess(img, text, reader=_FakeModel(u))["ok"]
    ahead, tiny = good["v"].copy(), good["v"].copy()
    ahead[[6, 8]] = ahead[1] - 0.3
    tiny[[7, 9]] = 0.005
    for v, list_ in ((ahead, text), (ahead, None), (tiny, text)):
        model = _FakeModel(u)
        model.look = lambda image, v=v: {**good, "v": v}
        r = assess(img, list_, reader=model)
        assert not r["ok"] and "Is the nose up" in r["message"]
    reader = object.__new__(mm.MultimodalReader)
    reader.model, reader.meta = None, {"z_threshold": 3.0}
    monkeypatch.setattr(mm, "implied_span", lambda model, v, items: (2.0, 3e5))
    out = reader.check(good, {"struct": {"wing": 1.0}, "span": 2.0})
    assert 0 < out["low_m"] < out["high_m"] < float("inf")
    lost = _FakeModel(u)
    lost.check = lambda seen, items: out
    assert "Is the nose up" in assess(img, text, reader=lost)["message"]


def test_the_assistant_uses_both_inputs(tmp_path):
    """A right list gives the margin of the true aircraft. A wrong or a missing wingspan is answered with the size that
    masses and drawing imply together and the margin it would mean. Where the model misreads a list in the documented form the
    exact reader's numbers are used and named; in any other list the disagreement is a warning."""
    from iha.assistant import assess
    from iha.physics import neutral_point, realistic_layout
    u = _uav(3)
    st, comps, _ = realistic_layout(u, neutral_point(u), np.random.default_rng(0))
    text = describe(u.span, st, comps)
    Image.new("RGB", (256, 256), "white").save(tmp_path / "any.png")                    # the fake model does not look at it
    right = assess(tmp_path / "any.png", text, reader=_FakeModel(u))
    assert right["ok"] and not right["conflicts"] and right["perception"] == "clip_multimodal"
    json.dumps(right)                                                          # the command line prints the answer as JSON
    wrong_text = text.replace(f"Wingspan {100 * u.span:.0f} cm", f"Wingspan {60 * u.span:.0f} cm")
    assert wrong_text != text
    wrong = assess(tmp_path / "any.png", wrong_text, reader=_FakeModel(u))
    assert any("masses and the drawing's proportions together fit" in c for c in wrong["conflicts"])
    assert abs(wrong["static_margin"] - right["static_margin"]) > 0.02                 # believing it changes the answer
    assert wrong["size_check"]["margin_with_implied_span"] == pytest.approx(right["static_margin"], abs=0.01)
    missing = assess(tmp_path / "any.png", text.replace(f"Wingspan {100 * u.span:.0f} cm. ", ""), reader=_FakeModel(u))
    assert missing["partial"] and missing["missing"] == ["the wingspan"] and f"about {100 * u.span:.0f} cm" in missing["message"]
    assert missing["size_check"]["margin_with_implied_span"] == pytest.approx(right["static_margin"], abs=0.01)
    lo, hi = missing["size_check"]["margin_range"]
    assert lo < missing["size_check"]["margin_with_implied_span"] < hi
    second = assess(tmp_path / "any.png", text, reader=_FakeModel(u, wrong_list=True))       # misread, but the form is exact
    assert second["static_margin"] == pytest.approx(right["static_margin"], abs=1e-9) and not second["conflicts"]
    assert "the model did not read the mass of the wing as written" in second["message"]
    dropped = text.replace("; battery", "; spare 0.05 kg at 1 m; battery")                      # an item that the rules do not read
    second = assess(tmp_path / "any.png", dropped, reader=_FakeModel(u, wrong_list=True))
    assert any("second, rule-based reader" in c and "wing" in c for c in second["conflicts"])
    absurd = {**comps, "battery": (3.0, 0.95 * u.fus_len)}
    far = assess(tmp_path / "any.png", describe(u.span, st, absurd), reader=_FakeModel(u))
    assert far["static_margin"] < -0.6 and any("far outside any sensible design" in c for c in far["conflicts"])


def test_a_stopped_run_goes_on_with_the_batches_it_would_have_seen():
    from dataclasses import asdict

    from iha.multimodal import Batches, Lists
    from iha.physics import neutral_point
    pytest.importorskip("open_clip")
    draws = []
    for i in range(6):
        u = _uav(i)
        g = u.to_dict() if hasattr(u, "to_dict") else asdict(u)
        draws.append({"geometry": g, "geometry_id": f"g{i:05d}", "images": {"sketch": "not used"}, "x_np": neutral_point(u)})
    lists, prep = Lists(), lambda im: torch.from_numpy(np.asarray(im, np.float32).transpose(2, 0, 1).copy())
    make = lambda skip: list(Batches(Path("."), draws, prep, lists, np.random.default_rng([0, 2]), 2, 1, 4, redraw=1.0, skip=skip))
    whole, rest = make(0), make(3)
    assert len(whole) == 4 and len(rest) == 1
    for k in ("x", "y", "v", "tokens", "classes"):
        assert torch.equal(whole[3][k], rest[0][k])
    assert whole[3]["texts"] == rest[0]["texts"] and whole[3]["texts"] != whole[2]["texts"]


def test_one_word_in_the_list_tells_the_height_of_the_tail(tmp_path):
    """The top view does not show how high the tail sits. "T-tail" or "low tail" in the list, in English or Turkish, moves the
    neutral point the right way; without a word the typical height is assumed and the answer says so."""
    from iha.assistant import assess
    from iha.freetext import tail_type
    from iha.physics import neutral_point, realistic_layout
    assert [tail_type(t) for t in ("It has a T-tail.", "T kuyruklu bir uçak", "Low tail, on the fuselage.", "Alçak kuyruk.")] == ["t_tail"] * 2 + ["low"] * 2
    assert [tail_type(t) for t in (None, "Horizontal tail 202 g, fin 138 g.", "Yatay kuyruk 202 g.", "T-tail or low tail?")] == [None] * 4
    u = _uav(3)
    st, comps, _ = realistic_layout(u, neutral_point(u), np.random.default_rng(0))
    text, model = describe(u.span, st, comps), _FakeModel(u)
    Image.new("RGB", (256, 256), "white").save(tmp_path / "any.png")
    model.height = lambda seen, items: 0.157
    plain, t, low = (assess(tmp_path / "any.png", text + w, reader=model) for w in ("", " It has a T-tail.", " Alçak kuyruk."))
    assert low["static_margin"] < plain["static_margin"] < t["static_margin"]             # a high tail stands in weaker downwash
    assert "write 'T-tail' or 'low tail'" in plain["message"] and "follows the text (T-tail)" in t["message"]
    assert t["x_cg_m"] == plain["x_cg_m"] and not t["conflicts"]


def test_real_aircraft_lists_give_the_teams_own_centre_of_gravity():
    """The published lists, as typed in, balance where each team says: within rounding for BRICK, whose table places every
    part. Bell-Air's leaves 2.05 of 9.21 lb without a position, so its list alone balances up to 5 % MAC away."""
    from iha.eval_real_aircraft import TEAM_MARGIN, cases
    rows = {r["name"]: r for r in cases()}
    assert len(rows) == 11 and set(TEAM_MARGIN) == {n for n in rows if not n.startswith("Cornell")}
    assert all(abs(rows[f"UNSW BRICK M{m}"]["team_cg_minus_list_pct_mac"]) < 0.05 for m in (1, 2, 3))
    assert all(2 < abs(rows[f"UCLA Bell-Air M{m}"]["team_cg_minus_list_pct_mac"]) < 5 for m in (1, 2, 3))
    for r in rows.values():                                  # every part ends up behind the nose, and the list is complete
        p = parse(r["text"])
        assert not p["missing"] and set(p["struct_x"]) == {"wing", "htail", "vtail", "fuselage"}
        assert all(x > 0 for _, x in p["comps"].values()) and "battery" in p["comps"]


def test_real_aircraft_tail_arms_match_the_reports():
    """Quarter chord to quarter chord: 3.94 ft for BRICK (Table 5.1) and 33.12 in for Bell-Air (three-view)."""
    from iha.eval_real_aircraft import BELL_AIR, BRICK
    from iha.real_examples import IN, uav_from_report
    assert abs(uav_from_report(BRICK).params["l_t"] / IN - 12 * 3.94) < 0.1
    assert abs(uav_from_report(BELL_AIR).params["l_t"] / IN - 33.12) < 0.1


def test_the_demo_shows_the_real_aircraft_with_the_middle_error():
    from iha.eval_real_aircraft import DEMO_CANDIDATES, off, summary
    assert off(18.0, (17.8, 18.4)) == 0.0 and abs(off(20.0, (17.8, 18.4)) - 1.6) < 1e-9 and abs(off(10.0, (17.8, 18.4)) + 7.8) < 1e-9
    def run(e):
        return {"margin_pct": 10.0 + e, "stable": True, "minus_team": e, "minus_physics": e, "warnings": []}
    rows = {n: {"as_written": {"m": run(e)}, "low_tail": {"m": run(e)}} for n, e in zip(DEMO_CANDIDATES, (6.0, -4.0, 0.5))}
    s = summary(rows)
    assert s["demo_aircraft"]["chosen"] == DEMO_CANDIDATES[1] and s["as_written"]["m"]["median_abs_minus_team"] == 4.0
    rows[DEMO_CANDIDATES[2]]["as_written"]["m"] = {**run(0.0), "margin_pct": None, "stable": None, "minus_team": None}
    assert summary(rows)["demo_aircraft"]["chosen"] == DEMO_CANDIDATES[0]          # no answer: the largest error


def test_a_list_in_the_documented_form_is_never_misread():
    """In a list of the documented form, what the model leaves out or misplaces comes from the rule-based reader, which is exact
    there, and the answer names it. In any other form nothing is replaced: the assistant asks or warns."""
    from iha.assistant import _model_reads_list, _read_text
    text = ("Wingspan 183 cm. Structure: wing 2595 g at 50 cm from the nose, horizontal tail 399 g, fin 127 g, fuselage 1048 g. "
            "Equipment: receiver 23 g at 24 cm from the nose; gyroscope 23 g at 24 cm from the nose; winglets 408 g at 64 cm from "
            "the nose; battery 957 g at 25 cm from the nose.")
    rules = _read_text(text)
    full = {"avionics": (0.023, 0.24), "other": (0.023, 0.24), "battery": (0.957, 0.25), "other (2)": (0.408, 0.64)}
    base = {"span": 1.83, "struct": dict(rules["struct"]), "struct_x": {"wing": 0.5}, "cg_x": None, "unplaced": [], "comps": full}

    class Reader:
        def __init__(self, **change):
            self.got = {**base, **change}

        def read(self, text, seen=None):
            return {**self.got, "comps": dict(self.got["comps"])}

    read = lambda text, **change: _model_reads_list(Reader(**change), text, None, _read_text(text))
    r = read(text)                                            # all read as written: the model's own reading stays
    assert not r["corrected"] and not r["missing"] and not r["differs"] and set(r["comps"]) == {"avionics", "gyroscope", "battery", "winglets"}
    some = {k: full[k] for k in ("avionics", "battery")}                              # one of two equal parts is missing too
    for change, said in ((dict(comps=some, unplaced=["other"]), ["gyroscope (23 g at 24 cm)", "winglets (408 g at 64 cm)"]),
                         (dict(comps={**full, "battery": (0.957, 0.64)}), ["battery (957 g at 25 cm)", "a number that belongs to no part"]),
                         (dict(span=1.38), ["the wingspan"]), (dict(struct_x={"htail": 0.5}), ["the position of the wing"])):
        r = read(text, **change)
        assert r["corrected"] == said and not r["missing"] and not r["differs"]
        assert all(r[k] == rules[k] for k in ("span", "struct", "struct_x", "comps"))
    free = text.replace("winglets 408 g at 64 cm from the nose", "and 408 g of winglets, 64 cm behind the nose")
    r = read(free, comps=some, unplaced=["other"])
    assert not r["corrected"] and r["missing"]


def test_the_exact_reader_is_trusted_only_when_it_read_every_item():
    from iha.assistant import _read_text
    from iha.eval_real_aircraft import cases
    good = ("Wingspan 183.5 cm. Structure: wing 2595.5 g at 50.5 cm from the nose, horizontal tail 399 g, fin 127 g, fuselage 1048 g. "
            "Equipment: camera 80.5 g at 24.5 cm from the nose; battery 957 g at 25 cm from the nose.")
    assert _read_text(good)["listed"] and _read_text(good + " T-tail.")["listed"]
    assert all(_read_text(r["text"])["listed"] for r in cases())
    for bad in (good.replace("camera 80.5 g", "camera 0.08 kg"), good.replace("camera 80.5 g at", "battery 80.5 g at"),
                good.replace("fin 127 g,", "fin 127 g, tail boom 200 g,"), good.replace("80.5 g at 24.5 cm", "80.5g at 24.5cm")):
        assert not _read_text(bad).get("listed"), bad


def test_the_comparisons_come_back_from_the_saved_predictions(tmp_path):
    """--what compare rebuilds the final test's means, spreads and paired reductions from the prediction files alone."""
    import shutil

    from iha.eval_multimodal import OUT, compare
    for f in [*OUT.glob("final_seed*.json"), *OUT.glob("predictions_final_seed*.csv"), *OUT.glob("predictions_range_seed*_redraw*_outer.csv")]:
        shutil.copyfile(f, tmp_path / f.name)
    got, want = compare(tmp_path, n=50), json.loads((OUT / "summary_final.json").read_text(encoding="utf-8"))
    ablation = got.pop("ablation")
    assert set(got) == set(want)
    for k, v in want.items():
        if ".vs_" in k:                                       # the intervals depend on the number of resamples, the rest does not
            assert [x["red"] for x in got[k]] == pytest.approx([x["red"] for x in v]) and all(x["red"] > 0 for x in v)
        else:
            assert got[k] == pytest.approx(v)
    for s, v in ablation.items():
        if s != "mean":
            saved = json.loads((OUT / f"range_{s}_redraw_nomargin.json").read_text(encoding="utf-8"))
            assert v["without_it"] == pytest.approx(saved["splits"]["outer"]["errors"]["vlm"]["median"])
