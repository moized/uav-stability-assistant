"""Tests of the other direction: words in, a UAV out; a drawing in, a corrected drawing out (iha/draw/)."""
from pathlib import Path

import numpy as np
import pytest

from iha.draw.data import KEYS, PARTS, loading, record, uav_of
from iha.draw.design import balance, margin, masses, misfit, settle
from iha.draw.text import MEANINGS, PHRASES, numbers_in, true_phrases, write_request
from iha.geometry import FAMILIES, RANGES, sample_uav, structural_cg_positions
from iha.physics import neutral_point
from iha.weights import MODEL, parts

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = [ROOT / "weights" / n for n in ("drawer.pt", "drawer_reader.pt")]
needs_weights = pytest.mark.skipif(not (all(w.is_file() for w in WEIGHTS) and (MODEL.is_file() or parts())), reason="the weights are not here")


def aircraft(seed: int, family: str = "classic"):
    rng = np.random.default_rng(seed)
    u = sample_uav(rng, family)
    return u, neutral_point(u), rng


def test_numbers_with_units_and_percentages():
    n = numbers_in("Kanat 400 g, pil 0,5 kg, açıklık 1,8 m, marj %12,5 olsun. About 10 percent or yüzde 15 or 7 %.")
    assert [(round(x["value"], 4), x["kind"]) for x in n] == [(0.4, "mass"), (0.5, "mass"), (1.8, "length"), (0.125, "percent"), (0.1, "percent"), (0.15, "percent"), (0.07, "percent")]


def test_every_number_of_a_request_has_the_right_meaning():
    for seed in range(40):
        u, x_np, rng = aircraft(seed, FAMILIES[seed % 2])
        d = loading(u, x_np, rng)
        if d is None:
            continue
        q = write_request(rng, record(u, d))
        assert len(q["numbers"]) == len(q["meaning"]) and set(q["meaning"]) <= set(MEANINGS)
        for n, m in zip(q["numbers"], q["meaning"]):
            if m == "margin":
                assert n["kind"] == "percent" and abs(n["value"] - d["margin"]) < 0.006
            elif m in d["struct"] and n["kind"] == "mass":
                assert abs(n["value"] - d["struct"][m]) < 0.006 + 0.03 * d["struct"][m]


def test_words_describe_the_aircraft():
    for seed in range(20):
        u = sample_uav(np.random.default_rng(seed))
        p = {**u.params, "t_tail": float(u.family == "t_tail")}
        said = true_phrases(p)
        assert ("T-tail" in said) == (u.family == "t_tail") and not {"long wing", "short wing"} <= set(said)
        assert all(PHRASES[k][0][1] <= p[PHRASES[k][0][0]] <= PHRASES[k][0][2] for k in said)


def test_design_numbers_give_back_the_aircraft():
    from iha.draw.edit import numbers_of
    for seed in range(10):
        u = sample_uav(np.random.default_rng(seed), "classic")
        w = uav_of([u.params[k] for k in KEYS], "classic")
        assert w.to_dict() == u.to_dict()
        free = [i for i, k in enumerate(KEYS) if k not in ("vh", "vv", "tail_z_ratio")]          # these three follow the tail arm, which is found by iteration
        assert np.allclose(numbers_of(u)[free], np.array([u.params[k] for k in KEYS])[free], rtol=1e-6)


def test_the_eighteen_numbers_survive_the_change_of_scale():
    from iha.draw.drawer import from_z, to_z
    rng = np.random.default_rng(0)
    v = np.array([[rng.uniform(*RANGES[k]) for k in KEYS] for _ in range(50)])
    t, places = rng.random(50) < 0.5, np.c_[rng.uniform(0.05, 0.7, 50), rng.uniform(0, 0.04, 50), rng.uniform(0.2, 0.6, 50), rng.uniform(0.05, 0.5, 50)]
    q = from_z(to_z(v, t, places))
    keep = [i for i, k in enumerate(KEYS) if k != "tail_z_ratio"]
    assert np.allclose(q["values"][:, keep], v[:, keep], rtol=1e-4) and (q["t_tail"] == t).all() and np.allclose(q["places"], places, atol=1e-5)


def request(**kw):
    return {"struct": {}, "struct_x": {}, "tail": None, "comps": {}, "span": None, "margin": None, **kw}


def test_a_draft_is_balanced_with_the_battery():
    u, x_np, _ = aircraft(3)
    st = {k: v for k, v in masses(u, request())[0].items()}
    req = request(struct=st, comps={"battery": [0.5, None], "motor": [0.12, None]}, margin=0.12)
    d = settle([u.params[k] for k in KEYS], False, np.array([0.35, 0.02, 0.4, 0.3]), req)
    x = margin(d["uav"], neutral_point(d["uav"]), d["struct"], d["struct_x"], d["comps"])[1]
    assert abs(x - 0.12) < 0.002 and all(abs(v) < 1e-9 for v in misfit(d["uav"], req).values())
    assert 0.04 <= d["comps"]["battery"][1] / d["uav"].fus_len <= 0.75


def test_a_written_battery_place_moves_the_wing_instead():
    u, x_np, _ = aircraft(5)
    st, sx = masses(u, request())[0], structural_cg_positions(u)
    right = balance(u, x_np, st, sx, {"battery": (0.6, 0.0)}, 0.10)
    req = request(struct=st, comps={"battery": [0.6, right + 0.03]}, margin=0.10, span=u.span)
    d = settle([u.params[k] for k in KEYS], False, np.array([0.35, 0.02, 0.4, 0.3]), req)
    assert d["comps"]["battery"][1] == pytest.approx(right + 0.03) and d["wing_moved"] and abs(d["margin"] - 0.10) < 0.002


def test_a_whole_tail_is_shared_by_area():
    u, *_ = aircraft(1)
    st, assumed = masses(u, request(tail=0.2, struct={"wing": 0.4, "fuselage": 0.7}))
    assert st["htail"] + st["vtail"] == pytest.approx(0.2) and st["htail"] / st["vtail"] == pytest.approx(u.htail.area() / u.vtail.area(symmetric=False)) and not assumed


def test_the_tail_stays_behind_the_wing():
    from dataclasses import replace

    from iha.draw.design import heavy_tail, tidy
    u, *_ = aircraft(0)
    by = u.wing.x_le_root + 0.6 * u.wing.chord_root - u.htail.x_le_root
    on_the_wing = replace(u, htail=replace(u.htail, x_le_root=u.htail.x_le_root + by, x_le_tip=u.htail.x_le_tip + by))
    huge = replace(u, htail=replace(u.htail, semi_span=u.htail.semi_span * 0.6 * u.wing.area() / u.htail.area()))
    assert tidy(u) and not tidy(on_the_wing) and not tidy(huge)
    assert heavy_tail(request(struct={"wing": 0.4}, tail=0.2)) and heavy_tail(request(struct={"wing": 0.4, "htail": 0.15, "vtail": 0.05}))
    assert not heavy_tail(request(struct={"wing": 0.4}, tail=0.15)) and not heavy_tail(request(tail=0.2))


def test_the_smallest_change_reaches_the_margin():
    from iha.draw.correct import smallest_change
    moved = 0
    for seed in range(6):
        u, x_np, _ = aircraft(seed)
        st = masses(u, request())[0]
        comps = {"battery": (0.2, 0.5 * u.fus_len), "motor": (0.1, 0.02 * u.fus_len), "camera": (0.6, 0.62 * u.fus_len)}
        d = smallest_change(u, st, {}, comps)
        moved += abs(d["wing_by"]) > 1e-9
        assert not d["reached"] or abs(d["margin"] - 0.10) < 0.005
        assert 0.04 <= d["comps"]["battery"][1] / u.fus_len <= 0.75 and d["uav"].htail == u.htail
    assert moved                                                              # a heavy camera at the back: the battery alone is not enough


def test_the_picture_shows_the_aircraft_and_its_parts():
    from iha.draw.picture import picture
    u, *_ = aircraft(2)
    im = np.asarray(picture(u, {"battery": (0.5, 0.3 * u.fus_len), "motor": (0.1, 0.02 * u.fus_len)}, size=(420, 260), ss=1)).astype(int)
    blue = (im[..., 2] - im[..., 0] > 60).mean()
    green = ((im[..., 1] - im[..., 0] > 25) & (im[..., 1] - im[..., 2] > 5)).sum()
    assert im.shape == (260, 420, 3) and blue > 0.03 and green > 10


def test_wordings_kept_for_the_test_are_never_used_in_training():
    from iha.draw.text import MORE, word_sentence
    new = {w for k in PHRASES for lang in ("en", "tr") for w in PHRASES[k][1]["unseen"][lang]}
    used = {w for k in PHRASES for lang in ("en", "tr") for w in PHRASES[k][1][lang] + MORE[k][lang]}
    assert not new & used
    rng = np.random.default_rng(0)
    said = [word_sentence(rng) for _ in range(500)]
    assert not any(w in s.lower() for s, _ in said for w in new) and {c for _, k in said for c in k} == set(PHRASES)


def test_a_wish_changes_only_what_it_is_about():
    from iha.draw.drawer import FIELDS
    from iha.draw.edit import change
    plain = np.random.default_rng(0).normal(size=(64, len(FIELDS)))
    asked, k = plain.copy(), FIELDS.index("taper")
    asked[:, k] = 0.3 * np.abs(asked[:, k]) - 1.2
    for seed in range(12):
        u = sample_uav(np.random.default_rng(seed))
        new, names = change(u, asked, plain)
        assert set(names) <= {"taper"} and new.wing.taper <= max(u.wing.taper, 0.6) and new.fus_len == pytest.approx(u.fus_len)
        assert new.htail.area() == pytest.approx(u.htail.area(), rel=1e-4) and new.family == u.family


def test_the_page_has_its_examples_and_the_readmes_numbers():
    import json

    from iha.studio import DRAWINGS, ERRORS, PAGE, example
    readme = (ROOT / "README.md").read_text(encoding="utf-8").replace("**", "")
    for name, familiar, new in ERRORS:
        assert f"| {familiar} | {new} |" in readme or f"| {familiar} / 8.1 | {new} / 13.1 |" in readme, name
    for i, (_, folder, hidden) in enumerate(DRAWINGS):
        e = example(i)
        assert e["image"].startswith("data:image/") and "Wingspan" in e["text"]
        assert hidden == (e["image"] != example(0)["image"] and folder == "")
    assert "__" not in PAGE.replace("__EXAMPLES__", "").replace("__DRAWINGS__", "").replace("__ERRORS__", "") and json.dumps(e)


def number(text: str) -> dict:
    return numbers_in(text)[0]


def test_a_message_is_read_with_its_endings_and_directions():
    from iha.draw.talk import named, plain, step
    for text, part in (("Pili 600 grama düşür", "battery"), ("Gövdeyi 900 g yap", "fuselage"), ("a horizontal tail of 50 g", "htail"), ("kuyruğu 80 g yap", "whole tail"), ("marjı %15'e çıkar", "margin"),
                       ("Kanat açıklığı 200 cm", "span"), ("something else 90 g", None), ("battery and motor 90 g", "motor")):
        assert named(plain(text), number(plain(text))) == part, text
    for text, way in (("make the battery 100 g lighter", -1), ("cut the battery by 80 g", -1), ("increase the battery by 80 g", 1), ("pili 50 g azalt", -1), ("bataryayı 50 g artır", 1), ("Pili 600 grama düşür", 0),
                      ("battery 700 g", 0), ("reduce the battery to 400 g", 0), ("change the battery by 80 g", None)):
        assert step(text, number(plain(text)), plain(text)) == way, text


@needs_weights
def test_a_conversation_changes_only_what_is_said():
    from iha.draw.design import Designer
    from iha.draw.talk import revise
    des = Designer(threads=2)
    a = des("Wing 400 g, fuselage 700 g, tail 60 g, battery 500 g, motor 150 g. Margin 10 %.", k=16, check=False)
    b = revise(a, "Pili 600 grama düşür", des)
    assert b["comps"]["battery"][0] == pytest.approx(0.6) and b["struct"] == a["struct"] and b["uav"].htail == a["uav"].htail and abs(b["margin"] - 0.10) < 0.005
    c = revise(b, "margin 15 % and add a 200 g camera", des)
    assert c["comps"]["camera"][0] == pytest.approx(0.2) and c["comps"]["battery"][0] == pytest.approx(0.6) and abs(c["margin"] - 0.15) < 0.005
    e = revise(c, "hello there", des)
    assert not e["understood"] and e["uav"].wing == c["uav"].wing and not revise(c, "change the battery by 80 g", des)["understood"]


def test_a_kind_of_aircraft_it_does_not_know_is_named():
    from iha.draw.design import other_kind
    from iha.draw.text import MORE, PHRASES
    for text, kind in (("Draw a flying wing without a tail.", "a flying wing"), ("Kuyruksuz bir İHA çiz.", "a flying wing"), ("a UAV with a V-tail", "a V-tail"),
                       ("V kuyruklu olsun", "a V-tail"), ("Can you draw a quadcopter?", "an aircraft with rotors"), ("Çift kanatlı uçak çiz", "a biplane")):
        assert other_kind(text) == kind, text
    strings = lambda x: [x] if isinstance(x, str) else [w for y in (x.values() if isinstance(x, dict) else x) for w in strings(y)] if isinstance(x, (dict, list, tuple)) else []
    known = strings([list(PHRASES.values()), list(MORE.values())])
    assert len(known) > 100 and not any(other_kind(w) for w in known)
    assert other_kind("Draw a UAV with a T-tail. Wing 400 g, no tail mass given.") is None


@needs_weights
def test_the_users_sentence_becomes_a_balanced_uav():
    from iha.draw.design import Designer, tidy
    des = Designer(threads=2)
    d = des("wing 400 g, fuselage 700 g, battery 500 g, tail 200 g. Generate the UAV which has around 10% margin", k=16, check=False)
    assert d["read"]["struct"] == pytest.approx({"wing": 0.4, "fuselage": 0.7}) and d["read"]["tail"] == pytest.approx(0.2) and d["read"]["margin"] == pytest.approx(0.10)
    assert abs(d["margin"] - 0.10) < 0.01 and d["struct"]["wing"] == pytest.approx(0.4) and d["comps"]["battery"][0] == pytest.approx(0.5)
    assert tidy(d["uav"]) and d["struct"]["htail"] + d["struct"]["vtail"] == pytest.approx(0.2) and any("heavy for this tail" in n for n in d["notes"])
    t = des("T kuyruklu, uzun ince kanatlı bir İHA çiz. Pil 400 g, kanat 500 g, gövde 600 g.", k=16, check=False)
    assert t["read"]["words"] == ["long wing", "T-tail"] and t["uav"].family == "t_tail" and t["uav"].span ** 2 / t["uav"].wing.area() > 8.5
