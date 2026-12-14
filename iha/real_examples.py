"""Real aircraft for the external test: geometry and masses extracted by hand from published design reports, and an
independent check of our physics against the stability values the teams report.

VIPER (Embry-Riddle Aeronautical University, AIAA DBF 2024-2025, "Top 3 design reports" PDF):
  wing  Table 4-4 (p. 143 of the PDF): span 72.0 in, root chord 17.0 in, taper 0.70, zero quarter-chord sweep,
        MAC 14.6 in; leading edge at the root 18.9 in behind the nose (three-view, p. 165)
  tails Table 4-8 (p. 145): horizontal tail 24.0 in span x 10.0 in chord; fin 14.0 in, chords 12.0 / 8.4 in;
        tail trailing edge at the overall length 69.2 in (three-view)
  tail height: CGz of the tail minus CGz of the wing, Table 5-4 (p. 163)
  reported: neutral point 42.8 % MAC (DATCOM) and 43.4 % MAC (SURFACES, a vortex-lattice code), static margin
        17.8 % and 18.4 % at the mission-2 centre of gravity, 23.30 in behind the nose (Tables 4-11, 5-4)
Only our extracted numbers are kept here; the report itself is not redistributed.

Run: python -m iha.real_examples --out results/real_v1     (AVL is added when AVL_BIN is set)
     python -m iha.real_examples --out results/real_v1 --pdf top3_2025.pdf --unet results/seg_v2/unet.pt
     (the second form also runs the assistant on the three-view; the PDF is downloaded by the user from AIAA DBF and
      is not part of the repository; pdftoppm from poppler-utils is needed)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from iha.geometry import UAV, Trapezoid
from iha.physics import neutral_point

IN = 0.0254

VIPER = {
    "name": "VIPER", "source": "AIAA DBF 2024-2025 top-3 design reports, Embry-Riddle Aeronautical University",
    "wing": {"x_le_root_in": 18.9, "root_chord_in": 17.0, "taper": 0.70, "semi_span_in": 36.0},
    "htail": {"x_le_in": 59.2, "chord_in": 10.0, "semi_span_in": 12.0, "z_above_wing_in": 0.02 - (-2.80)},
    "fin": {"x_le_in": 57.2, "root_chord_in": 12.0, "tip_chord_in": 8.4, "height_in": 14.0},
    "length_in": 69.2, "fuselage_width_in": 6.0,
    "reported": {"np_pct_mac": {"DATCOM": 42.8, "SURFACES": 43.4}, "static_margin_pct": {"DATCOM": 17.8, "SURFACES": 18.4},
                 "x_cg_m2_in": 23.30},
}


def uav_from_report(d: dict) -> UAV:
    w, h, f = d["wing"], d["htail"], d["fin"]
    c_t = w["root_chord_in"] * w["taper"]
    x_le_tip = w["x_le_root_in"] + 0.25 * (w["root_chord_in"] - c_t)          # zero quarter-chord sweep
    wing = Trapezoid(w["x_le_root_in"] * IN, w["root_chord_in"] * IN, x_le_tip * IN, c_t * IN, w["semi_span_in"] * IN)
    htail = Trapezoid(h["x_le_in"] * IN, h["chord_in"] * IN, h["x_le_in"] * IN, h["chord_in"] * IN,
                      h["semi_span_in"] * IN, z=h["z_above_wing_in"] * IN)
    fin = Trapezoid(f["x_le_in"] * IN, f["root_chord_in"] * IN, (f["x_le_in"] + f["root_chord_in"] - f["tip_chord_in"]) * IN,
                    f["tip_chord_in"] * IN, f["height_in"] * IN)
    l_t = htail.x_frac_mac(0.25) - wing.x_frac_mac(0.25)
    return UAV("classic", 2 * w["semi_span_in"] * IN, d["length_in"] * IN, d["fuselage_width_in"] * IN, wing, htail,
               fin, {"l_t": l_t})


def physics_check(d: dict, avl_bin: str | None = None) -> dict:
    u = uav_from_report(d)
    mac, xle = u.wing.mac() / IN, u.wing.x_le_mac() / IN
    x_cg = d["reported"]["x_cg_m2_in"]
    out = {"name": d["name"], "source": d["source"], "mac_in": mac, "x_le_mac_in": xle,
           "tail_arm_in": u.params["l_t"] / IN, "reported": d["reported"], "ours": {}}
    solvers = [("VLM (AeroSandbox)", neutral_point)]
    if avl_bin:
        from aero.avl import neutral_point as avl_np
        solvers.append(("AVL 3.52", lambda uav: avl_np(uav, avl_bin=avl_bin)))
    for name, f in solvers:
        x = f(u) / IN
        out["ours"][name] = {"x_np_in": x, "np_pct_mac": 100 * (x - xle) / mac,
                             "static_margin_pct_at_reported_cg": 100 * (x - x_cg) / mac}
    return out


# Mission-2 parts list from Table 5-4 (lb -> g, in -> cm, rounded as a team would write it)
VIPER_TEXT_M2 = ("Wingspan 183 cm. Structure: wing 1869 g, horizontal tail 136 g, fin 163 g, fuselage 1052 g. "
                 "Equipment: motor 871 g at 5 cm from the nose; flight controller and receiver 844 g at 18 cm from the "
                 "nose; battery 708 g at 33 cm from the nose; main landing gear 254 g at 67 cm from the nose; nose "
                 "landing gear 64 g at 13 cm from the nose; tail boom 200 g at 118 cm from the nose; internal fuel tank "
                 "6804 g at 60 cm from the nose; external fuel tanks 4536 g at 68 cm from the nose; X-1 vehicle 73 g "
                 "at 67 cm from the nose.")

# Three-view on PDF page 165 rendered at 200 dpi: crop of the top view, then white rectangles over the dimension
# lines (coordinates in an 800-px-wide preview of the crop). Text labels are removed by keeping the largest
# connected drawing component. This is our hand-made "OCR control": the numbers on the drawing are not used.
VIPER_PAGE, VIPER_DPI, VIPER_CROP_110DPI = 165, 200, (95, 125, 965, 795)
VIPER_MASKS_800 = [(0, 0, 190, 616), (0, 0, 380, 150), (380, 138, 466, 149), (760, 0, 800, 616), (0, 575, 430, 590)]


def prepare_viper_top_view(pdf: Path, out_png: Path) -> Path:
    import subprocess
    import tempfile

    import numpy as np
    from PIL import Image
    from scipy import ndimage
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["pdftoppm", "-f", str(VIPER_PAGE), "-l", str(VIPER_PAGE), "-r", str(VIPER_DPI), "-png",
                        str(pdf), f"{td}/p"], check=True)
        page = Image.open(next(Path(td).glob("p*.png"))).convert("L")
    k0 = VIPER_DPI / 110
    top = page.crop(tuple(int(v * k0) for v in VIPER_CROP_110DPI))
    a = np.asarray(top) < 128
    lab, n = ndimage.label(a, structure=np.ones((3, 3)))
    largest = int(np.argmax(ndimage.sum(a, lab, range(1, n + 1)))) + 1
    img = np.where(lab == largest, 0, 255).astype(np.uint8)
    k = img.shape[1] / 800.0
    for x0, y0, x1, y1 in VIPER_MASKS_800:
        img[int(y0 * k):int(y1 * k), int(x0 * k):int(x1 * k)] = 255
    up = Image.fromarray(img).rotate(180)                                   # nose up, as in our drawings
    ys, xs = np.nonzero(np.asarray(up) < 128)
    up = up.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    side = int(max(up.size) * 1.08)
    canvas = Image.new("L", (side, side), 255)
    canvas.paste(up, ((side - up.size[0]) // 2, (side - up.size[1]) // 2))
    canvas.resize((256, 256), Image.LANCZOS).convert("RGB").save(out_png)
    return out_png


def assistant_on_viper(image: Path, unet_path: Path | None) -> dict:
    from iha.assistant import assess
    unet = None
    if unet_path is not None:
        from iha.segment import load_unet
        unet = load_unet(unet_path)
    out = {"text": VIPER_TEXT_M2, "reported": VIPER["reported"], "runs": {}}
    for perc, u in (("unet", unet), ("classical", None)):
        if perc == "unet" and u is None:
            continue
        for solver in ("vlm", "analytic"):
            r = assess(image, VIPER_TEXT_M2, u, solver)
            out["runs"][f"{perc}/{solver}"] = r if not r["ok"] else {
                "static_margin_pct": 100 * r["static_margin"], "x_np_in": r["x_np_m"] / IN, "x_cg_in": r["x_cg_m"] / IN,
                "mac_in": r["mac_m"] / IN, "fuselage_length_in": r["fuselage_length_m"] / IN, "message": r["message"]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real_v1")
    ap.add_argument("--pdf", default=None)
    ap.add_argument("--unet", default=None)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r = physics_check(VIPER, os.environ.get("AVL_BIN"))
    (out / "viper_physics_check.json").write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(r, indent=2))
    if a.pdf:
        import hashlib
        img = prepare_viper_top_view(Path(a.pdf), out / "viper_top_256.png")
        res = assistant_on_viper(img, Path(a.unet) if a.unet else None)
        res["image_sha256"] = hashlib.sha256(img.read_bytes()).hexdigest()
        img.unlink()          # derived from the report's drawing: kept out of the repository
        (out / "viper_assistant.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v.get("static_margin_pct", v) if isinstance(v, dict) else v for k, v in res["runs"].items()}, indent=2))


if __name__ == "__main__":
    main()
