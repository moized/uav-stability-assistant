"""Second method for the neutral point: Mark Drela's AVL (vortex lattice), driven in batch mode.

AVL is built from source by aero/build_avl.sh; the binary path comes from the AVL_BIN environment variable.
Only the lifting surfaces (wing, horizontal tail) are modelled, as in our AeroSandbox VLM labels.
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
from pathlib import Path

from iha.geometry import UAV, Trapezoid


def _surface(name: str, t: Trapezoid, naca: str, nchord: int, nspan: int) -> str:
    return (f"SURFACE\n{name}\n{nchord} 1.0 {nspan} 1.0\nYDUPLICATE\n0.0\n"
            f"SECTION\n{t.x_le_root:.6f} 0.0 {t.z:.6f} {t.chord_root:.6f} 0.0\nNACA\n{naca}\n"
            f"SECTION\n{t.x_le_tip:.6f} {t.semi_span:.6f} {t.z:.6f} {t.chord_tip:.6f} 0.0\nNACA\n{naca}\n")


def avl_geometry(uav: UAV) -> str:
    w = uav.wing
    return ("UAV\n0.0\n0 0 0.0\n"
            f"{w.area():.6f} {w.mac():.6f} {2 * w.semi_span:.6f}\n0.0 0.0 0.0\n0.0\n"
            + _surface("Wing", w, "2412", 8, 16) + _surface("Htail", uav.htail, "0010", 6, 10))


def neutral_point(uav: UAV, alpha_deg: float = 2.0, avl_bin: str | None = None) -> float:
    avl_bin = avl_bin or os.environ.get("AVL_BIN", "avl")
    with tempfile.TemporaryDirectory() as d:
        geo, st = Path(d) / "uav.avl", Path(d) / "uav.st"
        geo.write_text(avl_geometry(uav))
        cmds = f"LOAD {geo}\nOPER\nA A {alpha_deg}\nX\nST {st}\n\nQUIT\n"
        subprocess.run([avl_bin], input=cmds, text=True, capture_output=True, timeout=60, cwd=d, check=False)
        txt = st.read_text()
    m = re.search(r"Neutral point\s+Xnp\s*=\s*([-0-9.Ee+]+)", txt)
    if not m:
        raise RuntimeError("AVL output has no neutral point")
    return float(m.group(1))
