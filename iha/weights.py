"""The dense CLIP reader's weights in the repository (decision 56).

The assistant reads drawings with the dense CLIP reader (iha.clip_dense.DenseReader, the final test's seed-0 model).
Its weights file has 353 MB and GitHub takes files of at most 100 MB, so the repository stores it in four parts
(weights/clip_dense_blocks8_final_seed0.pt.part1 to .part4). The assistant and the demo join them on first use into
weights/clip_dense_blocks8_final_seed0.pt and check the joined file's SHA-256 against the file the training run wrote.

Run: python -m iha.weights            (join the parts now; prints the file and its check)
     python -m iha.weights --split    (make the parts from the full file)
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DENSE = ROOT / "weights" / "clip_dense_blocks8_final_seed0.pt"
DENSE_SHA256 = "234c4d1661a6c120789745cb3db0370301042b80f9ed2ce923f337b73d3a5be2"   # the training run's file
N_PARTS = 4


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def parts(path: Path = DENSE) -> list[Path]:
    """The stored parts of a weights file, in order (name.part1, name.part2, ...)."""
    found = [p for p in path.parent.glob(path.name + ".part*") if p.suffix[len(".part"):].isdigit()]
    return sorted(found, key=lambda p: int(p.suffix[len(".part"):]))


def split(path: Path = DENSE, n: int = N_PARTS) -> list[Path]:
    """Cut the file into n parts of nearly equal size, each under GitHub's 100 MB limit."""
    data = path.read_bytes()
    step = -(-len(data) // n)
    out = []
    for i in range(n):
        p = path.parent / f"{path.name}.part{i + 1}"
        p.write_bytes(data[i * step:(i + 1) * step])
        out.append(p)
    assert max(p.stat().st_size for p in out) < 100 * 10**6, "a part is too large for GitHub"
    return out


def ensure(path: Path = DENSE, expected: str = DENSE_SHA256) -> bool:
    """True when the weights file is there, joining it from its parts first if needed; False without file or parts.
    The joined file must have the expected SHA-256, else nothing is written and a RuntimeError says so."""
    path = Path(path)
    if path.is_file():
        return True
    ps = parts(path)
    if not ps:
        return False
    tmp = path.parent / f"{path.name}.joining{os.getpid()}"   # per process: two first uses at once do not collide
    with open(tmp, "wb") as out:
        for p in ps:
            out.write(p.read_bytes())
    got = sha256(tmp)
    if got != expected:
        tmp.unlink()
        raise RuntimeError(f"the parts of {path.name} do not join into the trained file (SHA-256 {got[:12]}..., "
                           f"expected {expected[:12]}...); fetch the parts again")
    tmp.replace(path)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", action="store_true", help="make the parts from the full file")
    a = ap.parse_args()
    if a.split:
        if sha256(DENSE) != DENSE_SHA256:
            raise SystemExit(f"{DENSE} is not the trained file (SHA-256 differs)")
        for p in split(DENSE):
            print(p.relative_to(ROOT), p.stat().st_size)
        return
    if not ensure(DENSE):
        raise SystemExit(f"neither {DENSE.relative_to(ROOT)} nor its parts are here (README: 'The CLIP reader's "
                         "weights')")
    got = sha256(DENSE)
    if got != DENSE_SHA256:                     # a file already there is checked too, not only a fresh join
        raise SystemExit(f"{DENSE.relative_to(ROOT)}: SHA-256 {got} is not the trained file's ({DENSE_SHA256}); "
                         "delete it and run this again to join the parts")
    print(f"{DENSE.relative_to(ROOT)}: SHA-256 {got}, the same as the trained file")


if __name__ == "__main__":
    main()
