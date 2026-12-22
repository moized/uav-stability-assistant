"""The trained models' weights in the repository.

The assistant's model is the two-tower CLIP (iha.multimodal, decision 58; the final test's seed-0 model). Its file is
larger than GitHub's limit of 100 MB per file, so the repository stores it in four parts
(weights/multimodal_final_seed0.pt.part1 to .part4). The assistant and the demo join them on first use and check the
joined file's SHA-256 against the file the training run wrote. The earlier dense CLIP reader (iha.clip_dense), which
the assistant no longer uses, can be stored the same way.

Run: python -m iha.weights            (join the parts now; prints the file and its check)
     python -m iha.weights --split    (make the parts from the full file)
     python -m iha.weights --file dense [--split]     (the earlier dense CLIP reader)
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "weights" / "multimodal_final_seed0.pt"
MODEL_SHA256 = "5f3277f98198be095ff097e193a897db2729216f0b07478f5c89482918d23464"   # the training run's file (final test, seed 0)
DENSE = ROOT / "weights" / "clip_dense_blocks8_final_seed0.pt"
DENSE_SHA256 = "234c4d1661a6c120789745cb3db0370301042b80f9ed2ce923f337b73d3a5be2"   # the training run's file
FILES = {"multimodal": (MODEL, MODEL_SHA256), "dense": (DENSE, DENSE_SHA256)}
N_PARTS = 4


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def parts(path: Path = MODEL) -> list[Path]:
    """The stored parts of a weights file, in order (name.part1, name.part2, ...)."""
    found = [p for p in path.parent.glob(path.name + ".part*") if p.suffix[len(".part"):].isdigit()]
    return sorted(found, key=lambda p: int(p.suffix[len(".part"):]))


def split(path: Path = MODEL, n: int = N_PARTS) -> list[Path]:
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


def ensure(path: Path = MODEL, expected: str | None = None) -> bool:
    """True when the weights file is there, joining it from its parts first if needed; False without file or parts.
    The joined file must have the expected SHA-256, else nothing is written and a RuntimeError says so."""
    path = Path(path)
    if path.is_file():
        return True
    expected = expected or {f.resolve(): h for f, h in FILES.values()}[path.resolve()]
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
    ap.add_argument("--file", choices=sorted(FILES), default="multimodal", help="which model's weights")
    ap.add_argument("--split", action="store_true", help="make the parts from the full file")
    a = ap.parse_args()
    path, want = FILES[a.file]
    if a.split:
        if sha256(path) != want:
            raise SystemExit(f"{path} is not the trained file (SHA-256 differs)")
        for p in split(path):
            print(p.relative_to(ROOT), p.stat().st_size)
        return
    if not ensure(path, want):
        raise SystemExit(f"neither {path.relative_to(ROOT)} nor its parts are here (README: 'The model's weights')")
    got = sha256(path)
    if got != want:                             # a file already there is checked too, not only a fresh join
        raise SystemExit(f"{path.relative_to(ROOT)}: SHA-256 {got} is not the trained file's ({want}); "
                         "delete it and run this again to join the parts")
    print(f"{path.relative_to(ROOT)}: SHA-256 {got}, the same as the trained file")


if __name__ == "__main__":
    main()
