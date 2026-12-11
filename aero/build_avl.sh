#!/usr/bin/env bash
# Build Mark Drela's AVL 3.52 (GPL) from source on Linux with gfortran, double precision.
# Usage: bash aero/build_avl.sh <work_dir>    then: export AVL_BIN=<work_dir>/AVL3.52rel09032025/bin/avl
# Needs: gfortran, gcc, make, X11 headers (libx11-dev). Source: https://web.mit.edu/drela/Public/web/avl/
set -euo pipefail
WORK="${1:?work directory}"
mkdir -p "$WORK" && cd "$WORK"
curl -sS -o avl3.52.tgz https://web.mit.edu/drela/Public/web/avl/avl3.52.tgz
tar -xzf avl3.52.tgz 2>/dev/null
cd AVL3.52rel09032025
(cd plotlib && make -s gfortranDP)
(cd eispack && make -s -f Makefile.gfortran DP=-fdefault-real-8)
(cd bin && make -s -f Makefile.gfortranDP avl)
echo "AVL built: $(pwd)/bin/avl"
