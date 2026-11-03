#!/bin/sh
# Builds tests/oracle/mg_build_oracle.cpp against metal-graph's static mgcore,
# for tests/s1/test_metal_graph_csr.py and bench/s1/csr_build.py.
#   tests/oracle/build_mg_oracle.sh [METAL_GRAPH_DIR] [OUTPUT_DIR]
# Defaults: ../metal-graph next to this repository, and .build/mg-oracle.
# OUTPUT_DIR/provenance.txt records the metal-graph commit, whether its
# construction sources differ from that commit, and their SHA-256.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
MG=$(cd "${1:-$ROOT/../metal-graph}" && pwd)
OUT=${2:-$ROOT/.build/mg-oracle}
mkdir -p "$OUT"
cmake -S "$MG" -B "$OUT/metal-graph" -DCMAKE_BUILD_TYPE=RelWithDebInfo -DMG_BUILD_PYTHON=OFF \
  -DMG_BUILD_TESTS=OFF > "$OUT/configure.log"
cmake --build "$OUT/metal-graph" --target mgcore > "$OUT/build.log"
xcrun clang++ -std=c++20 -O2 -I"$MG/src" -I"$MG/include" -I"$MG/third_party/metal-cpp" \
  -I"$OUT/metal-graph/generated/include" "$HERE/mg_build_oracle.cpp" "$OUT/metal-graph/libmgcore.a" \
  -framework Metal -framework Foundation -o "$OUT/mg_build_oracle"
SOURCES="src/graph/build.cpp src/graph/graph.hpp src/common/mg_common.hpp"
{
  echo "metal-graph $(git -C "$MG" rev-parse HEAD)"
  # Everything compiled into mgcore and the oracle, untracked files included.
  if [ -z "$(git -C "$MG" status --porcelain -- src include third_party CMakeLists.txt cmake)" ]
  then echo "linked sources: committed"
  else echo "linked sources: MODIFIED"; fi
  for source in $SOURCES; do shasum -a 256 "$MG/$source" | sed "s|$MG/||"; done
} > "$OUT/provenance.txt"
echo "$OUT/mg_build_oracle"
