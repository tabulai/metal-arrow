#!/bin/bash
# Run from the benchmark checkout, after building both dylibs and the Polars oracles.
set -euo pipefail
root=$(pwd -P)
output="${RESULTS_DIR:-$root/bench/results/h2o-two-key-m1-ultra-2026-11-06}"
data="${H2O_DATA:-/private/tmp/metal-arrow-h2o-data}"
scratch="${H2O_CHECKS:-$root/.build/h2o-cf9a585-replay/checks}"
baseline="${BASELINE_LIBRARY:-$root/.build/h2o-cf9a585/libmetalarrow.dylib}"
candidate="${CANDIDATE_LIBRARY:-$root/.build/h2o-two-key/libmetalarrow.dylib}"
py="${BENCH_PYTHON:-$root/.build/h2o-venv/bin/python}"
bindings="$root/python"
if [[ -d "$root/.build/h2o-main/python" ]]; then bindings="$root/.build/h2o-main/python"; fi
export PYTHONPATH="${CANDIDATE_PYTHON:-$bindings}"
mode="${1:-all}"
case "$mode" in all|q2|controls|references) ;; *) echo "Expected all, q2, controls or references" >&2; exit 2 ;; esac
for tier in 10m 100m; do
  queries=(q3 q4 q5 q7 q8)
  if [[ "$tier" == 10m ]]; then
    scale=1e7; repeats=5; queries+=(q10); builds=(baseline candidate)
  else
    scale=1e8; repeats=3; builds=(candidate baseline)
  fi
  input="$data/G1_${scale}_1e2_0_0.feather"
  dest="$output/$tier"
  if [[ "$mode" == references ]]; then
    "$py" -B -m bench.h2o_run --input "$input" --scratch "$scratch" --engine polars --repeat 1 \
      --queries q1 q2 "${queries[@]}" --out "$dest/polars-reference.json"
    continue
  fi
  if [[ "$mode" != controls ]]; then
    "$py" -B -m bench.h2o_q2_paired --input "$input" --scratch "$scratch" --cycles 2 \
      --baseline-library "$baseline" --library "$candidate" --out "$dest/q2-resident.json"
    "$py" -B -m bench.h2o_q2_pandas --input "$input" --scratch "$scratch" --cycles 2 \
      --library "$candidate" --out "$dest/q2-pandas.json"
  fi
  if [[ "$mode" != q2 ]]; then
    for build in "${builds[@]}"; do
      if [[ "$build" == baseline ]]; then lib="$baseline"; else lib="$candidate"; fi
      "$py" -B -m bench.h2o_group_sum_replay --input "$input" --scratch "$scratch" --repeat "$repeats" \
        --execution gpu --queries q1 --library "$lib" --out "$dest/$build-q1.json"
      MA_S1_LIBRARY="$lib" "$py" -B -m bench.h2o_run --input "$input" --scratch "$scratch" --repeat "$repeats" \
        --engine metal --queries "${queries[@]}" --out "$dest/$build-controls.json"
    done
    "$py" -B -m bench.h2o_run --input "$input" --scratch "$scratch" --repeat "$repeats" \
      --engine pyarrow --queries q1 q2 "${queries[@]}" --out "$dest/pyarrow-suite.json"
  fi
done
