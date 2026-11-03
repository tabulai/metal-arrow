#!/bin/bash
set -euxo pipefail
stage=/tmp/metal-arrow-s0.V5idzo
source "$stage/env.sh"
mkdir -p "$stage/validation" bench/results/m1-ultra
run_stage() {
  name="$1"
  shift
  date -u '+%Y-%m-%dT%H:%M:%SZ' > "$stage/validation/$name.started"
  "$@" 2>&1 | tee "$stage/validation/$name.log"
  date -u '+%Y-%m-%dT%H:%M:%SZ' > "$stage/validation/$name.completed"
}
/usr/bin/uname -a > "$stage/validation/uname.txt"
/usr/bin/sw_vers > "$stage/validation/sw-vers.txt"
/usr/sbin/sysctl hw.memsize hw.model machdep.cpu.brand_string > "$stage/validation/hardware.txt"
run_stage native-configure cmake -S . -B .build/s0 -DMA_S0_METAL_PROBE=ON -DPython_EXECUTABLE="$stage/venv/bin/python" -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0
run_stage native-build cmake --build .build/s0 --parallel 4
run_stage native-tests ctest --test-dir .build/s0 --output-on-failure
run_stage graph-proof python -c 'from pathlib import Path; from bench.s0.build_graph import verify_evidence; e=verify_evidence(Path(".build/s0-graph/provenance.json"),Path("../metal-graph")); print("verified",e["extension_sha256"])'
run_stage unittest python -B -m unittest discover -s tests/s0 -v
run_stage smoke python -B -m bench.s0.run --suite all --size smoke --repeat 3 --output bench/results/m1-ultra/s0-closure-m1-smoke.json
run_stage medium python -B -m bench.s0.run --suite all --size medium --repeat 20 --output bench/results/m1-ultra/s0-closure-m1-medium.json
run_stage large python -B -m bench.s0.run --suite all --size large --repeat 3 --output bench/results/m1-ultra/s0-closure-m1-large.json
run_stage profile-medium python -B -m bench.s0.profile --suite all --size medium --processes 3 --output bench/results/m1-ultra/s0-profile-m1-medium.json
run_stage profile-graph-cpu env MG_FORCE_CPU=1 python -B -m bench.s0.profile --suite graph --size medium --processes 3 --output bench/results/m1-ultra/s0-profile-m1-graph-cpu.json
printf 'requested final validation completed\n' > "$stage/validation/completed.txt"
