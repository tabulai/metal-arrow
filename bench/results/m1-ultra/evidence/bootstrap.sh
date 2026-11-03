#!/bin/bash
set -euxo pipefail
stage=/tmp/metal-arrow-s0.V5idzo
export PATH=/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_CACHE_DIR="$stage/cache/pip"
exec > >(tee -a "$stage/logs/bootstrap.log") 2>&1
cd "$stage/metal-arrow"
/usr/bin/sw_vers > "$stage/logs/os-version.txt"
/usr/bin/xcodebuild -version > "$stage/logs/xcode-version.txt"
/usr/sbin/sysctl hw.memsize hw.model machdep.cpu.brand_string > "$stage/logs/hardware.txt"
/opt/homebrew/bin/cmake --version > "$stage/logs/cmake-version.txt"
/opt/homebrew/opt/python@3.13/bin/python3.13 --version > "$stage/logs/python-version.txt"
/opt/homebrew/opt/python@3.13/bin/python3.13 -m venv "$stage/venv"
"$stage/venv/bin/python" -m pip install --only-binary=:all: -r requirements-s0.txt
"$stage/venv/bin/python" -m pip freeze > "$stage/logs/pip-freeze.txt"
"$stage/venv/bin/python" -m pip check > "$stage/logs/pip-check.txt"
cmake -S . -B .build/s0 -DMA_S0_METAL_PROBE=ON -DPython_EXECUTABLE="$stage/venv/bin/python" -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_OSX_ARCHITECTURES=arm64
cmake --build .build/s0 --parallel 4
ctest --test-dir .build/s0 --output-on-failure
"$stage/venv/bin/python" -m bench.s0.build_graph --source "$stage/metal-graph" --output .build/s0-graph --jobs 4
"$stage/venv/bin/python" -c 'import json; import mlx.core as mx; from bench.s0.mlx_probe import native; m=native(); print(json.dumps({"native_module":m.__file__,"BufferView":hasattr(m,"BufferView"),"counters":m.counters(),"metal_available":mx.metal.is_available()}))' > "$stage/logs/native-import-check.json"
printf 'bootstrap finished; final benchmark sync and authorization pending\n' > "$stage/logs/bootstrap-complete.txt"
