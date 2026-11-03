#!/bin/bash
set -euxo pipefail
source /tmp/metal-arrow-s0.V5idzo/env.sh
exec > >(tee -a /tmp/metal-arrow-s0.V5idzo/logs/native-target15.log) 2>&1
cmake -S . -B .build/s0 -DMA_S0_METAL_PROBE=ON -DPython_EXECUTABLE=/tmp/metal-arrow-s0.V5idzo/venv/bin/python -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0
cmake --build .build/s0 --parallel 4
ctest --test-dir .build/s0 --output-on-failure
