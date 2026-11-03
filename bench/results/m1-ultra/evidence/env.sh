# S0 isolated staging only; source this before invoking benchmark commands.
export PATH=/tmp/metal-arrow-s0.V5idzo/venv/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PIP_CACHE_DIR=/tmp/metal-arrow-s0.V5idzo/cache/pip
export MA_S0_NATIVE_DIR=/tmp/metal-arrow-s0.V5idzo/metal-arrow/.build/s0/python
export MA_S0_GRAPH_SOURCE=/tmp/metal-arrow-s0.V5idzo/metal-graph
export MA_S0_GRAPH_PROVENANCE=/tmp/metal-arrow-s0.V5idzo/metal-arrow/.build/s0-graph/provenance.json
export MA_S0_GEOSPATIAL_SOURCE=/tmp/metal-arrow-s0.V5idzo/mlx-spatial
export MA_METAL_CPP_DIR=/tmp/metal-arrow-s0.V5idzo/metal-graph/third_party/metal-cpp
cd /tmp/metal-arrow-s0.V5idzo/metal-arrow
