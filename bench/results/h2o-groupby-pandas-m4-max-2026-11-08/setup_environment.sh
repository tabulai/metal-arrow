#!/bin/bash
set -euo pipefail
export PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
task_build=/Users/tunguz/Programming/metal-arrow/.build
bootstrap="$task_build/h2o-m4-bootstrap-2026-11-08"
venv="$task_build/h2o-m4-venv-2026-11-08"
/usr/local/bin/python3 -m venv "$bootstrap"
"$bootstrap/bin/python" -m pip install uv
"$bootstrap/bin/uv" python install 3.14.2
"$bootstrap/bin/uv" venv --python 3.14.2 --seed "$venv"
"$bootstrap/bin/uv" pip install --python "$venv/bin/python" numpy==2.3.5 pandas==3.0.5 pyarrow==23.0.0 duckdb==2.0.0 polars==1.40.0 pytest cmake==4.4.0
"$venv/bin/python" --version
"$venv/bin/python" -m pip freeze
