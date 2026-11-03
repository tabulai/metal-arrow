#!/bin/bash
set -euxo pipefail
stage=/tmp/metal-arrow-s0.V5idzo
source "$stage/env.sh"
date -u '+%Y-%m-%dT%H:%M:%SZ' > "$stage/validation/profile-large.started"
python -B -m bench.s0.profile --suite all --size large --processes 1 --output bench/results/m1-ultra/s0-profile-m1-large.json 2>&1 | tee "$stage/validation/profile-large.log"
date -u '+%Y-%m-%dT%H:%M:%SZ' > "$stage/validation/profile-large.completed"
