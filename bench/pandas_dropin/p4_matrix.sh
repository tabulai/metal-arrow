#!/bin/bash
# Local M4 Max only. Keep other benchmarks off this machine during a run.
set -euo pipefail
usage() {
    cat <<'EOF'
Usage:
  p4_matrix.sh screen|qualify binding|controls|diagnostics|all NEW_DIRECTORY [both|3.0.5|3.1.1]
  p4_matrix.sh gate CANDIDATE_SOURCE_JSON NEW_GATE_JSON REPORT [REPORT ...]

screen uses 4 pairs; qualify uses 20. Diagnostics use 2 pairs in either mode.
Both pinned pandas environments run sequentially by default. Each timing
invocation creates a new directory. A failed run retains its raw partial report
and log. Use "gate" to combine disjoint completed stages from the same candidate.
Keep screens separate from final 20-pair measurements of the same cells.

Examples from the repository root:
  bench/pandas_dropin/p4_matrix.sh screen controls .build/p4-controls-screen
  bench/pandas_dropin/p4_matrix.sh qualify all .build/p4-local-qualification
  bench/pandas_dropin/p4_matrix.sh gate .build/p4-local-qualification/candidate-source.json \
    .build/p4-gate-replay.json .build/p4-local-qualification/*.json.gz

Use absolute paths when overriding P4_PY305, P4_PY311, P4_BASELINE_ROOT,
P4_BASELINE_LIB and P4_CANDIDATE_LIB. Gates check the recorded package, native
library, threshold, runner, workload and environment identities.
In a separate checkout, apply bench/pandas_dropin/r4-staging.patch before
reproducing the measured candidate. The release package retains its pandas bound.
EOF
}
fail() { printf '%s\n' "$*" >&2; exit 2; }
[[ $# -gt 0 ]] || { usage; exit 2; }
case "$1" in -h|--help|help) usage; exit 0;; esac
root=$(cd "$(dirname "$0")/../.." && pwd)
py305=${P4_PY305:-/Library/Frameworks/Python.framework/Versions/3.13/bin/python3}
py311=${P4_PY311:-"$root/.build/pandas-pilot-r0/stock31/bin/python"}
baseline=${P4_BASELINE_ROOT:-"$root/.build/pandas-pilot-r0/baseline"}
baseline_lib=${P4_BASELINE_LIB:-"$baseline/.build/s1/libmetalarrow.dylib"}
candidate_lib=${P4_CANDIDATE_LIB:-"$root/.build/pandas-r2-opt/libmetalarrow.dylib"}
[[ $(uname -s) == Darwin && $(sysctl -n machdep.cpu.brand_string) == 'Apple M4 Max' ]] || fail "Requires a local Apple M4 Max."

# The caller's paths are interpreted relative to their starting directory.
export PYTHONPATH="$root"
run_gate() {
    local source=$1 result=$2
    shift 2
    [[ ! -e "$result" && ! -L "$result" ]] || fail "Gate output already exists: $result"
    "$py305" -B -m bench.pandas_dropin.p4_gate --source "$source" --out "$result" "$@"
    "$py305" -B -c 'import json,sys; r=json.load(open(sys.argv[1])); print(*("{chip} / pandas {pandas}: {status}".format(**c) for c in r["cells"]), sep="\n")' "$result"
}

if [[ $1 == gate ]]; then
    [[ $# -ge 4 ]] || { usage; exit 2; }
    shift
    run_gate "$@"
    exit
fi
[[ $# -ge 3 && $# -le 4 ]] || { usage; exit 2; }
case $1 in screen) pairs=4;; qualify) pairs=20;; *) fail "Expected screen, qualify or gate.";; esac
stage=$2
case "$stage" in binding|controls|diagnostics|all) ;; *) fail "Unknown stage: $stage";; esac
out=$3
case "$out" in /*) ;; *) out="$PWD/$out";; esac
case "${4:-both}" in
    both) versions=(3.0.5 3.1.1);;
    3.0.5|3.1.1) versions=("$4");;
    *) fail "Expected both, 3.0.5 or 3.1.1.";;
esac

# Refuse to overwrite earlier evidence or start two matrix scripts concurrently.
mkdir -p "$root/.build" "$(dirname "$out")"
lock="$root/.build/p4-matrix-running"
mkdir "$lock" || fail "An R4 matrix has the local timing lane: $lock"
trap 'rmdir "$lock"' EXIT
mkdir "$out" || fail "Use a new output directory: $out"
cd "$root"

# Verify the measured candidate metadata before consuming the timing lane.
# Its dependency extension belongs only to the private qualification checkout.
"$py305" -B - <<'PY'
from pathlib import Path
from bench.pandas_dropin.p2 import digest
if digest(Path("pyproject.toml")) != "12c0b0d16e3d200615b33a3249b7a20807127fb23da63184b72ef4a1b6ec5ad6":
    raise SystemExit("In an isolated copy of this implementation, apply bench/pandas_dropin/r4-staging.patch first.")
PY

# Freeze the candidate source declaration before timing. The baseline must be
# the clean frozen Git checkout. The runner records its 3.1.1 package exclusion.
"$py305" -B - "$baseline" "$baseline_lib" "$candidate_lib" "$out/candidate-source.json" <<'PY'
import json, sys
from pathlib import Path
from bench.pandas_dropin.p2 import ROOT, source_info
baseline, baseline_lib, candidate_lib, declaration = map(Path, sys.argv[1:])
for root, library, arm in [(baseline, baseline_lib, "baseline"), (ROOT, candidate_lib, "candidate")]:
    identity = source_info(root.resolve(), library.resolve(strict=True), arm)
    if "unavailable" in identity:
        sys.exit(identity["unavailable"])
    if arm == "candidate":
        declaration.write_text(json.dumps(identity, indent=2) + "\n")
PY

reports=()
run_p2() {
    local tag=$1 sizes=$2 variants=$3 regimes=$4 arms=$5 repeat=$6
    local raw="$out/$version-$tag.json"
    echo "pandas $version: $tag ($repeat pairs)"
    "$py" -B -m bench.pandas_dropin.p2 --r4-pilot --sizes "$sizes" --variants "$variants" \
        --regimes "$regimes" --arms "$arms" --repeat "$repeat" --candidate-root "$root" \
        --candidate-library "$candidate_lib" --baseline-root "$baseline" --baseline-library "$baseline_lib" \
        --out "$raw" > "$out/$version-$tag.log" 2>&1
    gzip -n "$raw"
    reports+=("$raw.gz")
}
for version in "${versions[@]}"; do
    if [[ $version == 3.0.5 ]]; then py=$py305; else py=$py311; fi
    "$py" -B -c 'import platform,sys,pandas,pyarrow,numpy; got=(platform.python_version(),pandas.__version__,pyarrow.__version__,numpy.__version__); want=("3.13.3",sys.argv[1],"20.0.0","2.5.2"); sys.exit(0 if got==want else f"Expected {want}, found {got}")' "$version"
    if [[ $stage == binding || $stage == all ]]; then
        run_p2 binding 16M arrow fresh,resident stock,baseline,candidate,no-frame-filter,no-left-join,no-group-sum "$pairs"
    fi
    if [[ $stage == controls || $stage == all ]]; then
        run_p2 small smoke,1M arrow,default miss,resident,idle stock,candidate "$pairs"
        run_p2 default 16M default miss,resident,idle stock,candidate "$pairs"
        echo "pandas $version: P1, P1_REAL and routing boundaries ($pairs pairs)"
        raw="$out/$version-standalone.json.gz"
        "$py" -B -m bench.pandas_dropin.p4_controls --r4-pilot --regimes miss,resident,idle \
            --repeat "$pairs" --candidate-library "$candidate_lib" --out "$raw" > "$out/$version-standalone.log" 2>&1
        reports+=("$raw")
    fi
    if [[ $stage == diagnostics || $stage == all ]]; then
        run_p2 reuse 16M arrow miss,idle,retained stock,candidate 2
        run_p2 scale 64M arrow resident stock,candidate 2
    fi
done
run_gate "$out/candidate-source.json" "$out/gate.json" "${reports[@]}"
