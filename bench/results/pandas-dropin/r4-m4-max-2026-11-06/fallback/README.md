# Ordinary enablement after a failed control

These repeats exercise the default policy for each M4 Max version. They use
the measured Python and native binaries, call `metal_arrow.pandas.enable()`,
and leave the R4 pilot switch unset. All three relational routes must stay
off. pandas 3.0.x can still use its previously shipped selection and sorting
hooks. The 3.1.1 candidate retains stock pandas methods.

For a failed P1 or boundary case, the repeat includes every dtype of that
case under the affected regime. For P2, it includes each affected size,
variant and regime. The repeats check the same output oracles, stock layouts,
warnings and memory budgets. These are separate recovery records. Only
the staged candidate's original 20-pair results enter the release decision.

| pandas | Failed staged comparisons repeated | Timed stock and candidate calls | New routes dispatched | 20-pair repeats within the 1.10 limit |
|---|---:|---:|---:|---:|
| 3.0.5 | 42/42 | 1,008 | 0 | 12/21 |
| 3.1.1 | 41/41 | 920 | 0 | 12/19 |

Every repeated output matched stock and met its memory budgets. The default
policy kept the three relational hooks uninstalled in every candidate
worker. Nine 20-pair repeats on 3.0.5 and seven on 3.1.1 still exceeded a
latency bound with those hooks off. The remaining 21 and 22 comparisons,
respectively, used four pairs for diagnostic timing. Together these repeats
verify the fallback and show why a passing release decision needs a fresh
full run after any routing change.

| pandas | P1 and cutoff repeats | P2 smoke repeats | P2 1M repeats |
|---|---|---|---|
| 3.0.5 | [Miss](305-standalone-miss.json.gz) · [Resident](305-standalone-resident.json.gz) · [Idle](305-standalone-idle.json.gz) | [Miss](305-smoke-miss.json.gz) · [Resident](305-smoke-resident.json.gz) · [Idle](305-smoke-idle.json.gz) | [Idle](305-1M-idle.json.gz) |
| 3.1.1 | [Miss](311-standalone-miss.json.gz) · [Resident](311-standalone-resident.json.gz) · [Idle](311-standalone-idle.json.gz) | [Miss](311-smoke-miss.json.gz) · [Resident](311-smoke-resident.json.gz) · [Idle](311-smoke-idle.json.gz) | [Idle](311-1M-idle.json.gz) |

To reproduce a standalone fallback test, run `p4_controls` without
`--r4-pilot`. For example, for a grouped sum at the 262,144-row cutoff:

```sh
python3 -B -m bench.pandas_dropin.p4_controls --cases group_sum-at \
  --regimes resident --repeat 20 --candidate-library "$P4_CANDIDATE_LIB" \
  --out fallback-group-sum.json.gz
```

The P2 fallback uses `python3 -B -m bench.pandas_dropin.p2` with
`--arms stock,candidate`, no pilot switch and the appropriate size and variant.
