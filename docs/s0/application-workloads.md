# Frozen real application fixtures for S0

The `aviation-v1` fixture connects the three incumbent workloads with published
airport records, historical route relationships and country geometries.
It is actual source data, selected and projected without random generation,
record replication or coordinate perturbation. The existing synthetic P1/G1/GEO1
fixtures remain unchanged and provide larger stress cases.

The sibling repositories had generated benchmark results but no raw real
application dataset. The selected sources are:

| Source | Pin | Raw bytes | Terms |
| --- | --- | ---: | --- |
| [OpenFlights airports and routes](https://openflights.org/data.php) | Git commit `3131ee237710ef4a5cfb7e37635aced213e0cfe1` | 1,127,225 + 2,377,148 | ODbL 1.0 / DbCL 1.0 |
| [Natural Earth Admin 0 Countries, 1:50m](https://www.naturalearthdata.com/downloads/50m-cultural-vectors/50m-admin-0-countries-2/) | Version 5.1.1; raw archive SHA256 | 799,734 | Public domain |

Source URLs, raw SHA256 values, subset SHA256 values, schemas, deterministic
selection rules, frozen output hashes and memory budgets are in the
[manifest](../../bench/data/aviation/manifest.json).
Dataset attribution and licensing are retained in
[LICENSE.md](../../bench/data/aviation/LICENSE.md); the complete ODbL text is
included. The data licenses are independent of the software license.

The checked-in dataset comprises 871 airports, 6,554 routes and nine countries:
Austria, Belgium, France, Germany, Italy, Netherlands, Spain, Switzerland and
United Kingdom. The inclusive selection rectangle is longitude −11 to 20 and
latitude 34 to 60. Airport/source-route row identifiers and source order survive
selection. Parallel routes on different carriers remain distinct edges.
Country polygon components are selected by their representative point, with
all 4,000 retained coordinate pairs unchanged; no clipping or simplification
is performed. The three data files total 403,780 bytes.

## Workloads and independent outputs

| ID | Incumbent path | Frozen result |
| --- | --- | --- |
| `P1_REAL` | Arrow → pandas; literal name filter plus nonnegative altitude; country factorization/count; stable country sort | 633 complete records, original row index, dictionary/counts; default, explicit ArrowDtype and mixed variants |
| `G1_REAL` | Arrow → NumPy → public `Graph.from_edges`; two incoming hops from Heathrow (507) and Charles de Gaulle (1382); Arrow results | 207 reached airport IDs; original route row IDs for induced edges |
| `GEO1_REAL` | Native GeoArrow → GeoPandas → existing PolygonSet/GridIndex; GPU planar intersects with exact-boundary refinement; MLX features; host outputs | 463 IATA-coded airports, including 33 unmatched points; labels and float32 `[altitude_ft, country_airport_count, product]` |

The pandas oracle uses independent Python selection, first-occurrence dictionary
construction and stable sorting. Each dtype variant must preserve its source
dtypes and index. The graph oracle uses Python set reachability over the published
route records and checks original edge identity. The geometry oracle uses
Shapely/GEOS with the original float64 coordinates; overlapping matches fail the
fixture contract. NumPy independently constructs the float32 features.

All outputs must match both the independently recomputed oracle and the frozen
logical JSON SHA256. Source decoding, producer-table preparation, oracle
construction and verification are excluded from pipeline timing. Verification
is reported separately. Timers include result materialization and all incumbent
conversion/MLX evaluation needed to return the specified result. Repetitions
construct fresh objects but do not reset process, library or JIT caches.

This is a historical application workload, not current flight availability or
passenger traffic. OpenFlights notes that route updates stopped in June 2014.
Airport and country snapshots are not temporally aligned. Natural Earth's
generalized coastline can leave airports outside the polygons; all 33 unmatched
results are preserved. The planar longitude/latitude predicate is a software
contract, not an authoritative border or navigation claim.

## Memory and interop boundaries

Before domain object construction, the probe checks every fixture's hash and
byte count, a 256 KiB per-file ceiling, a 512 KiB total ceiling, and decoded
ceilings of 1,024 airports, 8,192 routes, 16 zones and 8,192 coordinate pairs.
A conservative 256 MiB per-workload reservation covers decoded inputs, outputs,
intermediates and verification. The orchestrator must budget runtime/library/JIT
baseline and caches separately. This reservation is not a measured peak or a
hard allocator limit in the existing downstream libraries. No data scaling is
supported by this probe.

An S0 check on Apple M4 Max with MLX 0.32.2 and PyArrow 20.0.0 exposed an ownership
hazard: given `labels = arrow_array.to_numpy(zero_copy_only=True)`, the NumPy view
reported `writeable=False`, yet `mx.eval(mx.maximum(labels, 0))` changed both the
view and its Arrow producer's `[-1, 1, -1]` values to `[0, 1, 0]`. The equivalent
NumPy export of an MLX producer also changed. This is a recorded observation for
those versions; read-only flags cannot serve as an enforced immutability boundary.

Keeping an explicit `mx.array(labels)` alive avoided that mutation in the small
check. The real geometry workload uses the stronger boundary of an owned NumPy
snapshot plus a retained MLX array before feature computation. The timer includes
this ingress; `known_label_snapshot_copied_bytes` reports 1,852 bytes per
iteration. This is a known copy, not a claim to account for every internal copy.
Tests verify that the snapshot path preserves both Arrow and MLX producer values.
No general immutability or zero-copy guarantee is claimed for foreign buffers.

## Reproduction

Run from the repository root:

```sh
python3 -m unittest discover -s tests/s0 -p test_application_probe.py -v
python3 -m bench.s0.application_probe --repeat 1
```

`contracts()` returns fixture-integrity and independent-oracle records.
`run(repeat=3)` returns three workload dictionaries with IDs `P1_REAL`,
`G1_REAL` and `GEO1_REAL`. Dependencies and sibling source overrides follow the
existing graph/geospatial probes. Missing dependencies are `unavailable`;
incorrect outputs, corrupt fixtures and runtime failures are `fail`.
Imports do not initialize Metal or activate hooks. Runs use only checked-in
data and require no network.

For upstream reconstruction, download the three exact `sources[].url` files to
a directory using their `sources[].name` filenames. Each download is below
3 MiB; their combined data size is 4,304,107 bytes. Then run:

```sh
python3 bench/data/aviation/rebuild.py RAW_DIRECTORY NEW_OUTPUT_DIRECTORY
```

The rebuilding program performs no downloads, checks every raw size/hash and
refuses an existing output directory. It publishes the selected files only
after they match the frozen subset hashes. The checked-in fixture is the
offline fallback if an upstream URL becomes unavailable.

These fixtures close real-data selection and provide reproducible incumbent
correctness baselines. Their small size cannot establish large-scale speedup
or device-memory admission. Canonical orchestrated results, additional device
evidence and the remaining S0 decisions are tracked separately.
