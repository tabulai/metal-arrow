# Profiling first use of an immutable Polars IPC key

On the 128 GB M4 Max, the shorter VM query and revised bitmap scan reduced median preparation of a newly allocated 16M-row key from 0.988 to 0.231 ms. The first command still had to make the pages available to the GPU. In the run with distinct, simultaneously live allocations, its median commit-to-GPU-start interval rose from 1.439 to 2.517 ms.

Each measurement prepares a nullable Int64 key, performs eight fused predicate counts in one GPU command, reads the result and releases the key. Each of the two builds ran three warm-ups and 25 measured iterations per size. Fresh and stable inputs were interleaved in randomized order within each iteration. The fresh transaction used previously unseen key ranges, with all its IPC owners kept alive until the size finished. The stable transaction created a new prepared key over the same immutable IPC bytes each time. The snapshot route, strict zero-copy route and one Polars query shared the transaction's frame in recorded random order. The probes check counts against PyArrow, exact imported/copied byte counts, and dispatch and command buffer counts. Opening or constructing an input frame was outside the timer. Polars correctness was checked here. Use the separate end-to-end matrix for timing comparisons with Polars.

## Import and first count

All figures are median milliseconds. The 16M fixtures contained four 4M-row IPC chunks. The 112 fresh owner ranges across warm-ups and measurements were all distinct. Each column is summarized independently. Driver scheduling is inside the commit-to-GPU interval for these measurements. Worker sums combine elapsed time on four overlapping workers and cannot be added to wall time.

| 16M rows, 8 predicates | Distinct before | Distinct after | Stable before | Stable after |
|---|---:|---:|---:|---:|
| Python preparation, including native import | 0.988 | 0.231 | 1.038 | 0.229 |
| Native import | 0.874 | 0.129 | 0.944 | 0.121 |
| VM-region checks and autorelease pool | 0.727 | 0.018 | 0.789 | 0.017 |
| Planner including null validation | 0.057 | 0.032 | 0.060 | 0.032 |
| Metal newBuffer(bytesNoCopy:) | 0.039 | 0.038 | 0.037 | 0.037 |
| Residency request worker sum | 5.027 | 8.886 | 1.957 | 3.253 |
| Driver scheduling | 1.283 | 2.279 | 0.486 | 0.879 |
| Commit to GPU start | 1.439 | 2.517 | 0.603 | 0.969 |
| GPU execution | 0.695 | 0.738 | 0.714 | 0.712 |
| Prepare, first count and release | 3.269 | 3.641 | 2.601 | 2.029 |

At 4M rows the distinct-address total fell from 1.240 to 0.951 ms. At 1M it was 0.447 ms before and 0.451 ms after. Each size had 28 distinct single-chunk fresh inputs. The raw samples separate snapshot and strict no-copy. All zero-copy counters reported zero bytes copied. These are instrumented diagnostics with one run per build.

The separate first/second command timeline reads the same prepared key twice. The baseline run allocating fresh owners allowed the allocator to recycle virtual addresses. It visited four virtual ranges for 136 objects at 16M, versus 112 ranges for 112 objects in the retained control. Both reproduce creation of new Python and Metal owners. Only the retained control establishes previously unseen virtual addresses. Neither measures physical-page identity.

## Reproducing the import probe

The [baseline archive](m4-max-2026-11-06-fresh-read-import-profile.json.gz) and [optimized archive](m4-max-2026-11-06-fresh-read-import-profile-after.json.gz) contain per-iteration timings in nanoseconds, route order, exact timer boundaries, library and source hashes, and the complete diffs needed to rebuild the profiled sources at the recorded Git revision. Use an empty output folder and an isolated checkout for each archive. The following commands expect the archive path in `PROFILE` and a Python environment with the recorded dependencies. The recording host used an actual Apple GPU.

```sh
# From a separate clean checkout at provenance.git_head, extract the source patches and replay script.
python - "$PROFILE" <<'PY'
import gzip, json, sys
from pathlib import Path
d = json.load(gzip.open(sys.argv[1]))
Path("base.patch").write_text(d["git_head_to_uninstrumented_patch"])
Path("import-probe.patch").write_text(d["native_probe_patch"])
fixture = d["profile_script"].split("results=[run(", 1)[0]
Path("replay_import.py").write_text(fixture + "\nfor size in (1,4,16): run(size << 20)\n")
PY
git apply base.patch
git apply import-probe.patch
cmake -S . -B .build/import-profile -DMA_ENABLE_METAL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_FLAGS=-DMA_BENCH_COMMAND_TIMELINE
cmake --build .build/import-profile --target macore -j 6
MA_LIBRARY=.build/import-profile/libmetalarrow.dylib PYTHONPATH=.:python python replay_import.py
```
