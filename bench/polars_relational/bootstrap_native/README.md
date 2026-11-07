# Experimental context bootstrap

This helper is used only by the explicit relational benchmark experiment. It is
not linked into the native core, included in Python wheels, or enabled by normal
adapter imports. The main native library and pipeline archive remain unchanged.

The helper starts public Metal device enumeration and the same five optional
Foundation prerequisite reads as the core while Python loads the main library.
It preserves the initiating thread's requested QoS class and relative offset on
its owned driver thread. The five prerequisite pthreads use default attributes.
The selected device stays retained until the ordinary core probe completes.
Every started worker is joined; all helper load, start, wait, ordinary probe, and
release costs belong inside the Context measurement. Device selection, errors,
CPU fallback, and allocation accounting remain the ordinary core's responsibility.

Build from a checkout on Apple Silicon macOS with Xcode installed:

```sh
python3 bench/polars_relational/bootstrap_native/build.py \
  --output /absolute/path/to/helper-build --check
```

The output directory contains the library, exact build/source receipt, logs,
and a native lifecycle test executable. The test uses fake public device entry
points; it does not initialize a GPU. It checks partial thread-start failures,
exception cleanup, retained-device ownership, concurrent tokens, and fork guards.

For diagnostic native spans, build into a different directory:

```sh
python3 bench/polars_relational/bootstrap_native/build.py \
  --output /absolute/path/to/helper-trace-build --trace
```

Diagnostic `PI_TRACE` events use `mach_absolute_time`, converted with the system
timebase and a 128-bit intermediate, matching macOS Python's `perf_counter_ns`.
Spans include the complete driver worker, all prerequisites and their joins,
enumeration, begin, wait, and release. Do not use the diagnostic library for
reported performance timings. Overlapping spans must not be summed.

The versioned private ABI is declared in `bootstrap.h`. Begin publishes an
out-token before native return so Python can clean up after an interruption.
Each token has one serialized owner; keep the helper loaded through release.
Any nonzero startup/wait status invalidates this explicit experiment. In
particular, a helper inherited across fork rejects before touching inherited
synchronization or Metal objects, including when the main core has not yet loaded.

The five prerequisite task bodies intentionally duplicate the current core to
keep its comparison binary unchanged. If this approach ever becomes a production
feature, sharing that source and packaging a matching companion need separate
implementation and qualification; this experiment does neither.
