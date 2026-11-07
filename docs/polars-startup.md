# Explicit Polars startup

`prepare_polars()` prepares the Polars adapter and the process-wide native
context before the first query. It is an opt-in way to overlap Python imports
with Metal device initialization:

```python
from metal_arrow import prepare_polars

mp, context = prepare_polars()

with mp.prepare_dimension(dim) as prepared:
    result = prepared.fused_star_agg(fact)
```

Install the optional Polars dependency with `pip install 'metal-arrow[polars]'`.
Call the API before importing `metal_arrow.polars` for the greatest opportunity
to overlap imports. Already imported adapters and existing shared contexts are
supported. The returned context is shared with ordinary metal-arrow operations;
the caller does not own it and should not close it after each query.

Importing `metal_arrow` alone does not start a worker or load the native library.
Ordinary imports and operations remain supported without calling this API. This
API does not patch Polars or change query semantics, data ownership, or routing.
It does not prepare a dimension, upload facts, or execute a query. Those costs,
including pipeline initialization on the first query, remain the caller's work.

The native library is selected using the same rules as ordinary operations:
`MA_LIBRARY`, then the older `MA_S1_LIBRARY`, then the installed library or
checkout build. `MA_MEMORY_LIMIT` applies to the normal context and temporary
startup probe and must be an integer from 1 through `2**64 - 1` bytes. The
optional probe does not consume the shared context's memory
budget or change its execution counters.
Preparation retains the selected library through adapter import and context
creation, so a working-directory or environment change during import cannot
switch native libraries midway through startup.

## Completion and interruption

The call is synchronous from the application's perspective. A native-owned
task performs a small temporary Metal allocation while the calling Python
thread imports the adapter, prepares typed native-call metadata, and resolves
the functions needed to construct the final context. Resolving these functions
does not create or publish a context. The task owns and releases its temporary
resources.
The call joins that task before returning or propagating an import error or
`KeyboardInterrupt`. It never abandons a Python import thread.

Cleanup can delay `KeyboardInterrupt` until an in-flight native operation
finishes. The API does not forcibly cancel a driver call, install a signal
handler, or change the application's signal mask. Repeated calls and concurrent
callers are supported; explicit preparation calls are serialized. An interrupted
attempt can be retried after its cleanup completes. As with ordinary Python
code, process termination and arbitrary asynchronous exception injection are
not recoverable cancellation mechanisms.

Calling `prepare_polars()` recursively from the same thread during startup
raises an error rather than waiting on itself.

An exceptional native join failure raises an error and retains ownership for
a subsequent cleanup attempt. It does not report successful preparation or
discard a still-owned task. No hard timeout is imposed on a driver operation.

Metal initialization is process-local. Do not reuse a prepared context or an
inherited in-flight startup task after `fork()`. Use a fresh process created
with `spawn` for GPU work. Fork guards reject inherited native startup state
before attempting to join a vanished thread.

## Compatibility

The overlap is optional. A CPU-only core, a core without the new startup
symbols, or an unavailable optional probe uses the ordinary synchronous context
selection path. CPU fallback remains available through that path. Library and
adapter import failures still raise their ordinary exceptions. The stronger
native ownership cleanup applies to the new core; older cores retain their
existing synchronous release behavior.

This API is a startup optimization, not a promise of a speedup for every query.
Measure complete startup, dimension preparation, fresh input imports, and result
materialization for your workload. The accompanying benchmark report compares
this API with the PR #23 prototype and stock Polars at both supported benchmark
versions.
