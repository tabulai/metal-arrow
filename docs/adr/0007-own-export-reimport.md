# ADR 0007: re-import own Arrow exports without copying

Status: accepted for the pandas accelerator increment, 2026-11-04. Amends the
copy policy of [ADR 0002](0002-arrow-snapshot-ownership.md).

## Context

ADR 0002 snapshots every imported array. Owned snapshots keep capacity accounting
honest and keep foreign mutability out of native storage. The pandas accelerator
routes take/filter/sort on `ArrowExtensionArray` through the core and hands the
results back to pandas as PyArrow arrays. Those arrays already share native
storage, since an export copies nothing. The next pandas operation passes them
back in, and a snapshot there copies the whole column on every step of a chain.

Recognizing an export by its root ArrowArray (`release == the core's export
release`) does not work for this round trip. PyArrow's import keeps our struct
inside its own `ArrayData`. When the array is passed back, PyArrow builds a fresh
ArrowArray with its own `release` and private data. Only the buffer pointers
survive unchanged, plus the offset and length of whatever PyArrow slice was taken.

## Decision

Recognize own exports by buffer identity.

- Each export owner registers every non-empty native payload buffer it exposes:
  first byte mapped to a `weak_ptr` of the `ma_buffer`. It unregisters when it is
  released. The registry is process-wide and mutex-guarded. A forked child gets a
  fresh one, because the parent's may be locked by a thread that does not exist
  in the child.
- Import validates the whole array as before: layout, offsets, UTF-8,
  dictionary indices and null counts. Then, buffer by buffer, if the normalized
  bytes the snapshot would produce are exactly a registered buffer, the column
  retains that buffer. Exact means same start and logical length, still alive,
  readable in the importing context and in this process. Offsets must already
  start at zero, and bitmaps must start on a byte with zero tail bits beyond the
  length. Every other buffer is copied as before.
- Retained buffers are already charged to the context, so they are left out of
  the import reservation. `copied_bytes` counts only copied bytes.
  `owned_capacity_bytes` covers the whole tree.
- Policies: AUTO retains matches. ALWAYS snapshots all. NEVER, previously always
  `MA_ENOTSUP`, now succeeds exactly when nothing would be copied, and otherwise
  returns `MA_ENOTSUP` without consuming roots. Streams apply this chunk by
  chunk, so a NEVER stream fails at its first chunk that would copy.
- Root consumption is unchanged: on success both roots are marked released and
  their producer resources are released.

## Consequences

`native -> PyArrow -> native` costs no payload copy for unmodified arrays, also
for moved roots, nested children, dictionaries and record-batch streams.
Validation still reads the data once (UTF-8 and dictionary-index checks are
O(n)). It is not skipped, because the struct around a recognized buffer is
foreign and may combine buffers differently.

Partially matching inputs are mixed. A PyArrow slice of an export copies the
buffers it moves (values, rebased offsets, a realigned bitmap) and retains those
it does not, such as an unsliced dictionary. Fixed-width slices are not retained
as sub-buffer views. Doing so would break the invariant that buffers start at
element zero and that tail padding is zero, so slices snapshot.

A different context never shares, even for an export it can read. Its budget
and storage kind are separate, so cross-context use stays an explicit copy.
Foreign producers are still never borrowed.

Sharing adds no new mutability hazard. A consumer that writes into an exported
buffer was already corrupting the original column, and the core treats exported
storage as immutable. The registry costs one map insert per exported buffer and
one lookup per imported buffer.
