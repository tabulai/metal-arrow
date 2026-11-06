# ADR 0008 — Freeze the pandas relational pilot

Accepted November 6, 2026, before implementing the relational operations.
This decision amends the pandas scope and acceptance criteria in
[the v0.1 implementation plan, §15](../implementation-plan-v0.1.md#15-benchmarks-and-release-gates).

## Workload and scope

P2 starts with two ordinary pandas frames. Select fact rows with `amount > 0`,
left-merge a dimension on `customer_id` with `sort=False`, then sum `amount`
by `region_id` in first-observed order, dropping missing groups. End the timer
when the named pandas Series and its index are fully materialized. Count input
conversion, adapter initialization on fresh runs, dimension-key verification,
index handling and result assembly. The measured code appears in
[`run_pipeline`](../../bench/pandas_dropin/p2_fixture.py).

The binding Arrow case has 16,777,216 fact rows and 2,097,152 shuffled, unique
integer dimension keys. Arrow values reference ordinary writable NumPy
allocations. Run a default-dtype control with the same logical data. The fixture
checks the buffers supplied to pandas, both intermediate frames, the exact
group sums, their order and result types. Frame preparation and oracle checks
are outside the timer. The [revision 1 manifest](../../bench/workloads/pandas-p2.json)
pins the producer, hashes, nulls, chunking, reference versions, budgets and
statistical procedure. A change to the frozen workload requires a new revision,
a rationale and fresh records.

The pilot authorizes a single integer predicate, a verified unique integer
dimension and a single integer grouped sum. Repeated dimension keys, including
repeated nulls, delegate to pandas. Uniqueness generally requires examining
the current dimension. A reusable proof needs verified immutable ownership
of every contributing buffer. The first-position/count representation loses
the right row positions for scattered duplicates such as `[7, 9, 7]`.

## Acceptance

P1 and P1_REAL keep their frozen data and oracles and now guard pandas
correctness and small-input latency. The 16M Arrow P2 pipeline determines
the pilot's performance decision. Its default-dtype counterpart and smaller
cases guard against regression. The 64M case measures scaling. Graph and
geospatial workloads retain their own release criteria.

Run stock pandas, the shipped adapter at `3eb13c4`, and the candidate with
ordinary routing on identical inputs. Retain a separate R1-only record. A
shipped version constraint makes an arm unavailable on that version. Record
the reason and use stock as its incumbent. Compare within each host and
dependency version. The targets are M4 Max and M1 Ultra, pandas 3.0.5 and 3.1.1.

For release, each fresh and resident 16M Arrow case must reach 1.25× median
speedup over stock. Its simultaneous confidence interval must exclude parity.
Require an incremental gain over the existing adapter where that arm runs
correctly. Freeze and apply the manifest's paired trials, confidence bounds,
memory ceilings and 10% regression limits. Prove that all three operations
dispatch GPU work and rerun with each new route disabled in turn. R0 and R1
measurements establish the starting costs. R2–R4 supply the operators, the
unchanged pandas path and release qualification.

## Cache ownership

At the pinned baseline a repeated native take can read an old snapshot after
the caller writes through a NumPy view of an Arrow column. A PyArrow memory
pool can expose the same writable alias. A live object or matching addresses
prove lifetime but do not prove that its contents are stable.

A transparent call validates and imports any unregistered input again. A
complete, immutable native result can retain its handle while the exact
exported Arrow object is alive in the same process and context. Slices and
rewrapped columns go through validation. The native importer may then reuse
individual recognized buffers under [ADR 0007](0007-own-export-reimport.md).
This keeps eligibility tied to all buffers and metadata of the actual input.
