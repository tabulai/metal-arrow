# H2O join overhead diagnostic archive

This archive preserves five completed, instrumented experiments on the M1 Ultra, based on merged commit `c93d16a3fa183c3276f986707c9eb4062cc52a5a`. They contain **147 fully validated outputs: 66 copy/prefault + 27 unconditional-discard + 54 conditional-discard outputs**. Counts include each engine's retained warmup. The official paired baseline/candidate comparison and three-engine suite are documented in separate reports with their own results and validation counts. This archive contains diagnostic evidence only.

| Experiment family | Completed runs | Fully validated outputs | Report |
|---|---|---:|---|
| Copy lanes and output prefault | J4/100M and J5/100M, 33 outputs each | 66 | [Control report](copy-prefault/README.md) |
| Unconditional idle-cache discard | J5/100M | 27 | [Discard report](discard/README.md) |
| Conditional page-metadata discard | J4/100M and J5/100M, 27 outputs each | 54 | [Conditional report](conditional/README.md) |

Every family retains the original raw receipts, audit results, execution logs, frozen driver and auditor, source patch and source hash inventory, native qualification receipts, custom test sources, and available qualification logs. No binaries, dynamic libraries, Metal shader binaries, or multi-GB input fixtures are included. Original documentation drafts are retained by their original filenames; the family `README.md` copies adjust only local navigation links. A short redirect preserves the discard draft's historical cross-family link without changing the draft.

Raw evidence is copied byte-for-byte. Its original absolute source/library/fixture paths and hashes are intentionally unchanged. [archive-origins.json](archive-origins.json) maps each preserved file to its original location. Full replay with the historical auditors requires those original worktrees, inputs, and native images. Source patches and inventories preserve how the diagnostic native images differ from the pinned base commit.

The first copy/prefault qualification retained its CTest log, copy-lane JSON report, helper source, and combined qualification receipt. Separate raw stdout logs for its 51 prefault-helper checks and 36 pandas/direct-native join checks were never saved as files; their outcomes and setup corrections are recorded in `copy-prefault/native-qualification.json`. Those missing transcripts have not been reconstructed. The later unconditional and conditional qualifications include saved logs for every listed category.

[archive-verification.json](archive-verification.json) records the archival byte/hash and receipt-binding checks. [SHA256SUMS](SHA256SUMS) covers every archived file except itself, including this index and the origin/verification records. From this directory, verify the archive with:

```sh
shasum -a 256 -c SHA256SUMS
```

Auditing saved validation records and verifying archive hashes do not rerun the released DataFrames or the benchmark. Instrumentation, fixed phase order, limited repetitions, host memory state, and any unobserved reset paths remain subject to the scope stated in each report.
