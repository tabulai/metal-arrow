# Q4 large-copy lane reversal

A qualified isolated probe atop the first float-resource prototype used the same native image/context with copy caps 4→8→16→4. Each phase ran historical `540fd` raw-sort control, both CPU peers and two consecutive public Metal calls, then repeated with peer order reversed. Four separately retained warmups preceded the phases. All **44 outputs** passed full oracle/schema/fresh-input checks; the independent [audit](audit.json) verified control resets, actual copy observations and nested stage arithmetic.

| Phase | Copy cap | Metal median ms | Metal minimum–maximum ms | Import median ms | Native median ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 50.072 | 47.028–72.932 | 29.103 | 19.565 |
| 2 | 8 | 45.090 | 41.192–47.470 | 23.811 | 19.805 |
| 3 | 16 | 35.268 | 34.372–35.933 | 14.591 | 19.261 |
| 4 | 4 | 49.125 | 43.239–53.789 | 28.175 | 18.373 |

Each phase has four timed Metal calls. Every call observed exactly four eligible fresh copies totaling 2 GB, with the requested cap used; CPU peers and the historical control did not change probe counters. Setters/getters and their recorded cost are outside complete-call timers; actual copy/policy work and all timing-wrapper overhead remain inside. Only Metal payloads of at least 256 MiB use the experimental cap.

Sixteen lanes produced the lowest whole-call/import medians in this fixed-order screen. The final production comparison is separate and uninstrumented; these diagnostic calls are not pooled into its medians. A slow four-lane 72.932 ms sample remains included.

The [raw receipt](result.json), [all calls log](worker.log), [driver](copy_lanes_q4.py), [auditor](audit_copy_lanes_q4.py), [native patch](native-probe.patch), [source snapshot](source-snapshot.json), [READY pins](ready.json) and [25-check focused qualification](copy-qualification.json) are retained. The stronger position-distinct byte-pattern qualification supersedes an earlier periodic-pattern helper run, whose receipts/logs are also retained. The focused helper proves copy coverage/ownership/lifetime/CPU fallback; final production qualification is recorded in the parent official archive.
