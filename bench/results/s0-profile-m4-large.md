# S0 fresh-process and memory observations

Status: **pass**. Size: large. Processes per suite: 3.

Process wall time includes Python startup/imports, input construction, oracle checks, provenance and RSS polling. Internal pipeline samples are separate in JSON. This is cold-process overhead evidence, not a speedup claim.

| Suite | Status | Median process ms | Peak worker RSS MiB |
|---|---|---:|---:|
| pandas | pass | 6086.376 | 716.1 |
| graph | pass | 1521.508 | 922.7 |
| geo | pass | 856.311 | 533.4 |
| applications | pass | 863.198 | 150.6 |

RSS limits are observation/termination budgets. They do not implement GPU allocation admission, and overlapping Arrow/MLX/RSS counters must not be summed. Native shared allocation and reservation contracts are tested separately in the main S0 runner.
