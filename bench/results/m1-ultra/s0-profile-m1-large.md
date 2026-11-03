# S0 fresh-process and memory observations

Status: **pass**. Size: large. Processes per suite: 1.

Process wall time includes Python startup/imports, input construction, oracle checks, provenance and RSS polling. Internal pipeline samples are separate in JSON. This is cold-process overhead evidence, not a speedup claim.

| Suite | Status | Median process ms | Peak worker RSS MiB |
|---|---|---:|---:|
| pandas | pass | 8313.161 | 717.6 |
| graph | pass | 1912.936 | 923.6 |
| geo | pass | 1240.543 | 535.5 |
| applications | pass | 1146.237 | 150.0 |

RSS limits are observation/termination budgets. They do not implement GPU allocation admission, and overlapping Arrow/MLX/RSS counters must not be summed. Native shared allocation and reservation contracts are tested separately in the main S0 runner.
