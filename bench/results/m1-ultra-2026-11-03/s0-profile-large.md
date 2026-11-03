# S0 fresh-process and memory observations

Status: **fail**. Size: large. Processes per suite: 3.

Process wall time includes Python startup/imports, input construction, oracle checks, provenance and RSS polling. Internal pipeline samples are separate in JSON. This is cold-process overhead evidence, not a speedup claim.

| Suite | Status | Median process ms | Peak worker RSS MiB |
|---|---|---:|---:|
| pandas | fail | 9090.907 | 879.6 |
| graph | pass | 1005.197 | 523.5 |
| geo | pass | 1228.977 | 560.1 |
| applications | fail | 1112.707 | 161.5 |

RSS limits are observation/termination budgets. They do not implement GPU allocation admission, and overlapping Arrow/MLX/RSS counters must not be summed. Native shared allocation and reservation contracts are tested separately in the main S0 runner.

## Failed checks

- pandas: worker returned a nonzero exit code
- pandas: worker returned a nonzero exit code
- pandas: worker returned a nonzero exit code
- applications: worker returned a nonzero exit code
- applications: worker returned a nonzero exit code
- applications: worker returned a nonzero exit code