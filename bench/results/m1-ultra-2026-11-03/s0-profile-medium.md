# S0 fresh-process and memory observations

Status: **fail**. Size: medium. Processes per suite: 3.

Process wall time includes Python startup/imports, input construction, oracle checks, provenance and RSS polling. Internal pipeline samples are separate in JSON. This is cold-process overhead evidence, not a speedup claim.

| Suite | Status | Median process ms | Peak worker RSS MiB |
|---|---|---:|---:|
| pandas | fail | 1333.586 | 188.3 |
| graph | pass | 896.024 | 139.6 |
| geo | pass | 673.964 | 174.5 |
| applications | fail | 1127.328 | 160.4 |

RSS limits are observation/termination budgets. They do not implement GPU allocation admission, and overlapping Arrow/MLX/RSS counters must not be summed. Native shared allocation and reservation contracts are tested separately in the main S0 runner.

## Failed checks

- pandas: worker returned a nonzero exit code
- pandas: worker returned a nonzero exit code
- pandas: worker returned a nonzero exit code
- applications: worker returned a nonzero exit code
- applications: worker returned a nonzero exit code
- applications: worker returned a nonzero exit code