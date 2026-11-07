#pragma once

// Private, versioned ABI for the explicit benchmark experiment only. A single
// owner serializes operations on each token and keeps the helper DSO loaded.
// 0 success; 2 no device; 3 Objective-C exception; 5 wrong process/invalid token;
// 6 join failure; 7 invalid argument; 8 allocation/attribute/thread-start failure.

// Clear *out first. Success publishes an owned token before native return, so
// cleanup can recover ownership if Python is interrupted at the return boundary.
int ma_bootstrap_begin_v1(void** out);

// Join all work and keep the selected device retained. Repeated waits are safe.
int ma_bootstrap_wait_v1(void* token);

// Join if needed, then release the retained device and token. An inherited token
// is intentionally abandoned in a fork child. A join failure never frees state
// still potentially owned by a running thread.
void ma_bootstrap_release_v1(void* token);

// Read requested caller/worker policy after wait has joined the worker.
int ma_bootstrap_policy_v1(void* token, unsigned* caller, int* caller_relative,
                         unsigned* worker, int* worker_relative);
