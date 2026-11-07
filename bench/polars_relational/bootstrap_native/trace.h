#pragma once

// Diagnostics only. Never enable this header's logging for measured timings.
// Python perf_counter_ns on the supported macOS interpreters uses this same
// mach_absolute_time clock. Use local timebase storage to avoid shared state.
#include <stdint.h>
#ifdef MA_BOOTSTRAP_TRACE
#include <inttypes.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <stdio.h>

static uint64_t bootstrap_trace_now(void) {
    mach_timebase_info_data_t base;
    (void)mach_timebase_info(&base);
    return (uint64_t)((__uint128_t)mach_absolute_time() * base.numer / base.denom);
}

static void bootstrap_trace_end(const char* label, uint64_t start) {
    const uint64_t end = bootstrap_trace_now();
    uint64_t thread = 0;
    (void)pthread_threadid_np(NULL, &thread);
    fprintf(stderr, "PI_TRACE {\"label\":\"%s\",\"kernel\":\"\",\"thread_id\":%" PRIu64
                    ",\"start_ns\":%" PRIu64 ",\"elapsed_ns\":%" PRIu64 "}\n",
            label, thread, start, end - start);
}
#define BOOTSTRAP_TRACE_START() bootstrap_trace_now()
#define BOOTSTRAP_TRACE_END(label, start) bootstrap_trace_end(label, start)
#else
#define BOOTSTRAP_TRACE_START() UINT64_C(0)
#define BOOTSTRAP_TRACE_END(label, start) do { (void)sizeof(label); (void)sizeof(start); } while (0)
#endif
