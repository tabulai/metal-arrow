// Test-only inclusion replaces allocation/thread failure points and the two
// public device entry points. No real Metal device or GPU is used by this test.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <errno.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

static atomic_int live_jobs, active_threads, completed_threads, create_calls, join_calls;
static atomic_int created_devices, destroyed_devices;
static atomic_int default_policy_mismatches;
static atomic_bool enumeration_entered, hold_enumeration;
static int fail_allocate, fail_attributes, fail_policy, fail_create_call, device_mode;

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition); exit(1); \
} } while (0)

@interface BootstrapFakeDevice : NSObject
@end
@implementation BootstrapFakeDevice
- (void)dealloc {
    atomic_fetch_add(&destroyed_devices, 1);
    [super dealloc];
}
@end

static NSArray<id<MTLDevice>>* fake_devices(void) {
    atomic_store(&enumeration_entered, true);
    while (atomic_load(&hold_enumeration)) usleep(1000);
    if (device_mode == 1) [NSException raise:@"InjectedDeviceFailure" format:@"test only"];
    if (device_mode == 2) return [[NSArray alloc] init];
    BootstrapFakeDevice* device = [[BootstrapFakeDevice alloc] init];
    atomic_fetch_add(&created_devices, 1);
    NSArray* devices = [[NSArray alloc] initWithObjects:device, nil];
    [device release];
    return devices;
}

static id<MTLDevice> fake_default_device(void) { return nil; }

static void* test_calloc(size_t count, size_t size) {
    if (fail_allocate) return NULL;
    void* result = calloc(count, size);
    if (result) atomic_fetch_add(&live_jobs, 1);
    return result;
}

static void test_free(void* pointer) {
    if (pointer) atomic_fetch_sub(&live_jobs, 1);
    free(pointer);
}

static int test_attr_init(pthread_attr_t* attributes) {
    return fail_attributes ? ENOMEM : pthread_attr_init(attributes);
}

static int test_get_policy(pthread_t thread, qos_class_t* qos, int* relative) {
    return fail_policy ? EINVAL : pthread_get_qos_class_np(thread, qos, relative);
}

typedef struct {
    void* (*function)(void*);
    void* argument;
    bool default_attributes;
} TestThread;

static void* counted_thread(void* opaque) {
    TestThread* start = opaque;
    void* (*function)(void*) = start->function;
    void* argument = start->argument;
    const bool default_attributes = start->default_attributes;
    free(start);
    if (default_attributes) {
        qos_class_t qos;
        int relative;
        if (pthread_get_qos_class_np(pthread_self(), &qos, &relative) != 0 ||
            qos != QOS_CLASS_DEFAULT || relative != 0)
            atomic_fetch_add(&default_policy_mismatches, 1);
    }
    atomic_fetch_add(&active_threads, 1);
    void* result = function(argument);
    atomic_fetch_sub(&active_threads, 1);
    atomic_fetch_add(&completed_threads, 1);
    return result;
}

static int test_create(pthread_t* thread, const pthread_attr_t* attributes,
                       void* (*function)(void*), void* argument) {
    int call = atomic_fetch_add(&create_calls, 1) + 1;
    if (call == fail_create_call) return EAGAIN;
    TestThread* start = malloc(sizeof(*start));
    if (!start) return ENOMEM;
    start->function = function;
    start->argument = argument;
    start->default_attributes = attributes == NULL;
    int status = pthread_create(thread, attributes, counted_thread, start);
    if (status) free(start);
    return status;
}

static int test_join(pthread_t thread, void** result) {
    atomic_fetch_add(&join_calls, 1);
    return pthread_join(thread, result);
}

#define MTLCopyAllDevices fake_devices
#define MTLCreateSystemDefaultDevice fake_default_device
#define calloc test_calloc
#define free test_free
#define pthread_attr_init test_attr_init
#define pthread_get_qos_class_np test_get_policy
#define pthread_create test_create
#define pthread_join test_join
#include "bootstrap.m"
#undef MTLCopyAllDevices
#undef MTLCreateSystemDefaultDevice
#undef calloc
#undef free
#undef pthread_attr_init
#undef pthread_get_qos_class_np
#undef pthread_create
#undef pthread_join

static void reset(void) {
    CHECK(atomic_load(&live_jobs) == 0);
    CHECK(atomic_load(&active_threads) == 0);
    atomic_store(&completed_threads, 0);
    atomic_store(&create_calls, 0);
    atomic_store(&join_calls, 0);
    atomic_store(&created_devices, 0);
    atomic_store(&destroyed_devices, 0);
    atomic_store(&default_policy_mismatches, 0);
    atomic_store(&enumeration_entered, false);
    atomic_store(&hold_enumeration, false);
    fail_allocate = fail_attributes = fail_policy = fail_create_call = device_mode = 0;
}

static void check_clean(int expected_threads, int expected_devices) {
    CHECK(atomic_load(&live_jobs) == 0);
    CHECK(atomic_load(&active_threads) == 0);
    CHECK(atomic_load(&completed_threads) == expected_threads);
    CHECK(atomic_load(&join_calls) == expected_threads);
    CHECK(atomic_load(&created_devices) == expected_devices);
    CHECK(atomic_load(&destroyed_devices) == expected_devices);
    CHECK(atomic_load(&default_policy_mismatches) == 0);
}

static void* check_caller_policy(void* unused) {
    (void)unused;
    qos_class_t before, after;
    int before_relative, after_relative;
    CHECK(pthread_get_qos_class_np(pthread_self(), &before, &before_relative) == 0);
    void* token = NULL;
    CHECK(ma_bootstrap_begin_v1(&token) == 0 && token);
    CHECK(ma_bootstrap_wait_v1(token) == 0);
    unsigned caller, worker;
    int caller_relative, worker_relative;
    CHECK(ma_bootstrap_policy_v1(token, &caller, &caller_relative, &worker, &worker_relative) == 0);
    CHECK(caller == before && worker == before);
    CHECK(caller_relative == before_relative && worker_relative == before_relative);
    ma_bootstrap_release_v1(token);
    CHECK(pthread_get_qos_class_np(pthread_self(), &after, &after_relative) == 0);
    CHECK(after == before && after_relative == before_relative);
    return NULL;
}

int main(void) {
    @autoreleasepool {
        CHECK(ma_bootstrap_begin_v1(NULL) == 7);
        CHECK(ma_bootstrap_wait_v1(NULL) == 5);
        ma_bootstrap_release_v1(NULL);
        for (int failure = 0; failure < 4; ++failure) {
            reset();
            fail_allocate = failure == 0;
            fail_attributes = failure == 1;
            fail_policy = failure == 2;
            fail_create_call = failure == 3 ? 1 : 0;
            void* token = (void*)(uintptr_t)1;
            CHECK(ma_bootstrap_begin_v1(&token) == 8);
            CHECK(token == NULL);
            check_clean(0, 0);
        }
        puts("PASS pre-start allocation/attribute/policy/thread failure ownership");

        reset();
        fail_create_call = 3; // Outer driver plus one prerequisite, then fail.
        void* token = NULL;
        CHECK(ma_bootstrap_begin_v1(&token) == 0 && token);
        CHECK(ma_bootstrap_wait_v1(token) == 0);
        CHECK(atomic_load(&destroyed_devices) == 0); // Still retained through wait.
        ma_bootstrap_release_v1(token);
        check_clean(2, 1);
        puts("PASS partial prerequisite launch joins and retained device lifetime");

        reset();
        token = NULL;
        CHECK(ma_bootstrap_begin_v1(&token) == 0 && token);
        CHECK(ma_bootstrap_wait_v1(token) == 0);
        CHECK(ma_bootstrap_wait_v1(token) == 0);
        unsigned caller, worker;
        int caller_relative, worker_relative;
        CHECK(ma_bootstrap_policy_v1(token, &caller, &caller_relative, &worker, &worker_relative) == 0);
        if (caller != QOS_CLASS_UNSPECIFIED) {
            CHECK(caller == worker);
            CHECK(caller_relative == worker_relative);
        }
        CHECK(atomic_load(&destroyed_devices) == 0);
        ma_bootstrap_release_v1(token);
        check_clean(6, 1);
        puts("PASS repeated wait, caller-policy preservation, one final release");

        const qos_class_t policies[] = {QOS_CLASS_UTILITY, QOS_CLASS_DEFAULT,
                                       QOS_CLASS_USER_INITIATED, QOS_CLASS_USER_INTERACTIVE};
        for (size_t index = 0; index < 4; ++index) {
            reset();
            pthread_attr_t attributes;
            CHECK(pthread_attr_init(&attributes) == 0);
            CHECK(pthread_attr_set_qos_class_np(&attributes, policies[index], -5) == 0);
            pthread_t caller_thread;
            CHECK(pthread_create(&caller_thread, &attributes, check_caller_policy, NULL) == 0);
            CHECK(pthread_attr_destroy(&attributes) == 0);
            CHECK(pthread_join(caller_thread, NULL) == 0);
            check_clean(6, 1);
        }
        puts("PASS four caller policies/relative offsets, unchanged callers, default21 prerequisites");

        reset();
        token = NULL;
        CHECK(ma_bootstrap_begin_v1(&token) == 0 && token);
        ma_bootstrap_release_v1(token);
        check_clean(6, 1);
        puts("PASS release joins a token that was never waited");

        for (int mode = 1; mode <= 2; ++mode) {
            reset();
            device_mode = mode;
            token = NULL;
            CHECK(ma_bootstrap_begin_v1(&token) == 0 && token);
            CHECK(ma_bootstrap_wait_v1(token) == (mode == 1 ? 3 : 2));
            ma_bootstrap_release_v1(token);
            check_clean(6, 0);
        }
        puts("PASS device exception/no-device failures join all prerequisites");

        reset();
        void* tokens[8] = {0};
        for (int i = 0; i < 8; ++i) CHECK(ma_bootstrap_begin_v1(&tokens[i]) == 0 && tokens[i]);
        for (int i = 0; i < 8; ++i) {
            CHECK(ma_bootstrap_wait_v1(tokens[i]) == 0);
            ma_bootstrap_release_v1(tokens[i]);
        }
        check_clean(48, 8);
        puts("PASS eight independent concurrent tokens");

        reset();
        atomic_store(&hold_enumeration, true);
        token = NULL;
        CHECK(ma_bootstrap_begin_v1(&token) == 0 && token);
        for (int attempt = 0; attempt < 2000 && !atomic_load(&enumeration_entered); ++attempt) usleep(1000);
        CHECK(atomic_load(&enumeration_entered));
        pid_t child = fork();
        CHECK(child >= 0);
        if (!child) {
            alarm(3);
            void* invalid = (void*)(uintptr_t)1;
            if (ma_bootstrap_wait_v1(invalid) != 5) _exit(10);
            if (ma_bootstrap_policy_v1(invalid, NULL, NULL, NULL, NULL) != 5) _exit(11);
            ma_bootstrap_release_v1(invalid);
            if (ma_bootstrap_begin_v1(&invalid) != 5 || invalid != NULL) _exit(12);
            _exit(0);
        }
        int child_status = 0;
        CHECK(waitpid(child, &child_status, 0) == child);
        CHECK(WIFEXITED(child_status) && WEXITSTATUS(child_status) == 0);
        atomic_store(&hold_enumeration, false);
        CHECK(ma_bootstrap_wait_v1(token) == 0);
        ma_bootstrap_release_v1(token);
        check_clean(6, 1);
        puts("PASS fork during pending bootstrap rejects before dereference/join/release");
    }
    puts("PASS all native bootstrap lifecycle checks (fake devices, no GPU)");
    return 0;
}
