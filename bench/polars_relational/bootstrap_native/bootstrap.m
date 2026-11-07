// Benchmark-only companion bootstrap. The production core and package never
// load this helper. Its five prerequisite tasks intentionally mirror
// src/runtime/metal_storage.cpp, preserving that core binary for comparison.
// One owner serializes each token and keeps this DSO loaded through release.
// Failures invalidate the explicit experiment; they never change core policy.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CoreFoundation/CoreFoundation.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>

#include "bootstrap.h"
#include "trace.h"

static pid_t helper_process;

__attribute__((constructor)) static void capture_process(void) {
    // Capturing identity performs no Metal work.
    helper_process = getpid();
}

static void* prerequisite(void* opaque) {
    const size_t index = (size_t)(uintptr_t)opaque;
    const uint64_t span = BOOTSTRAP_TRACE_START();
    @try {
        @autoreleasepool {
            if (index == 0) {
                CFBundleRef bundle = CFBundleGetMainBundle();
                if (bundle) (void)CFBundleGetLocalInfoDictionary(bundle);
            } else if (index == 1) {
                CFPropertyListRef languages = CFPreferencesCopyAppValue(CFSTR("AppleLanguages"),
                                                                       kCFPreferencesCurrentApplication);
                if (languages) CFRelease(languages);
            } else if (index == 2) {
                char path[4096];
                (void)confstr(_CS_DARWIN_USER_CACHE_DIR, path, sizeof(path));
            } else if (index == 3) {
                CFBundleRef bundle = CFBundleGetMainBundle();
                if (bundle) {
                    CFURLRef bundle_url = CFBundleCopyBundleURL(bundle);
                    if (bundle_url) {
                        CFStringRef path = CFURLCopyFileSystemPath(bundle_url, kCFURLPOSIXPathStyle);
                        CFRelease(bundle_url);
                        if (path) {
                            CFURLRef url = CFURLCreateWithFileSystemPath(NULL, path, kCFURLPOSIXPathStyle, true);
                            CFRelease(path);
                            if (url) {
                                CFTypeRef value = NULL;
                                CFErrorRef error = NULL;
                                (void)CFURLCopyResourcePropertyForKey(url, kCFURLIsApplicationKey, &value, &error);
                                if (value) CFRelease(value);
                                if (error) CFRelease(error);
                                CFRelease(url);
                            }
                        }
                    }
                }
            } else {
                (void)[[NSProcessInfo processInfo] operatingSystemVersionString];
            }
        }
    } @catch (NSException*) {
        // Optional cache reads never replace the core's errors.
    } @finally {
        const char* labels[] = {"helper_prereq_bundle", "helper_prereq_preferences", "helper_prereq_cache",
                               "helper_prereq_application", "helper_prereq_system_version"};
        BOOTSTRAP_TRACE_END(labels[index], span);
    }
    return NULL;
}

typedef struct {
    pid_t pid;
    pthread_t thread;
    bool joined;
    int status;
    id<MTLDevice> device;
    qos_class_t caller_qos;
    int caller_relative;
    qos_class_t worker_qos;
    int worker_relative;
} Job;

static void* initialize(void* opaque) {
    Job* job = opaque;
    const uint64_t span = BOOTSTRAP_TRACE_START();
    pthread_t workers[5];
    size_t started = 0;
    @try {
        @autoreleasepool {
            @try {
                (void)pthread_get_qos_class_np(pthread_self(), &job->worker_qos, &job->worker_relative);
                // Default pthread attributes match the original std::thread cache
                // workers; only the outer driver thread copies caller policy.
                const uint64_t launch_span = BOOTSTRAP_TRACE_START();
                for (size_t index = 0; index < 5; ++index) {
                    if (pthread_create(&workers[index], NULL, prerequisite, (void*)(uintptr_t)index) != 0)
                        break;
                    ++started;
                }
                BOOTSTRAP_TRACE_END("helper_prerequisite_launch", launch_span);
                const uint64_t enumeration_span = BOOTSTRAP_TRACE_START();
                @try {
                    NSArray<id<MTLDevice>>* devices = MTLCopyAllDevices();
                    @try {
                        if ([devices count] == 1) job->device = [devices[0] retain];
                    } @finally {
                        [devices release];
                    }
                    if (!job->device) job->device = MTLCreateSystemDefaultDevice();
                } @finally {
                    BOOTSTRAP_TRACE_END("helper_enumeration", enumeration_span);
                }
                job->status = job->device ? 0 : 2;
            } @finally {
                // Match the original C++ prerequisite destructor: join every
                // started worker before the parent autorelease pool drains,
                // including when enumeration or selection raises.
                const uint64_t join_span = BOOTSTRAP_TRACE_START();
                for (size_t index = 0; index < started; ++index)
                    if (pthread_join(workers[index], NULL) != 0) job->status = 6;
                BOOTSTRAP_TRACE_END("helper_prerequisite_join", join_span);
            }
        }
    } @catch (NSException*) {
        // The prerequisites have already joined if pool draining raises.
        job->status = 3;
    } @finally {
        BOOTSTRAP_TRACE_END("bootstrap_worker", span);
    }
    return NULL;
}

static int start_job(void** out) {
    Job* job = calloc(1, sizeof(*job));
    if (!job) return 8;
    job->pid = getpid();
    job->status = 1;
    pthread_attr_t attributes;
    if (pthread_attr_init(&attributes) != 0) {
        free(job);
        return 8;
    }
    const int policy_status = pthread_get_qos_class_np(pthread_self(), &job->caller_qos, &job->caller_relative);
    int attribute_status = 0;
    if (policy_status == 0 && job->caller_qos != QOS_CLASS_UNSPECIFIED)
        attribute_status = pthread_attr_set_qos_class_np(&attributes, job->caller_qos, job->caller_relative);
    const int create_status = policy_status == 0 && attribute_status == 0
        ? pthread_create(&job->thread, &attributes, initialize, job) : -1;
    (void)pthread_attr_destroy(&attributes);
    if (create_status != 0) {
        free(job);
        return 8;
    }
    // Publish native ownership before returning through ctypes: a pending
    // Python interruption can still recover and release the out-token.
    *out = job;
    return 0;
}

int ma_bootstrap_begin_v1(void** out) {
    if (!out) return 7;
    *out = NULL;
    if (getpid() != helper_process) return 5;
    const uint64_t span = BOOTSTRAP_TRACE_START();
    const int status = start_job(out);
    BOOTSTRAP_TRACE_END("bootstrap_begin", span);
    return status;
}

int ma_bootstrap_wait_v1(void* opaque) {
    if (!opaque || getpid() != helper_process) return 5;
    Job* job = opaque;
    if (getpid() != job->pid) return 5;
    const uint64_t span = BOOTSTRAP_TRACE_START();
    if (!job->joined) {
        if (pthread_join(job->thread, NULL) != 0) {
            BOOTSTRAP_TRACE_END("helper_wait", span);
            return 6;
        }
        job->joined = true;
    }
    BOOTSTRAP_TRACE_END("helper_wait", span);
    return job->status;
}

void ma_bootstrap_release_v1(void* opaque) {
    // Never touch inherited synchronization or Metal objects in a fork child.
    if (!opaque || getpid() != helper_process) return;
    Job* job = opaque;
    if (getpid() != job->pid) return;
    const uint64_t span = BOOTSTRAP_TRACE_START();
    (void)ma_bootstrap_wait_v1(job);
    if (!job->joined) {
        BOOTSTRAP_TRACE_END("helper_release", span);
        return; // Never free a running thread's state after a join error.
    }
    @try {
        [job->device release];
    } @catch (NSException*) {
    }
    free(job);
    BOOTSTRAP_TRACE_END("helper_release", span);
}

int ma_bootstrap_policy_v1(void* opaque, unsigned* caller, int* caller_relative,
                        unsigned* worker, int* worker_relative) {
    if (!opaque || getpid() != helper_process) return 5;
    const Job* job = opaque;
    if (getpid() != job->pid || !job->joined) return 5;
    if (!caller || !caller_relative || !worker || !worker_relative) return 7;
    *caller = (unsigned)job->caller_qos;
    *caller_relative = job->caller_relative;
    *worker = (unsigned)job->worker_qos;
    *worker_relative = job->worker_relative;
    return 0;
}
