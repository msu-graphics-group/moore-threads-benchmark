/* Prepared by `Hermes/DeepSeek-v4.1-Flash` */
/*
 * SIMT-Sim runtime C API.
 *
 * This is a small CUDA-like host runtime for loading SIMT-IR kernels,
 * managing opaque device buffers, launching one-block kernels, and
 * reporting timing statistics. It is a C99-compatible header; the
 * implementation is expected to be C++17.
 *
 * Device pointers returned by simtMalloc() are opaque handles. The host
 * must not dereference them; use simtMemcpy() to move data.
 *
 * The runtime keeps one current machine profile per process. It is not
 * thread-safe in version 0.1. simtShutdown() invalidates all buffers and
 * kernel handles created under the current profile.
 */

#ifndef SIMT_RUNTIME_H
#define SIMT_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SIMT_RUNTIME_VERSION_MAJOR 0
#define SIMT_RUNTIME_VERSION_MINOR 1
#define SIMT_RUNTIME_VERSION_PATCH 0

#define SIMT_DEFAULT_PROFILE_ENV "SIMT_PROFILE"
#define SIMT_STATS_FILE_ENV "SIMT_STATS_FILE"
#define SIMT_DEFAULT_STATS_FILE "simt_stats.log"

#ifndef SIMT_API
#define SIMT_API
#endif

#define SIMT_MAX_CACHES 8
#define SIMT_CACHE_NAME_MAX 24

/*
 * Error codes. Names follow the CUDA runtime style so simtify can map
 * cudaSuccess/cudaError* to simtSuccess/simtError* mechanically.
 */
typedef enum simtError {
    simtSuccess = 0,
    simtErrorNotInitialized,
    simtErrorAlreadyInitialized,
    simtErrorInvalidValue,
    simtErrorOutOfMemory,
    simtErrorIO,
    simtErrorProfile,
    simtErrorIRParse,
    simtErrorIRUnsupported,
    simtErrorBadArgs,
    simtErrorOutOfBounds,
    simtErrorUnsupported,
    simtErrorSimulation,
    simtErrorInternal
} simtError_t;

/* Direction for simtMemcpy(), matching CUDA's naming style. */
typedef enum simtMemcpyKind {
    simtMemcpyHostToDevice = 0,
    simtMemcpyDeviceToHost = 1,
    simtMemcpyDeviceToDevice = 2
} simtMemcpyKind;

/*
 * CUDA-compatible block/grid dimension type.
 *
 * In C this is a plain struct initialized as dim3 d = {x, y, z};.
 * In C++ it has CUDA's three-argument constructor with defaults, so
 * existing host code such as dim3 block(256); compiles unchanged.
 * Do not include this header together with CUDA's runtime headers.
 */
typedef struct dim3 {
    unsigned int x;
    unsigned int y;
    unsigned int z;
#ifdef __cplusplus
    dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1)
        : x(vx), y(vy), z(vz) {}
#endif
} dim3;

/* Opaque handle to a loaded SIMT-IR kernel. */
typedef struct simtKernel simtKernel;

/* Memory transaction and byte counts by address space. */
typedef struct simtMemoryStats {
    uint64_t global_transactions;
    uint64_t shared_transactions;
    uint64_t local_transactions;
    uint64_t constant_transactions;

    uint64_t global_bytes;
    uint64_t shared_bytes;
    uint64_t local_bytes;
    uint64_t constant_bytes;
} simtMemoryStats;

/* Per-cache counters. name is a NUL-terminated cache name from the profile. */
typedef struct simtCacheStats {
    char name[SIMT_CACHE_NAME_MAX];
    uint64_t accesses;
    uint64_t hits;
    uint64_t misses;
    uint64_t bytes;
} simtCacheStats;

/* Cycle breakdown by stall reason. */
typedef struct simtStallStats {
    uint64_t dependency_cycles;
    uint64_t issue_cycles;
    uint64_t memory_cycles;
    uint64_t barrier_cycles;
    uint64_t branch_cycles;
    uint64_t other_cycles;
} simtStallStats;

/*
 * Statistics from one kernel launch.
 *
 * cycles is the simulated core-cycle count. elapsed_ns is the simulated
 * time derived from cycles and the profile clock. wall_time_ns is host
 * wall-clock time spent in simtLaunchKernel().
 *
 * occupancy is a fraction in [0.0, 1.0]. active_warps, max_warps, and
 * active_threads describe the simulated block's resource usage.
 */
typedef struct simtStats {
    uint64_t cycles;
    double elapsed_ns;
    uint64_t wall_time_ns;
    uint64_t warp_instructions;

    double ipc;
    double cpi;

    uint32_t active_warps;
    uint32_t max_warps;
    uint32_t active_threads;
    uint32_t max_threads;
    double occupancy;

    simtMemoryStats memory;
    simtStallStats stalls;

    uint32_t cache_count;
    simtCacheStats caches[SIMT_MAX_CACHES];
} simtStats;

/*
 * Select the machine profile and initialize the runtime.
 * profile_path is a YAML profile such as "Configs/GeForce2080Ti.yaml".
 * Only one profile may be active in a process in version 0.1.
 *
 * Initialization also opens the statistics log. The log path is taken
 * from SIMT_STATS_FILE; if unset, "simt_stats.log" in the current working
 * directory is used. Use "-" for stdout or "" to disable automatic logging.
 */
SIMT_API simtError_t simtInit(const char *profile_path);

/*
 * Twin of simtInit() that reads the profile path from an environment
 * variable. env_var_name is the variable name, e.g. "SIMT_PROFILE".
 * If env_var_name is NULL, "SIMT_PROFILE" is used. A missing or empty
 * variable returns simtErrorProfile.
 *
 * simtify inserts this form by default, so the user can switch profiles
 * without regenerating the host program:
 *
 *     SIMT_PROFILE=Configs/GeForce780Ti.yaml ./prog_simt
 */
SIMT_API simtError_t simtInitFromEnv(const char *env_var_name);

/* Tear down the current profile and release its buffers and kernels. */
SIMT_API void simtShutdown(void);

/*
 * Allocate an opaque global-memory buffer on the simulated device.
 * On success, *device_ptr receives the handle. The host must not dereference it.
 */
SIMT_API simtError_t simtMalloc(void **device_ptr, size_t bytes);

/* Free a buffer returned by simtMalloc(). simtFree(NULL) is a no-op. */
SIMT_API simtError_t simtFree(void *device_ptr);

/*
 * Copy bytes between host and device buffers.
 * H2D: dst is a device handle, src is host memory.
 * D2H: dst is host memory, src is a device handle.
 * D2D: both dst and src are device handles.
 */
SIMT_API simtError_t simtMemcpy(void *dst, const void *src, size_t bytes,
                                simtMemcpyKind kind);

/* Fill a device buffer with the low byte of value. */
SIMT_API simtError_t simtMemset(void *device_ptr, int value, size_t bytes);

/*
 * Parse and load a SIMT-IR file, e.g. "IRs/reduction.simt-sim".
 * The returned kernel handle belongs to the current profile.
 */
SIMT_API simtError_t simtLoadKernel(const char *ir_path, simtKernel **kernel);

/* Release a kernel loaded by simtLoadKernel(). */
SIMT_API simtError_t simtUnloadKernel(simtKernel *kernel);

/*
 * Launch a loaded kernel synchronously.
 *
 * grid must be (1,1,1) in version 0.1. block gives the block dimensions.
 * args is an array of pointers to argument values, in kernel-parameter order.
 * For a pointer parameter, the corresponding element points to a void*
 * device handle. For a scalar parameter, it points to the scalar value.
 * The runtime validates argument count and types against the IR kernel.
 *
 * shared_bytes is reserved for future dynamic shared memory and must be 0
 * in version 0.1.
 *
 * stats may be NULL. If non-NULL, it is filled on success. The launch is
 * synchronous; statistics describe this launch only. On success, a report
 * is also appended to the statistics log unless automatic logging is disabled.
 */
SIMT_API simtError_t simtLaunchKernel(simtKernel *kernel,
                                      dim3 grid,
                                      dim3 block,
                                      void **args,
                                      size_t shared_bytes,
                                      simtStats *stats);

/*
 * Synchronize the current device. Version 0.1 launches synchronously, so
 * this is a no-op that returns simtSuccess after initialization.
 */
SIMT_API simtError_t simtDeviceSynchronize(void);

/* Return the last error recorded for the current runtime context. */
SIMT_API simtError_t simtGetLastError(void);

/* Return a short human-readable string for an error code. */
SIMT_API const char *simtGetErrorString(simtError_t error);

/* Print a formatted statistics report to stdout. */
SIMT_API void simtPrintStats(const simtStats *stats);

#ifdef __cplusplus
}
#endif

#endif /* SIMT_RUNTIME_H */
