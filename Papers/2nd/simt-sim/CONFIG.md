*Prepared by `Hermes/DeepSeek-v4.1-Flash`*

# SIMT-Sim Configuration Format

Version 1 of the machine profile.

A simulation takes two inputs:

  1. a dynamic warp trace, whose header describes the kernel launch; and
  2. one YAML machine profile, described here.

The machine profile describes **one compute unit** — for the current CUDA target, one NVIDIA SM. Other architectures are future extensions. It does not describe a whole GPU. Launch data (`block_threads`, `grid_blocks`, `registers_per_thread`, `shared_bytes_per_block`) belongs to the trace header, not to this file.

See `Configs/Sample.yaml` for a complete example.

The schema is kernel-agnostic. Reduction is the first validation program; the simulator is also intended for other simple SIMT kernels such as vector add, SAXPY, scan, stencil, and matrix-vector multiply. The timing core must not contain reduction-specific assumptions.

## Design rules

- Use explicit unit suffixes: `_hz`, `_cycles`, `_bytes`, `_gbps`.
- One profile describes one compute unit.
- Timing-critical values have no hidden defaults.
- `null` means “not calibrated yet.” A draft profile may contain nulls; a timing run must not use a null required value.
- Unknown keys are errors. This catches typos and schema drift.
- `caches` is optional. An empty list means uncached mode: global accesses go directly to the global latency.
- Cache paths are explicit. Do not assume that every global load visits L1. That differs by architecture and by instruction cache policy.

## Units

| Suffix | Meaning |
|---|---|
| `_hz` | hertz |
| `_cycles` | core clock cycles |
| `_bytes` | bytes |
| `_gbps` | decimal gigabytes per second, 10^9 bytes/s |
| `_threads`, `_warps`, `_blocks`, `_requests` | counts |

All latencies and initiation intervals are in cycles of `clock_hz`.

Elapsed time is computed as `cycles / clock_hz`.

## Top-level fields

| Field | Type | Required | Description |
|---|---|---|---|
| `schema_version` | int | yes | Must be `1` for this document. |
| `name` | string | yes | Profile name, used in reports. |
| `clock_hz` | number | yes | Core clock. |
| `compute_unit` | map | yes | Warp geometry, schedulers, occupancy limits. |
| `shared_memory` | map | yes | Per-CU shared-memory geometry. |
| `caches` | list | no; default `[]` | Named caches. Empty means uncached. |
| `cache_paths` | map | if `caches` is non-empty | Ordered cache visits for each memory space and policy. |
| `memory` | map | yes | Global-memory latency, bandwidth, transactions, outstanding-request limits. |
| `ops` | map | yes | Latency and initiation interval per compute/control op class. |

## compute_unit

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `warp_size` | int | yes | — | Threads per warp. NVIDIA 32 for the current CUDA target; other architectures later. |
| `schedulers` | int | yes | — | Warp schedulers per CU. |
| `issue_width` | int | no | `1` | Warp instructions a scheduler can issue per cycle. |
| `max_warps_per_cu` | int | yes | — | Resident-warp limit for occupancy. |
| `max_threads_per_block` | int | yes | — | Launch validation limit. |
| `registers_per_cu` | int | no | `null` | Register-file size; needed for register-limited occupancy. |

Notes:

- Total peak issue rate is `schedulers * issue_width` warp instructions per cycle.
- There is no `lanes_per_scheduler` field. Functional-unit throughput is expressed by each op's `initiation_cycles`.
- `max_threads_per_cu` is derived as `max_warps_per_cu * warp_size`; it is not a separate field.
- `max_blocks_per_cu` is deferred because version 1 simulates one block.

## shared_memory

| Field | Type | Required | Description |
|---|---|---|---|
| `size_bytes` | int | yes | Per-CU shared-memory capacity. |
| `banks` | int | yes | Number of banks. |
| `bank_width_bytes` | int | yes | Bytes per bank per cycle. |
| `latency_cycles` | number | yes | Shared-memory hit latency. |

The shared memory is referenced by the reserved name `SHARED` in `cache_paths`. It is not listed in `caches`.

Bank conflicts are modeled from the per-warp addresses: split the warp access into per-bank word transactions, and add cycles proportional to the maximum number of transactions on any bank.

## caches

`caches` is a list of named caches. The list order does not define the access path; `cache_paths` does.

| Field | Type | Required | Description |
|---|---|---|---|
| `name` | string | yes | Unique name used by `cache_paths`. `SHARED` is reserved. |
| `size_bytes` | int | yes | Cache capacity. |
| `line_bytes` | int | yes | Cache-line size. |
| `associativity` | int | yes | Ways per set. Use a large value for fully associative if needed. |
| `latency_cycles` | number | yes | Hit latency at this level. |

Notes:

- A miss at one level proceeds to the next entry in the path.
- A miss in the last entry in a path costs `memory.global_latency_cycles`.
- `TEX`, `CONST`, etc. are ordinary cache names. The simulator does not assign special behavior to a name.
- Version 1 uses LRU replacement. Replacement policy, write policy, and cache scope (shared by multiple CUs) are deferred.
- `caches: []` is valid and means uncached mode. `cache_paths` is ignored in that case.

## cache_paths

`cache_paths` maps a memory space to an ordered list of cache names, from innermost to outermost.

For global memory, each cache policy is a separate path:

```yaml
cache_paths:
  global:
    default: [L1, L2]
    ca: [L1, L2]
    cg: [L2]
    cs: [L2]
    nc: [L1, L2]
  local: [L1, L2]
  shared: [SHARED]
  constant: [CONST]
```

Semantics:

- `default` is used when a memory instruction has no explicit cache policy.
- `ca`, `cg`, `cs`, `nc` correspond to PTX/CUDA cache policies. `nc` is the path for `ld.global.nc` / `__ldg()` (read-only cache).
- A policy key that is absent is an error if the trace uses that policy.
- An empty list (`[]`) bypasses all caches and goes directly to `memory.global_latency_cycles`.
- `global.default` is required whenever `caches` is non-empty.
- `local`, `shared`, and `constant` are single ordered lists.
- Every name in a path must be either `SHARED` or a `name` in `caches`.
- `shared: [SHARED]` is the normal shared-memory path. Do not route shared accesses through L1/L2.

The frontend must preserve the cache policy in the trace. A plain global load is `default`; `__ldg()` / `ld.global.nc` is `nc`. Without that field, the timing core cannot tell the two paths apart.

### Legacy NVIDIA example

This is the important non-modern case. On Kepler/Maxwell-era parts, the normal L1 is reserved for local memory; plain global loads go to L2, while `__ldg()` goes through the read-only/texture cache:

```yaml
caches:
  - {name: L1,  size_bytes: 49152, line_bytes: 128, associativity: 4, latency_cycles: null}
  - {name: TEX, size_bytes: 49152, line_bytes: 128, associativity: 4, latency_cycles: null}
  - {name: L2,  size_bytes: 1572864, line_bytes: 128, associativity: 16, latency_cycles: null}

cache_paths:
  global:
    default: [L2]
    ca: [L2]
    cg: [L2]
    cs: [L2]
    nc: [TEX, L2]
  local: [L1, L2]
  shared: [SHARED]
```

On Fermi, global default is `[L1, L2]`. On Volta and newer, global default and `nc` are `[L1, L2]`. The profile, not the simulator, chooses.

## memory

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `global_latency_cycles` | number | yes | — | Latency after a miss in the last cache level, or uncached global latency. |
| `bandwidth_gbps` | number | yes | — | Peak global-memory bandwidth, decimal GB/s. |
| `transaction_bytes` | int | yes | — | Coalescing/global-memory transaction granularity. |
| `max_outstanding_per_warp` | int | yes | — | In-flight global requests per warp. |
| `max_outstanding_per_cu` | int | no | `max_outstanding_per_warp * max_warps_per_cu` | In-flight global requests per CU. |

Notes:

- `transaction_bytes` is the global coalescing granularity; `line_bytes` is the cache-line size. They can differ (for example, 32-byte sectors and 128-byte lines).
- Version 1 has one global latency and one bandwidth cap. Separate read/write queues and DRAM bank timing are deferred.
- `max_outstanding_per_cu` must be at least `max_outstanding_per_warp` when supplied.

## ops

`ops` maps a semantic op class to latency and initiation interval:

```yaml
ops:
  FP32_FMA: {latency_cycles: 4, initiation_cycles: 1}
  FP32_ADD: {latency_cycles: 4, initiation_cycles: 1}
  INT_ADD:  {latency_cycles: 4, initiation_cycles: 1}
  INT_MUL:  {latency_cycles: 6, initiation_cycles: 2}
  SFU:      {latency_cycles: 20, initiation_cycles: 4}
  DP_FMA:   {latency_cycles: 8, initiation_cycles: 8}
  SHFL:     {latency_cycles: 8, initiation_cycles: 1}
  BAR:      {latency_cycles: 10}
  BRANCH:   {latency_cycles: 2, initiation_cycles: 1}
```

Semantics:

- `latency_cycles` is issue-to-result-available latency for a dependent instruction.
- `initiation_cycles` is the minimum spacing between two instructions of that class on the same pipeline. It encodes throughput.
- `BAR` requires only `latency_cycles`; it is the barrier cost after all warps arrive.
- `BRANCH` covers control-flow instructions; divergence is modeled by active masks in the trace.
- Memory op classes (`LD_GLOBAL`, `ST_GLOBAL`, `LD_SHARED`, `ST_SHARED`, `LD_LOCAL`, `ST_LOCAL`, `LD_CONSTANT`, `ST_CONSTANT`) are not listed in `ops`. Their timing comes from `shared_memory`, `caches`, `cache_paths`, and `memory`.
- `NOP` has no timing entry.
- Every compute/control class used by the trace must exist in `ops` with numeric values for a timing run.

Canonical compute/control classes for version 1:

```text
FP32_FMA, FP32_ADD, INT_ADD, INT_MUL, SFU, DP_FMA, SHFL, BAR, BRANCH
```

## Trace header

The trace header supplies the kernel/launch values that the profile does not contain:

| Field | Type | Description |
|---|---|---|
| `block_threads` | int | Threads per block. Must be a multiple of `warp_size` for the first version. |
| `grid_blocks` | int | Must be `1` in version 1 (one block, one CU). |
| `registers_per_thread` | int | Used for register-limited occupancy. |
| `shared_bytes_per_block` | int | Used for shared-memory occupancy and launch validation. |

Occupancy inputs:

```text
block_warps        = ceil(block_threads / warp_size)
warp_limit         = max_warps_per_cu
register_limit     = floor(registers_per_cu / (registers_per_thread * warp_size))
shared_block_limit = floor(shared_memory.size_bytes / shared_bytes_per_block)
```

If `registers_per_cu` is absent, ignore `register_limit`. If `shared_bytes_per_block` is zero, ignore `shared_block_limit`.

Report active warps and active threads, not only a percentage: two blocks with the same occupancy fraction can have different latency hiding if warp size or scheduler count differs.

## Validation rules

- `schema_version` must be `1`.
- `clock_hz`, `warp_size`, `schedulers`, `max_warps_per_cu`, `max_threads_per_block`, `size_bytes`, `banks`, `bank_width_bytes`, `latency_cycles`, `global_latency_cycles`, `bandwidth_gbps`, `transaction_bytes`, and `max_outstanding_per_warp` must be greater than zero.
- Cache names must be unique and must not be `SHARED`.
- Every name in `cache_paths` must exist in `caches` or be `SHARED`.
- If `caches` is non-empty, `cache_paths` must exist and `cache_paths.global.default` must be present.
- A cache policy used by the trace must have a path.
- `max_outstanding_per_cu`, if present, must be at least `max_outstanding_per_warp`.
- `max_threads_per_block` must not be exceeded by the trace header.
- `grid_blocks` must be `1`.
- Unknown keys are errors.
- A timing run rejects any required value that is `null`.

## Deferred for later versions

- Cache scope (per-CU, shared by a pair/quad of CUs)
- Cache replacement and write policies
- `max_blocks_per_cu` and multi-block scheduling
- Multi-CU topology, L2 partitioning, DRAM bank timing
- Separate read/write memory queues
- Tensor cores, TMA/WGMMA, asynchronous copy, distributed shared memory
- Power and thermal modeling
- AMD/HIP and MTT/MUSA profiles (after the CUDA version is finished)
