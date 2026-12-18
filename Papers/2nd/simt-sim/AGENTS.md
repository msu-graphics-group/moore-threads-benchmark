*Prepared by `Hermes/DeepSeek-v4.1-Flash`*

# AGENTS.md — SIMT-Sim

## What this project is

SIMT-Sim is a small, parameterized, trace-driven timing simulator for **one SIMT compute unit**. The current target is NVIDIA CUDA: one SM, one thread block, dynamic warp trace, and a YAML machine profile.

It estimates cycles, elapsed time, memory transactions, cache behavior, occupancy, and stall breakdown. Its purpose is comparative and explanatory, not cycle-accurate prediction.

The design keeps the timing core vendor-neutral, but AMD/HIP and MTT/MUSA frontends are future extensions. Finish and validate the CUDA path first.

## Non-goals

- Not a CUDA binary emulator.
- Not a full-GPU simulator in version 1: one block, one SM.
- Not cycle-accurate or validated to hardware precision.
- No tensor cores, TMA/WGMMA, asynchronous copy, or distributed shared memory.
- No power, thermal, or area modeling.
- No claim that a one-block experiment represents full-GPU throughput.

## Vocabulary

- **Compute unit (CU)**: for version 1, one NVIDIA SM.
- **Warp**: 32 threads on the current CUDA target. Warp size is still a configuration parameter.
- **Block**: a CUDA thread block. One block maps to one SM.
- **Trace**: the dynamic sequence of warp instructions produced by executing a kernel for a given launch configuration.
- **Profile**: a YAML description of one SM's timing and resources.

## Architecture

```
PTX ------------------> common warp IR ----> timing core ----> statistics
                              ^
                         YAML profile
```

### Frontend

- Start with PTX. SASS can come later if fidelity demands it.
- A frontend does not need to execute the whole ISA. It needs to produce enough dynamic instructions to model the kernel under study.
- Future AMD/HIP and MTT/MUSA frontends are out of scope until the CUDA path is working.

### Common IR

See `IR.md` for the formal version 1 grammar and `IRs/reduction.simt-sim` for a worked example. `SIMT-IR` is static and per-thread; the interpreter executes it for a launch and machine profile to produce the dynamic warp trace consumed by the timing core.

The IR is semantic, not NVIDIA-opcode-specific. One record per dynamic warp instruction in the trace:

```
warp_id, pc, op_class, dst_regs[], src_regs[],
mem_space, cache_policy, address_or_expr, access_width,
active_mask, is_barrier, is_branch
```

`cache_policy` is `default`, `ca`, `cg`, `cs`, or `nc` for global loads. A plain load is `default`; `__ldg()` / `ld.global.nc` is `nc`.

`op_class` is a small set such as:

```
FP32_FMA, FP32_ADD, INT_ADD, INT_MUL, SFU, DP_FMA,
LD_SHARED, ST_SHARED, LD_GLOBAL, ST_GLOBAL,
LD_LOCAL, ST_LOCAL, LD_CONSTANT, ST_CONSTANT,
SHFL, BAR, BRANCH, NOP
```

Important: the IR must be a **dynamic trace**, not a static instruction list. If the input is static PTX, either interpret it or annotate loop trip counts and generate the trace. Counting each static instruction once is wrong for every loop.

The IR also needs addresses, or affine address expressions that the frontend resolves per thread/warp. Without addresses, "memory transactions" and "cache hits" are guesses.

## Timing core

State:

- Per warp: next PC, register scoreboard (ready cycle per register), active mask, outstanding memory operations.
- Per scheduler: ready-warp list and policy (round-robin first; GTO optional).
- Per functional unit: busy-until cycle and initiation interval.
- Per cache/memory level: simple set-associative model or fixed hit rate in v1.
- Barrier state: arrival cycle per warp; release at the maximum arrival.

Cycle loop:

1. Retire completed instructions and update the scoreboard.
2. Add warps with ready operands to each scheduler's ready list.
3. Each scheduler selects one ready warp and issues at most one instruction.
4. Occupy the required pipeline for its initiation interval; schedule the result at `issue + latency`.
5. Enqueue loads/stores with a memory-space latency and an outstanding-request cap.
6. At a barrier, hold all warps until every warp arrives; advance to the maximum arrival cycle.
7. Tick and repeat until all warps exit.

Do not model a cache before the trace has addresses. Do not model occupancy before the YAML has `max_warps_per_cu` and resource limits.

## YAML profile

`CONFIG.md` is the authoritative schema; `Configs/Sample.yaml` is a complete example. The v1 profile has `schema_version`, `name`, `clock_hz`, `compute_unit`, `shared_memory`, `caches`, `cache_paths`, `memory`, and `ops`. Kernel launch data (`block_threads`, `grid_blocks`, `registers_per_thread`, `shared_bytes_per_block`) belongs in the trace header, not in the machine profile.

`null` means "not yet calibrated; do not invent a number." A profile is valid for simulation only after the nulls that matter have been measured or explicitly assumed.

Cache paths are explicit. Do not assume every global load visits L1: on Kepler/Maxwell-era NVIDIA parts, plain global loads bypass L1 and go to L2, while `__ldg()` uses the read-only/texture path. The profile chooses.

## MVP and implementation order

The timing core is kernel-agnostic. The first validation program is a sum reduction, but the IR and simulator must also handle other simple SIMT programs without reduction-specific assumptions.

Planned v1 test programs:

- vector add / SAXPY
- sum reduction
- prefix sum / scan
- 2D stencil
- matrix-vector multiply

Implementation order:

1. **Start with the reduction phase model** as a sanity check. Estimate load bytes, outstanding-request cap, per-thread FMA count, warp-reduce steps, shared-memory reduce, barrier cost, and store. Compare against measured NVIDIA times.
2. **Trace core only if the phase model misses.** A hand-written trace generator for one kernel is enough to start; no compiler frontend is needed for v1.
3. **Generalize through the trace format.** Every test program should use the same dynamic warp trace and common IR. If a program needs a special case in the timing core, the IR is probably missing a field.
4. **Add a real frontend later** (PTX first) when moving beyond hand-written traces.

## Outputs

- cycles and elapsed time (`cycles / clock_hz`)
- instructions retired, IPC, CPI
- active warps, active threads, occupancy
- memory transactions by space (global/shared/local/constant)
- coalescing efficiency, cache hits/misses, bytes moved
- stall breakdown: dependency, issue contention, memory, barrier, branch

Always report both warps and threads, not only a percentage.

## Critical rules

1. **Warp size is a YAML parameter.** The current CUDA target is 32 threads; do not hardcode it in the timing core.
2. **Require a dynamic trace.** Static instruction counts are not a simulation.
3. **Require addresses for memory statistics.** Opcode-only traces cannot produce credible transaction or cache numbers.
4. **Count bytes and transactions per warp instruction.** A 32-thread warp loading contiguous floats touches 128 B; larger warps scale accordingly.
5. **One block is one SM.** Do not generalize to full-GPU throughput without a multi-SM model or a measured full-grid run.
6. **Use GPGPU-Sim/Accel-Sim as references, not as the codebase.** They are NVIDIA-oriented and useful for architecture ideas and cross-checks.
7. **Do not invent latencies.** Leave them null until measured. A wrong number is worse than an explicit assumption.
8. **Measure the effective clock under load.** Nominal clock is not guaranteed during a long kernel.
9. **Do not claim full-GPU accuracy.** One-block results are per-SM behavior.

## Calibration

Start with `cudaGetDeviceProperties`:

```
warpSize, multiProcessorCount, clockRate, memoryClockRate,
memoryBusWidth, sharedMemPerMultiprocessor, sharedMemPerBlock,
regsPerMultiprocessor, maxThreadsPerMultiProcessor, l2CacheSize,
maxThreadsPerBlock
```

Then measure:

- FP32 FMA dependent-chain latency and independent-chain throughput.
- INT32, SFU, and DP latency/throughput.
- Shared-memory latency and bank-conflict penalties for strides 1, 2, 4, 32, 64.
- Global-memory latency for L1/L2/DRAM working sets via pointer chasing.
- Copy/triad bandwidth.
- Barrier cost with 1, 2, 4, and 8 warps.
- Issue rate versus resident warps (this reveals the real scheduler count).

Validate each test program at its relevant block sizes against measured NVIDIA times; start with the reduction at 128/256/512/1024 threads. A realistic target for a calibrated simple model is tens of percent error, not a few percent. If the phase model explains the block-size scaling, stop; add complexity only where a measured mismatch demands it.

## Reference map

- `References/2009_Hong.pdf` — analytical phase model; start here.
- `References/2014_Huang.pdf` — interval analysis and CPI stack; blueprint for the trace core.
- `References/2009_Bakhoda.pdf`, `References/2020_Khairy.pdf`, `References/2017_Gong.pdf` — complete simulator architecture and frontend/timing separation; use as references, not codebases.
- `References/2021_Villa.pdf` — speed-versus-fidelity discipline; add fidelity only on demand.
- `References/2018_Jia.pdf` — microbenchmark methodology and latency/throughput table structure.
- `References/2010_Collange.pdf`, `References/2014_Malhotra.pdf` — functional and trace-driven alternatives.
- `References/2026_Yu.pdf` — modern feature roadmap; out of scope for v1.

See `REFERENCES.md` for abstracts and per-paper notes.

## Current state

`References/`, `REFERENCES.md`, `CONFIG.md`, `IR.md`, `IRs/`, `Configs/`, `Runtime/simt_runtime.h`, and `SIMTIFY.md` exist. There is no simulator implementation yet. The next concrete artifact is the `SIMT-IR` interpreter and the first test programs, starting with `IRs/reduction.simt-sim`.

## Open questions

- Actual scheduler count and issue width per SM on the target GPU.
- Actual max warps and max blocks per SM.
- Actual shared-memory, L1/L2 latencies, line sizes, and associativity.
- Which cache paths apply to the target GPU's legacy or modern global loads.
- Whether clock throttling matters for long-running kernels.

Measure these before encoding them as facts.

## Future extensions

AMD/HIP and MTT/MUSA support is deferred until the CUDA version is finished and validated. Do not add vendor-specific sections or profiles before then.
