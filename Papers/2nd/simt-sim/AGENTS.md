*Prepared by `Hermes/DeepSeek-v4.1-Flash`*

# AGENTS.md — SIMT-Sim

## What this project is

SIMT-Sim is a small, parameterized, trace-driven timing simulator for **one SIMT compute unit**. It takes a kernel's dynamic warp trace and a YAML machine description, then estimates cycles, elapsed time, memory transactions, cache behavior, occupancy, and stall breakdown.

Its purpose is comparative, not predictive perfection. The first target is a sum reduction on:

- NVIDIA CUDA (SM, 32-thread warps),
- AMD HIP (CU/WGP, 64- or 32-thread wavefronts),
- Moore Threads MUSA (MP, 128-thread warps on MP21/S80).

The same timing core should run all three; only the frontend and YAML profile change.

## Non-goals

- Not a MUSA/CUDA/ROCm binary emulator.
- Not a full-GPU simulator in version 1: one block, one compute unit.
- Not cycle-accurate or validated to hardware precision.
- No tensor cores, TMA/WGMMA, asynchronous copy, or distributed shared memory.
- No power, thermal, or area modeling.
- No claim that a one-block experiment represents full-GPU throughput.

## Vocabulary

- **Compute unit (CU)**: vendor-neutral name for NVIDIA SM, AMD CU/WGP, MTT MP.
- **Warp / wavefront**: the SIMT execution group. NVIDIA 32 threads; AMD 64 (GCN) or 32 (RDNA); MTT MP21 128 threads.
- **Block**: a CUDA/HIP/MUSA thread block. One block maps to one CU.
- **Trace**: the dynamic sequence of warp instructions produced by executing a kernel for a given launch configuration.
- **Profile**: a YAML description of one machine's timing and resources.

## Architecture

```
PTX ------------------\
MUSA LLVM IR/asm ------> common warp IR ----> timing core ----> statistics
AMDGPU LLVM IR/ISA ---/
                              ^
                         YAML profile
```

### Frontends

- **NVIDIA**: start with PTX. SASS can come later if fidelity demands it.
- **MTT**: use `mcc -emit-llvm` or `mcc --save-temps` and lower the device IR, or parse the emitted MTGPU assembly. Do not try to write a MUSA ISA emulator first.
- **AMD**: use AMDGPU LLVM IR or ISA as the frontend.

A frontend does not need to execute the whole ISA. It needs to produce enough dynamic instructions to model the kernel under study.

### Common IR

The IR should be semantic, not vendor-specific. One record per dynamic warp instruction:

```
warp_id, pc, op_class, dst_regs[], src_regs[],
mem_space, address_or_expr, access_width,
active_mask, is_barrier, is_branch
```

`op_class` should be a small set such as:

```
FP32_FMA, FP32_ADD, INT_ADD, INT_MUL,
LD_SHARED, ST_SHARED, LD_GLOBAL, ST_GLOBAL,
SHFL, BAR, BRANCH, NOP
```

Important: the IR must be a **dynamic trace**, not a static instruction list. If the input is static PTX or LLVM IR, either interpret it or annotate loop trip counts and generate the trace. Counting each static instruction once is wrong for every loop.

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

Do not model a cache before the trace has addresses. Do not model occupancy before the YAML has `max_warps` and resource limits.

## YAML profile

Minimum fields:

```yaml
compute_unit:
  name: mtt_s80
  clock_hz: 1.8e9
  warp_size: 128
  schedulers: null          # measure
  lanes_per_scheduler: null # measure
  max_warps: null           # measure
  max_threads: 1024
  registers_per_unit: null

shared_memory:
  size_kb: 28
  banks: 32
  bank_width_bytes: 4

caches:
  - {name: L0, scope: unit, size_kb: 0.5, latency: null}
  - {name: L1, scope: pair, size_kb: 24, latency: null}
  - {name: L2, scope: quad, size_kb: 512, latency: null}

memory:
  global_latency: null
  bandwidth_gbps: 448
  transaction_bytes: 32

ops:
  FP32_FMA: {latency: null, initiation: 1}
  LD_SHARED: {latency: null, initiation: null}
  LD_GLOBAL: {latency: null, initiation: null}
  SHFL: {latency: null, initiation: null}
  BAR: {latency: null}
```

`null` means "not yet calibrated; do not invent a number." A profile is valid for simulation only after the nulls that matter have been measured or explicitly assumed.

For MTT S80/MP21, the vendor documentation gives:

- 32 MPs; one block occupies one MP.
- Warp size 128.
- 128 FP32, 32 INT, 32 SFU, 2 DP units per MP.
- 28 KB shared memory per MP.
- 0.5 KB L0 per MP; 24 KB L1 per MPX (2 MPs); 512 KB L2 per MPC (4 MPs), 4 MB total.
- 1.8 GHz nominal; 16 GB GDDR6, 448 GB/s.

Verify these with `musaGetDeviceProperties` and microbenchmarks. The docs and the runtime can disagree; the runtime wins.

## MVP and implementation order

Target kernel: sum reduction, one block, 128/256/512/1024 threads.

1. **Phase model first.** Estimate load bytes, outstanding-request cap, per-thread FMA count, warp-reduce steps, shared-memory reduce, barrier cost, and store. Compare against measured MTT and NVIDIA times.
2. **Trace core only if the phase model misses.** A hand-written trace generator for the reduction is enough; no compiler frontend is needed for v1.
3. **Add a real frontend later** (PTX/MUSA LLVM IR/AMDGPU IR) when moving beyond reduction-style kernels.



## Outputs

- cycles and elapsed time (`cycles / clock_hz`)
- instructions retired, IPC, CPI
- active warps, active threads, occupancy
- memory transactions by space (global/shared/local/constant)
- coalescing efficiency, cache hits/misses, bytes moved
- stall breakdown: dependency, issue contention, memory, barrier, branch

Always report both warps and threads. Two active warps on MTT and eight active warps on NVIDIA are not equivalent, even if both are the same fraction of their machine's maximum: warp widths and scheduler counts differ.

## Critical rules

1. **Never hardcode warp size 32.** It is a YAML parameter. MTT MP21 is 128; NVIDIA is 32; AMD is 64 or 32.
2. **Require a dynamic trace.** Static instruction counts are not a simulation.
3. **Require addresses for memory statistics.** Opcode-only traces cannot produce credible transaction or cache numbers.
4. **Count bytes and transactions per warp instruction.** A 128-thread MTT warp loading contiguous floats touches 512 B; a 32-thread NVIDIA warp touches 128 B.
5. **One block is one CU.** Do not generalize to full-GPU throughput without a multi-CU model or a measured full-grid run.
6. **Do not fork GPGPU-Sim/Accel-Sim for MUSA.** They are NVIDIA 32-thread-warp models. Use them as references or for the NVIDIA side.
7. **Do not claim MUSA emulation.** SIMT-Sim models timing; it does not execute MUSA binaries.
8. **Do not invent latencies.** Leave them null until measured. A wrong number is worse than an explicit assumption.
9. **MUSA compiler is Linux-only.** `mcc` is the frontend; `--offload-arch=mp_21` targets the S80. WSL may not expose the MTT GPU.
10. **MUSA docs contain 32-lane examples.** Query `warpSize` and test shuffle width/mask behavior before trusting a warp-reduction example.

## Calibration

Start with `musaGetDeviceProperties`:

```
warpSize, multiProcessorCount, clockRate, memoryClockRate,
memoryBusWidth, sharedMemPerMultiprocessor, sharedMemPerBlock,
regsPerMultiprocessor, maxThreadsPerMultiProcessor, l2CacheSize
```

Then measure:

- FP32 FMA dependent-chain latency and independent-chain throughput.
- INT32, SFU, and DP latency/throughput.
- Shared-memory latency and bank-conflict penalties for strides 1, 2, 4, 32, 64.
- Global-memory latency for L1/L2/DRAM working sets via pointer chasing.
- Copy/triad bandwidth.
- Barrier cost with 1, 2, 4, and 8 warps.
- Issue rate versus resident warps (this reveals the real scheduler count).

Validate on the reduction at 128/256/512/1024 threads against measured MTT and NVIDIA times. A realistic target for a calibrated simple model is tens of percent error, not a few percent. If the phase model explains the block-size scaling, stop; add complexity only where a measured mismatch demands it.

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

Only `References/` and `REFERENCES.md` exist. There is no simulator code yet. The next concrete artifact is the reduction phase model plus the YAML schema, not a full IR frontend.

## Open questions

- Actual scheduler count and issue width per MTT MP.
- Actual max warps and max blocks per MP.
- Actual shared-memory, L0/L1/L2 latencies and associativity.
- MUSA shuffle semantics for 128-thread warps.
- Whether a 128-thread warp is one scheduler instruction or four 32-lane phases.
- Whether P50/P99 clock throttling matters for long reductions.

Measure these before encoding them as facts.
