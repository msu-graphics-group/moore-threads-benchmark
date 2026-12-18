*Prepared by `Hermes/DeepSeek-v4.1-Flash`*

# `simtify` — CUDA-to-SIMT-Sim adapter

`simtify` is a deliberately small source-to-source tool that adapts a simple CUDA program to the SIMT-Sim runtime. It is not a CUDA compiler and does not aim to support arbitrary CUDA C++. It should succeed on a clearly defined subset and fail loudly on everything else.

The comparison workflow is:

```text
prog.cu
  ├─ hipify  → prog.hip.cpp  → hipcc → AMD GPU
  ├─ musify  → prog.mu       → mcc   → MTT GPU
  └─ simtify → prog.simt.cpp + kernels/*.simt-sim → g++ -lsimt → SIMT-Sim
```

## What it does

`simtify` has two jobs:

1. **Rewrite the host program.**
   Replace CUDA runtime calls with SIMT-Sim runtime calls:
   - `cudaMalloc` → `simtMalloc`
   - `cudaFree` → `simtFree`
   - `cudaMemcpy` → `simtMemcpy`
   - `cudaMemset` → `simtMemset`
   - `cudaDeviceSynchronize` → `simtDeviceSynchronize`
   - `#include <cuda_runtime.h>` → `#include "simt_runtime.h"`
   - `kernel<<<grid, block>>>(args...)` → `simtLaunchKernel(...)`

   It inserts `simtInitFromEnv("SIMT_PROFILE")` at startup by default, so the user can select a profile without regenerating the program.

2. **Translate kernels to SIMT-IR.**
   Compile the original kernel with `nvcc -ptx`, then lower the supported PTX subset to `SIMT-IR`. Unsupported PTX instructions cause a clear failure.

## Output

```text
prog.simt.cpp
prog_simt/kernels/
  reduce_sum.simt-sim
  vector_add.simt-sim
prog_simt/kernels.h
```

The host is compiled as C++17 against the runtime:

```text
g++ -std=c++17 prog.simt.cpp -Iinclude -Lbuild -lsimt -o prog_simt
```

Run with:

```text
SIMT_PROFILE=Configs/GeForce2080Ti.yaml ./prog_simt
```

Statistics are appended to `simt_stats.log` by default; `SIMT_STATS_FILE` overrides the path. `simtify` does not insert `simtPrintStats()`.

## Supported subset

Version 0.1 should accept only:

- one `.cu` file with `main` and simple `__global__` kernels;
- scalar and pointer kernel arguments;
- `cudaMalloc`, `cudaFree`, `cudaMemcpy`, `cudaMemset`, `cudaDeviceSynchronize`, `cudaGetLastError`;
- `dim3` or integer grid/block dimensions;
- one-block launches (`grid == 1`);
- static shared memory, `__syncthreads`, and `__shfl_*_sync`;
- basic arithmetic and control flow;
- `__ldg` and `const __restrict__` cache policies.

## Fail-fast rule

If `simtify` sees an unsupported API call, an unhandled `<<<...>>>` form, an unsupported PTX instruction, or a kernel pattern it cannot safely translate, it exits non-zero and reports the source location. It must never silently produce a program with different semantics.

Streams, events, managed memory, textures, atomics, dynamic parallelism, dynamic shared memory, and complex C++ kernel constructs are outside version 0.1.
