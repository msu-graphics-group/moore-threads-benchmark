*Prepared by `Hermes/DeepSeek-v4.1-Flash`*

# References for SIMT-Sim

The `References/` folder collects the papers that most directly inform a small, parameterized SIMT timing simulator for CUDA: a common warp-level IR, a YAML machine description, one compute unit, and cycle/latency/cache/occupancy statistics. Other architectures are future extensions.

To download or refresh the PDFs: `./References/download.sh` (use `--force` to re-download existing files).

## Reading order

1. **2009_Hong.pdf** — the simplest first-cut analytical model.
2. **2014_Huang.pdf** — the trace/interval model and CPI-stack blueprint.
3. **2017_Gong.pdf** and **2020_Khairy.pdf** — how to split frontend, functional execution, and timing.
4. **2009_Bakhoda.pdf** — a checklist of what a complete GPU simulator models.
5. **2021_Villa.pdf** — the argument for speed and fidelity-on-demand.
6. **2018_Jia.pdf** — how to calibrate the YAML with microbenchmarks.
7. **2010_Collange.pdf**, **2014_Malhotra.pdf**, **2026_Yu.pdf** — alternative frontends, simpler simulators, and the modern roadmap.
8. **Perf-IR** (link-only, below) — prior art for a portable GPU performance IR.

## Index

| File | Paper | Venue | Role in SIMT-Sim |
|---|---|---|---|
| `2009_Bakhoda.pdf` | Analyzing CUDA Workloads Using a Detailed GPU Simulator | ISPASS 2009 | Complete execution-driven GPU simulator; reference architecture |
| `2009_Hong.pdf` | An Analytical Model for a GPU Architecture with Memory-level and Thread-level Parallelism Awareness | ISCA 2009 | First-cut analytical model |
| `2010_Collange.pdf` | Barra: A Parallel Functional Simulator for GPGPU | MASCOTS 2010 | Functional frontend without timing |
| `2014_Huang.pdf` | GPUMech: GPU Performance Modeling Technique based on Interval Analysis | MICRO 2014 | Trace-driven interval model and CPI stack |
| `2014_Malhotra.pdf` | GpuTejas: A Parallel Simulator for GPU Architectures | HiPC 2014 | Fast, simple trace-driven simulator |
| `2017_Gong.pdf` | Multi2Sim Kepler: A Detailed Architectural GPU Simulator | ISPASS 2017 | Disassembler + emulator + timing simulator split |
| `2018_Jia.pdf` | Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking | arXiv 2018 | Calibration methodology and latency/throughput tables |
| `2020_Khairy.pdf` | Accel-Sim: An Extensible Simulation Framework for Validated GPU Modeling | ISCA 2020 | Validated frontend/model/validation architecture |
| `2021_Villa.pdf` | Need for Speed: Experiences Building a Trustworthy System-Level GPU Simulator | HPCA 2021 | Speed-versus-fidelity design philosophy |
| `2026_Yu.pdf` | FlashGPU-sim: Enabling GPU Modeling for Modern Architectures and AI Workloads | MICRO 2026 | Modern frontend and feature roadmap |
| — (link only) | Perf-IR: A Portable Intermediate Representation for Cross-Platform GPU Performance Prediction | MICRO 2026 | Portable performance-IR prior art; analytical, not a timing trace |

## Paper notes

### 2009_Bakhoda.pdf — GPGPU-Sim

**Paper.** Ali Bakhoda, George L. Yuan, Wilson W. L. Fung, Henry Wong, Tor M. Aamodt. "Analyzing CUDA Workloads Using a Detailed GPU Simulator." ISPASS 2009.

**Abstract/highlight.** GPGPU-Sim is an execution-driven, cycle-level simulator that runs NVIDIA PTX and models a multi-SM GPU with warp scheduling, caches, interconnect, memory controllers, and memory-request coalescing. The paper characterizes twelve CUDA applications and explores design choices in interconnect topology, caching, memory control, workload distribution, and coalescing. Two observations are relevant to SIMT-Sim: interconnect bisection bandwidth can matter more than latency, and running fewer concurrent threads can sometimes improve performance by reducing memory-system contention.

**For SIMT-Sim.**
- Use it as a checklist of effects a “complete” simulator eventually models: warp scheduling, scoreboards, coalescing, cache hierarchy, memory queues.
- Its PTX frontend is the conceptual ancestor of a common IR, but the implementation is NVIDIA-specific and not a generic frontend.
- Do not fork it. Use it only for the NVIDIA side or as a cross-check.
- The paper's “fewer threads can be faster” result is a warning against assuming occupancy is always good.

Source: https://people.ece.ubc.ca/aamodt/publications/papers/gpgpusim.ispass09.pdf

### 2009_Hong.pdf — Analytical GPU model

**Paper.** Sunpyo Hong, Hyesoon Kim. "An Analytical Model for a GPU Architecture with Memory-level and Thread-level Parallelism Awareness." ISCA 2009.

**Abstract/highlight.** The paper estimates execution time from memory warp parallelism (MWP) and thread-level parallelism. It computes the number of parallel memory requests from the number of running threads and available memory bandwidth, then estimates memory-request cost and overall execution time. The model reports 5.4% geometric-mean absolute error on microbenchmarks and 13.3% on CUDA applications.

**For SIMT-Sim.**
- The best starting point for a reduction phase model: estimate outstanding requests per SM, memory service time, and issue time before writing a cycle loop.
- Its machine-parameterized structure matches the YAML approach: bandwidth, latency, threads, and request concurrency are explicit inputs.
- It does not model detailed cache behavior or per-instruction scheduling, so it is phase 1, not the final simulator.
- The “memory warp parallelism” idea maps directly to a cap on outstanding memory requests per warp/SM in SIMT-Sim.

Source: https://faculty.cc.gatech.edu/~hyesoon/hong_isca09.pdf

### 2010_Collange.pdf — Barra

**Paper.** Caroline Collange, David Defour, David Parello, Marc Daumas. "Barra: A Parallel Functional Simulator for GPGPU." MASCOTS 2010. The local PDF is the HAL preprint.

**Abstract/highlight.** Barra is a functional simulator of the NVIDIA Tesla native instruction set. It accepts unmodified CUDA executables, runs them through a simulated driver and functional GPU model, and produces detailed execution statistics. It is parallelized and reports simulation time comparable to CUDA emulation mode. It does not provide cycle-level timing.

**For SIMT-Sim.**
- Shows that functional execution and timing can be cleanly separated: Barra produces the execution, SIMT-Sim would consume the trace and add timing.
- Its CUDA executable loader and per-thread interpretation are useful design references for a frontend.
- It is Tesla-era and NVIDIA-specific; useful only as a CUDA-side reference.
- The absence of a timing model is the gap SIMT-Sim fills.

Source: https://hal.science/hal-00359342

### 2014_Huang.pdf — GPUMech

**Paper.** Jen-Cheng Huang, Joo Hwan Lee, Hyesoon Kim, Hsien-Hsin S. Lee. "GPUMech: GPU Performance Modeling Technique based on Interval Analysis." MICRO 2014.

**Abstract/highlight.** GPUMech uses interval analysis: it walks an instruction trace, uses a functional cache simulator to identify stall events, and models multithreading and resource contention. It reports 13.2% average error for round-robin scheduling and 14.0% for greedy-then-oldest, while running 97x faster than a detailed timing simulator. It also produces CPI stacks that show where cycles are lost.

**For SIMT-Sim.**
- The closest blueprint for a trace-driven core that is faster than a full cycle simulator.
- Borrow the interval/stall accounting and CPI-stack output; do not port the NVIDIA-specific implementation.
- Its cache simulator is separate from the timing model, which is the same separation SIMT-Sim wants.
- The 97x speedup is a useful target for a laptop-scale simulator.

Source: https://hsienhsinlee.github.io/MARS/pub/micro14.pdf

### 2014_Malhotra.pdf — GpuTejas

**Paper.** Geetika Malhotra, Seep Goel, Smruti R. Sarangi. "GpuTejas: A Parallel Simulator for GPU Architectures." HiPC 2014.

**Abstract/highlight.** GpuTejas is a Java-based, trace-driven GPGPU simulator. It uses an instrumented Ocelot frontend to execute CUDA and generate traces, then runs a parallel timing model. The authors report a 17.33x speedup with 64 threads over sequential execution and a 429x speedup over GPGPU-Sim, with error below 7.67% against an NVIDIA Tesla M2070.

**For SIMT-Sim.**
- Demonstrates that a simple trace generator plus a timing model can be fast and accurate enough for architecture exploration.
- Its partitioning/scheduling ideas are relevant only if SIMT-Sim later simulates many blocks in parallel.
- The model is NVIDIA 32-thread-warp oriented; other warp widths require a different configuration and warp model.
- Good example of keeping the timing core separate from the CUDA/PTX frontend.

Source: https://srsarangi.github.io/files/papers/gputejas.pdf

### 2017_Gong.pdf — Multi2Sim Kepler

**Paper.** Xun Gong, Rafael Ubal, David Kaeli. "Multi2Sim Kepler: A Detailed Architectural GPU Simulator." ISPASS 2017. **The local PDF is the ISPASS slide deck, not the 10-page paper; the IEEE paper is paywalled.**

**Abstract/highlight.** Multi2Sim Kepler adds NVIDIA Kepler SASS support to Multi2Sim: a disassembler that extracts SASS from a CUDA binary, a functional emulator that reproduces program behavior, and a detailed timing simulator that models SMs, warp schedulers, execution units, instruction pipelines, caches, and occupancy. The authors argue that PTX execution differs substantially from SASS execution because SASS has limited registers and stricter scheduling, so SASS is closer to real hardware.

**For SIMT-Sim.**
- The clearest three-stage architecture: frontend/disassembler, functional execution, timing model.
- Its timing model is the closest structural match to SIMT-Sim: per-SM resources, warp pools, per-pipeline timing, cache/occupancy stats.
- The PTX-versus-SASS argument supports using an ISA-level trace when accuracy matters.
- Kepler-era and 32-thread-warp oriented.

Source: https://ispass.org/ispass2017/slides/gong_multi2sim.pdf

### 2018_Jia.pdf — Volta microbenchmarking

**Paper.** Zhe Jia, Marco Maggioni, Benjamin Staiger, Daniele P. Scarpazza. "Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking." arXiv:1804.06826, 2018.

**Abstract/highlight.** A 66-page technical report that reverse-engineers Volta using microbenchmarks and instruction-set disassembly. It covers instruction encoding and control information, the scheduler, the memory hierarchy (L1, L2, instruction caches, constant memory, register banks, shared memory, global memory, TLBs), and a dedicated chapter on instruction latency and throughput, including atomics, tensor cores, and floating-point performance.

**For SIMT-Sim.**
- The best template for a target-GPU calibration suite: same categories, different numbers.
- Section 4 is exactly the kind of latency/throughput table SIMT-Sim needs in YAML.
- Use the methodology, not the Volta values; they do not transfer to another GPU.
- The cache/TLB/scheduler sections suggest which YAML fields to expose even if the first model only uses a subset.

Source: https://arxiv.org/abs/1804.06826

### 2020_Khairy.pdf — Accel-Sim

**Paper.** Mahmoud Khairy, Zhesheng Shen, Tor M. Aamodt, Timothy G. Rogers. "Accel-Sim: An Extensible Simulation Framework for Validated GPU Modeling." ISCA 2020.

**Abstract/highlight.** Accel-Sim separates a trace-driven SASS frontend from a flexible performance model, updates GPGPU-Sim's model, and adds infrastructure for validation and correlation. It reduces cycle error by 79 percentage points across 80 workloads and 1,945 kernel instances, and simulates 60 DeepBench workloads (11,440 kernel instances) that have no virtual-ISA implementation. The framework is validated counter-by-counter against contemporary GPUs.

**For SIMT-Sim.**
- Strong evidence for the “frontend + flexible timing model + validation” architecture.
- Its tracer/frontend separation is the same pattern SIMT-Sim needs for PTX and later frontends.
- The tuner/correlation methodology is a model for calibrating YAML against hardware.
- NVIDIA-specific and SASS-driven; do not fork it.

Source: https://people.ece.ubc.ca/aamodt/publications/papers/accelsim.isca2020.pdf

### 2021_Villa.pdf — NVArchSim

**Paper.** Oreste Villa, Daniel Lustig, Zi Yan, Evgeny Bolotin, Yaosheng Fu, Niladrish Chatterjee, Nan Jiang, David Nellans. "Need for Speed: Experiences Building a Trustworthy System-Level GPU Simulator." HPCA 2021, Industry Track.

**Abstract/highlight.** A retrospective on NVArchSim (NVAS), NVIDIA's internal system-level GPU simulator. The central argument is that overly precise or overly slow models hurt architect productivity. NVAS adds component fidelity only when needed, and is reported to run orders of magnitude faster than most public GPU simulators while retaining useful accuracy. It is used to trace and evaluate hundreds of HPC and ML workloads on single- and multi-GPU systems.

**For SIMT-Sim.**
- The strongest justification for the “simple enough” philosophy: model the bottleneck, not every transistor.
- Suggests a staged fidelity plan: start with a phase model, add trace only when a measured mismatch demands it.
- It is internal and not a public tool; use it as a design argument, not a dependency.
- Its system-level focus is broader than one SM, but the fidelity discipline is directly applicable.

Source: https://d1qx31qr3h6wln.cloudfront.net/publications/HPCA_2021_NVArchSim.pdf

### 2026_Yu.pdf — FlashGPU-sim

**Paper.** Siying Yu, Yixun Hong, Guozhi Qiu, Jingci Liu, Feng Gu, Chenbo Geng, Zhengrong Wang, Chen Zhang, Bei Yu. "FlashGPU-sim: Enabling GPU Modeling for Modern Architectures and AI Workloads." MICRO 2026; arXiv:2609.15311.

**Abstract/highlight.** FlashGPU-sim is an open-source, execution-driven, cycle-accurate simulator for modern AI workloads. It models asynchronous data movement, fine-grained synchronization, tensor-core execution, and distributed shared memory, and includes a Triton extraction frontend. Across 131 workload configurations on RTX 5090, H100, and B200 it reports 5.24% cycle-level MAPE; multithreaded simulation reaches 7.86x speedup with 16 host threads.

**For SIMT-Sim.**
- A modern blueprint for frontend extraction and multithreaded simulation.
- Shows what SIMT-Sim deliberately omits in version 1: tensor cores, asynchronous copy, fine-grained synchronization, distributed shared memory.
- Use it as a roadmap if the project grows beyond simple SIMT kernels.
- Overkill for one SM and one block; its value here is architectural, not as a dependency.

Source: https://arxiv.org/abs/2609.15311

### Perf-IR — portable performance IR (MICRO 2026, link only)

**Paper.** Jiyu Luo, Ruike Liu, Jingwei Sun, Guangzhong Sun. "Perf-IR: A Portable Intermediate Representation for Cross-Platform GPU Performance Prediction." MICRO 2026, pp. 1054–1068.

**Abstract/highlight.** Perf-IR decouples a GPU kernel's intrinsic behavior from the target hardware. A kernel is represented as a coefficient vector over a small set of hardware-agnostic computation and memory primitives; each hardware platform is characterized once by profiling those primitives. Prediction is then a dot product between the kernel signature and the hardware performance vector. The paper reports average error around 10% across distinct GPU architectures and extends the kernel-level model to applications with a DAG-based framework.

**For SIMT-Sim.**
- Closest existing work in spirit: a portable performance IR that separates kernel behavior from machine characteristics.
- Perf-IR is an analytical performance signature, not an executable per-thread IR and not a dynamic warp trace.
- Its primitive decomposition is useful as a cross-check on whether SIMT-IR's op classes are too low-level or too vendor-specific.
- SIMT-Sim still needs the instruction-level trace for cache, coalescing, occupancy, and stall estimates.

**Source:** https://xuanway.github.io/paperhub/MICRO/2026/Session-3B/perf-ir-a-portable-intermediate-representation-for-cross-platform-gpu-performance-prediction/ (no public PDF or artifact was found; this is a link-only entry).

## What is not in this folder

- **Perf-IR has no public PDF in the folder.** It is included as a link-only entry above.
- **The Multi2Sim Kepler paper PDF is paywalled.** The ISPASS 2017 slide deck is included as `2017_Gong.pdf`; it contains the architectural and evaluation details needed for SIMT-Sim.
- **No tensor-core or TMA modeling papers are included.** They are outside the one-SM SIMT scope; FlashGPU-sim is the pointer to that literature.

## File naming and provenance

- Files use `Year_FirstAuthor.pdf`.
- `2010_Collange.pdf` is the HAL preprint of the MASCOTS 2010 paper.
- `2017_Gong.pdf` is the ISPASS 2017 slide deck, not the paper.
- `2021_Villa.pdf` is the HPCA 2021 manuscript.
- `2026_Yu.pdf` is the arXiv version of the MICRO 2026 paper.
- All PDFs were checked to open and match the expected title/first author.
