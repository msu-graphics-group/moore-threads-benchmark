*Translated from Russian by `GPT-6.3-Astra`*
# Synthetic benchmarks for estimating the peak achievable performance of Moore Threads S80 and S70 accelerators

Gang Yu, M.A. Krivov  
Lomonosov Moscow State University

The paper presents preliminary results of the development of a test suite for comprehensive performance measurements of the MTT S80 and S70 graphics accelerators from the Chinese company Moore Threads. The main goal is to achieve near-peak performance, so the tests under consideration are not aimed at solving any applied problems, but do allow us to assess the maturity of the compiler, the drivers and the accompanying MUSA ecosystem. The test suite is divided into several categories covering integer operations, floating-point computations, atomic operations, trigonometric functions, as well as work with different levels of the memory hierarchy. Since MUSA has a high degree of compatibility with CUDA, exactly the same tests were independently carried out for the NVIDIA GeForce 1080 Ti, GeForce 2080 Ti and GeForce 3090 accelerators. The source code of the tests developed is available in the project repository <https://github.com/msu-graphics-group/moore-threads-benchmark>.

*Keywords:* GPGPU, MUSA, CUDA, MTT S80, MTT S70

## 1. Introduction

Computing accelerators from a number of Chinese companies, such as Huawei [1], MetaX, Cambricon, Biren, Lisuan and Iluvatar, are gradually moving from the category of engineering samples to full-fledged hardware solutions used for artificial intelligence tasks and, to a slightly lesser extent, in classical high-performance computing. Due to geopolitical restrictions, the achievements of these companies are practically absent from the peer-reviewed academic literature, being covered exclusively in marketing materials and technical reviews.

Unlike the above-mentioned companies, Moore Threads [2] positions its graphics accelerators as a mass-market product for the consumer and professional segments. As a result, researchers have a real opportunity to purchase these devices and use them as an alternative to solutions from NVIDIA. Our experience shows that at the present stage it is difficult to consider such a transition from CUDA to MUSA advisable, since, due to a number of hardware and software limitations, using these devices is somewhat reminiscent of working with the first CUDA-compatible accelerators from NVIDIA, such as the GeForce 8800 GTX and Tesla C1060 (2007–2009).

On the other hand, one cannot but acknowledge the steady increase in the stability of the MUSA ecosystem, owing to which independent assessments of the applicability of these accelerators to scientific computing are beginning to be of interest in their own right. Our project on the development of synthetic tests is aimed at solving this problem and allows us to assess quantitatively what fraction of peak performance can be achieved in computations simulating applied problems.

## 2. Technical specifications

The accelerators under consideration have completely identical housings and cooling systems, the only difference between them being the auxiliary power connector. The MTT S70 model is limited to one 8-pin PCI-SIG connector (up to 150 watts), while the MTT S80 comes with an adapter for connecting two such cables (up to 300 watts). Certain technical difficulties may arise when installing these accelerators, since they are incompatible with many processors and motherboards. Moreover, the use of the MUSA ecosystem and of the accelerators themselves as computing devices becomes possible if and only if they operate as part of a computer based on an Intel CPU and the Ubuntu 24.04 operating system. In our case, an Intel Core i5-14600K processor and a motherboard with the Intel B760 chipset served as the test system, for which it was additionally necessary to update the UEFI to the latest version and enable the Resizable BAR option.

Determining the exact technical specifications turned out to be a separate problem, since different sources give slightly different information. We assume that different chips were used for the MTT S70 model, which led to the observed discrepancies. Table 1 presents the data that we managed to obtain and summarize using the musaInfo utility. For comparison, it also contains the specifications of similar NVIDIA accelerators.

**Table 1.** Technical specifications of the Moore Threads and NVIDIA accelerators used. Here and below, the abbreviation GF stands for GeForce

|                                             |    MTT S80     |    MTT S70     |   GF 3090    |  GF 2080 Ti  |  GF 1080 Ti  |
| :------------------------------------------ | :------------: | :------------: | :----------: | :----------: | :----------: |
| Number of SIMT cores                        |      4096      |      3584      |    10496     |     4352     |     3584     |
| Base clock frequency, *GHz* (core / memory) |    1.8 / 7     |    1.6 / 7     |  1.4 / 9.75  |   1.35 / 7   |  1.48 / 5.5  |
| Performance, *TFLOPS* (FP32 / FP64)         |  14.7 / 0.12   |  11.5 / 0.09   | 29.3 / 0.46  | 11.75 / 0.37 |  10.6 / 0.3  |
| Memory size and type, *GB*                  |   16 (GDDR6)   |   7 (GDDR6)    | 24 (GDDR6X)  |  11 (GDDR6)  | 11 (GDDR5X)  |
| Memory bandwidth, *GB/s*                    |      448       |      392       |     936      |     616      |     484      |
| Interface                                   |   PCI-E 5.0    |   PCI-E 4.0    |  PCI-E 4.0   |  PCI-E 3.0   |  PCI-E 3.0   |
| Architecture, year of release               | Chunxiao, 2022 | Chunxiao, 2022 | Ampere, 2020 | Turing, 2018 | Pascal, 2017 |

Testing was carried out using the MUSA 4.2.0 and CUDA 13.0 development kits, as well as driver versions 3.1.0 and 580.126.09, respectively. When working with the Moore Threads accelerators, we encountered certain technical difficulties, ranging from conflicts with system libraries to system-wide driver errors after connecting to the computer via ssh. In the latter case, the system could be restored to working order only after logging into the graphical environment, and a remote reboot had no effect. It is logical to expect that these issues will be gradually eliminated in subsequent versions of the driver.

## 3. Methodology

Although the CUDA ecosystem has been developing for almost twenty years, we were unable to find a test suite suitable for our purposes. The conceptually similar and extremely well-known SHOC benchmark [3] is no longer being developed, so the conclusions drawn with its help may turn out to be a consequence of optimization for outdated architectures. The relatively recent CUDAMicroBench test suite [4] is aimed at assessing performance when executing typical computational patterns, such as, for example, multiplying a matrix by a vector, which constitutes higher-level testing. A similar remark can be made about the popular Rodinia package [5]. It must be admitted that there are quite similar studies, such as [6], on low-level testing of NVIDIA accelerator architectures, but we were unable to reproduce these results for the MTT S80 and S70 because the source code is not publicly available.

The test suite we present follows the ideas of SHOC, but with the option of replacing CUDA with MUSA or HIP at compile time. In other respects, the tests perform operations of the same kind repeatedly in exactly the same way, after which the times taken to perform them are sorted, 10% is discarded at each end to exclude possible outliers, and the average value for the remaining 80% is taken as the test result. In cases where the input data can have several configurations, the test is run for each of them, after which the best result is selected. To ensure reproducibility, we also disabled dynamic boosting of the accelerator core and memory clock frequencies. Depending on the nature of the test, its result can be expressed using suitable metrics, such as microseconds, GB/s, TFLOP/s, TIntOp/s or simply op/s.

## 4. Results

This section presents the absolute values of the performance measurements for the MTT S80 and S70 in comparison with three NVIDIA accelerators released in 2017, 2018 and 2020. It is important to emphasize that the source code of the tests and kernels used is identical for their CUDA and MUSA versions.

### 4.1. Overhead

Estimating the cost of a “zero operation”, such as, for example, allocating or copying one byte, allows us to see clearly how mature the ecosystem accompanying the accelerators is. Although for most problems such costs are orders of magnitude smaller than the time taken by the computations themselves, they may turn out to be a separate problem in computations on several accelerators due to the need for small but frequent synchronizations.

**Table 2.** Overhead of calling the corresponding functions for data of minimum size, *microseconds*

|                         | MTT S80 | MTT S70 | GF 3090 | GF 2080 Ti | GF 1080 Ti |
| :---------------------- | :-----: | :-----: | :-----: | :--------: | :--------: |
| cudaEventCreate()       |   0.53  |   0.57  |   0.14  |    0.14    |    0.19    |
| cudaEventRecord()       |  0.017  |  0.017  |  0.0016 |   0.0015   |   0.0013   |
| cudaDeviceSynchronize() |   6.8   |   7.4   |   0.57  |    0.59    |    0.59    |
| cudaMalloc()            |   7.8   |    8    |   14.6  |     6      |     14     |
| cudaMemcpy(), d2d       |   18.9  |   18.9  |   2.3   |    2.2     |    1.8     |
| cudaMemcpy(), h2d       |   18.3  |   18.9  |   3.6   |    3.6     |    3.5     |
| cudaMemcpyAsync(), h2d  |   99.1  |  105.9  |   3.6   |    6.3     |    5.8     |

The measurements given in Table 2 clearly demonstrate that the cost of a “zero operation” on Moore Threads cards is almost always 5–10 times as high. The only exception turned out to be asynchronous copying, which on MTT took even 5–6 times as long as ordinary synchronous copying.

### 4.2. Bandwidth

A more relevant test is the assessment of bandwidth when copying blocks of different sizes. It is worth recalling that all five accelerators were installed in turn in one and the same computer, so the observed differences are not a consequence of any hardware peculiarities of the system itself.

**Table 3.** Bandwidth at different levels of the memory hierarchy, *GB/s*

|                              |   MTT S80   |   MTT S70   |   GF 3090   | GF 2080 Ti |  GF 1080 Ti |
| :--------------------------- | :---------: | :---------: | :---------: | :--------: | :---------: |
| Global, *d2d*                |    197.9    |    171.8    |    419.4    |   267.5    |    177.5    |
| Shared, *read / write*, ×10³ |  1.5 / 1.2  |  1.1 / 0.95 |  8.6 / 8.7  | 6.5 / 6.6  |  6.2 / 6.6  |
| Pageable, *h2d / d2h*        | 25.6 / 26.3 | 19.1 / 23.4 | 17.8 / 13.7 | 12 / 12.9  | 12.1 / 12.9 |
| Pinned, *h2d / d2h*          | 32.8 / 41.7 | 23.7 / 26.1 |  24 / 26.4  | 13 / 13.2  |  13 / 13.2  |
| Managed, *h2d / d2h*         | 32.8 / 41.3 | 23.7 / 26.1 | 19.9 / 13.9 | 12 / 12.9  |  12.1 / 13  |

According to the results in Table 3, the MTT accelerators copy data several times more slowly. Moreover, the lag is observed both in transfers within the chip (shared memory) and in accesses to the GDDR6 memory located on the board (global memory). The differences in bandwidth when exchanging data over the PCI-E interface are explained by support for different versions of the standard: PCI-E 5.0 for the MTT S80, PCI-E 4.0 for the MTT S70 and GeForce 3090, and PCI-E 3.0 for the GeForce 2080 Ti and GeForce 1080 Ti.

### 4.3. Computing power

The number of computational operations performed per second is the most widespread test, which is usually used for direct comparison of different computing systems and architectures. In our case, the kernels were written in such a way that one and the same operation was performed repeatedly by all threads, but the compiler had no opportunity to optimize it.

**Table 4.** Computational performance when working with different basic types. Each cell gives the measurements for operations of the ADD / MAD type, *GFLOPS and GIntOps*

|              |    MTT S80    |  MTT S70  |    GF 3090    |   GF 2080 Ti  |   GF 1080 Ti  |
| :----------- | :-----------: | :-------: | :-----------: | :-----------: | :-----------: |
| FP64         | 114.5 / 114.6 | 89 / 89.1 | 234.1 / 468.1 | 175.1 / 350.3 | 216.8 / 433.7 |
| FP32, ×10³   |   5.6 / 11.3  | 4.4 / 8.8 |  15.9 / 30.1  |   6.6 / 13.3  |   6.5 / 12.5  |
| FP16, ×10³   |   5.6 / 11.2  | 4.3 / 8.7 |   16.7 / 33   |  11.7 / 22.5  |   0.1 / 0.2   |
| FP16x2, ×10³ |   5.4 / 10.8  | 4.2 / 8.4 |  17.8 / 35.5  |  13.3 / 26.4  |   0.1 / 0.2   |
| INT32, ×10³  |   1.6 / 2.3   | 1.2 / 1.8 |   8.6 / 24.2  |   6.5 / 18.5  |    6.6 / 5    |
| UINT32, ×10³ |   1.6 / 2.3   | 1.2 / 1.8 |   8.6 / 24.2  |   6.5 / 18.2  |    6.7 / 5    |

An interesting observation about the MTT architecture that can be made from Table 4 is the absence of a speedup when going from ADD to MAD operations in double-precision computations. Some sources suggested that these accelerators do not support double precision at all, but our tests showed that this is not the case. It is worth noting separately that half precision demonstrates exactly the same performance as single precision.

### 4.4. Atomic operations

Many algorithms require barrier synchronizations or frequent interactions between individual threads, which are most easily arranged using atomic operations. Unfortunately, not all architectures provide an efficient hardware implementation of these operations, so we carried out the corresponding tests for the Moore Threads accelerators.

**Table 5.** Performance when executing atomic operations for the UINT32 type. Each cell gives the measurements for global / shared memory, *GOp/s*

|                                                                  |    MTT S80    |    MTT S70    |     GF 3090     |    GF 2080 Ti   |   GF 1080 Ti   |
| :--------------------------------------------------------------- | :-----------: | :-----------: | :-------------: | :-------------: | :------------: |
| *each thread accesses<br>a unique address*                       |               |               |                 |                 |                |
| Add                                                              | error / 187.2 | error / 145.6 | 284.8 / 2.1×10³ | 209.9 / 1.7×10³ | 79.1 / 1.7×10³ |
| Exchange                                                         |   24 / 187.3  |  21.4 / 145.6 | 276.8 / 2.1×10³ | 210.4 / 1.7×10³ | 79.1 / 1.7×10³ |
| CAS                                                              |   8.9 / 184   |   7.9 / 143   | 122.7 / 1.9×10³ |   101 / 835.1   |  38.7 / 857.7  |
| *all threads of the block<br>access one and the<br>same address* |               |               |                 |                 |                |
| Add                                                              |   1.7 / 38.1  |   1.5 / 29.7  |    30.6 / 139   |   24.3 / 52.4   |   27.1 / 53    |
| Exchange                                                         |   1.7 / 38.1  |   1.5 / 29.7  |    30.1 / 134   |   24.3 / 52.4   |  27.2 / 53.8   |
| CAS                                                              |   1.7 / 38.1  |   1.5 / 29.7  |   28.3 / 65.4   |   24.1 / 26.1   |  27.4 / 53.6   |

Despite comparable computing power, the MTT accelerators perform atomic operations tens of times more slowly (Table 5), which makes additional optimization of the kernels for these accelerators necessary. For example, any reduction that is usually implemented on NVIDIA cards using atomic operations will require a return to the classical scheme with the allocation of a buffer and the launch of several kernels.

### 4.5. Special functions

Some classes of problems require trigonometric operations, which can be performed both in hardware thanks to the SFU and by means of software emulation. Our tests assess the performance of precisely the first variant, which corresponds to cases where the speed of computation is more important than accuracy.

**Table 6.** Performance of the basic special functions in single precision, *GOp/s*

|       | MTT S80 | MTT S70 | GF 3090 | GF 2080 Ti | GF 1080 Ti |
| :---- | :-----: | :-----: | :-----: | :--------: | :--------: |
| sin() |  153.2  |  119.2  | 2.2×10³ |  1.7×10³   |  1.7×10³   |
| cos() |  153.3  |  119.1  | 2.2×10³ |  1.7×10³   |  1.7×10³   |
| exp() |  350.8  |  270.5  | 2.1×10³ |  1.5×10³   |  1.1×10³   |
| log() |  455.5  |  354.2  | 2.2×10³ |  1.6×10³   |  1.5×10³   |

Just as in the case of atomic operations, special functions are computed an order of magnitude more slowly on the MTT accelerators (see Table 6) than on their NVIDIA counterparts. Another difference turned out to be the dependence of the speed on the type of function. Thus, for example, a call to the sine function takes three times as long as a call to the logarithm function.

## References

1. Liao H. et al. Ascend: A Scalable and Unified Architecture for Ubiquitous Deep Neural Network Computing // Proceedings of HPCA 2021, IEEE, 2021. P. 789-801.
2. Cheng K. et al. MusaCoder: Native GPU Kernel Generation with Full-Stack Training on Moore Threads GPU. URL: <https://arxiv.org/pdf/2606.04847> (accessed 5 October 2026)
3. Danalis A. et al. The scalable heterogeneous computing (SHOC) benchmark suite // Proceedings of the 3rd workshop on general-purpose computation on GPUs, 2010. P. 63-74.
4. Yi X. et al. CUDAMicroBench: Microbenchmarks to assist CUDA performance programming // Proceedings of IPDPSW 2021, IEEE, 2021. P. 397-406.
5. Che S. et al. Rodinia: A benchmark suite for heterogeneous computing // 2009 IEEE international symposium on workload characterization, IISWC 2009, IEEE, 2009. P. 44-54.
6. Bari M. et al. Is data placement optimization still relevant on newer gpus? Technical Report LLNL-CONF-757796. Lawrence Livermore National Laboratory (LLNL). 2018.
