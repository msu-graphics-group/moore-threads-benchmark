#include "Tests/Latency.h"

//--------------------
//--- Device types ---
//--------------------

namespace {

template <typename T> struct DeviceType { using Type = T; };

#if defined(FP16_SUPPORT)
  template <> struct DeviceType<latency::half_t> { using Type = __half; };
#endif

template <typename T> std::string_view TypeName();
template <> std::string_view TypeName<double>()          { return "fp64";   }
template <> std::string_view TypeName<float>()           { return "fp32";   }
template <> std::string_view TypeName<latency::half_t>() { return "fp16";   }
template <> std::string_view TypeName<int32_t>()         { return "int32";  }
template <> std::string_view TypeName<uint32_t>()        { return "uint32"; }

template <typename T> __host__ __device__ T MakeValue(float value) {
  return static_cast<T>(value);
}

__device__ float  Add(float a, float b)             { return a + b;          }
__device__ float  Sub(float a, float b)             { return a - b;          }
__device__ float  Mul(float a, float b)             { return a * b;          }
__device__ float  Fma(float a, float b, float c)    { return fmaf(a, b, c);  }
__device__ float  Div(float a, float b)             { return a / b;          }
__device__ float  Neg(float a)                      { return -a;             }
__device__ float  Sqrt(float a)                     { return sqrtf(a);       }
__device__ double Sub(double a, double b)           { return a - b;          }
__device__ double Mul(double a, double b)           { return a * b;          }
__device__ double Fma(double a, double b, double c) { return fma(a, b, c);   }
__device__ double Div(double a, double b)           { return a / b;          }
__device__ double Sqrt(double a)                    { return sqrt(a);        }

// Use uint32 for add, mul and madd to avoid signed overflow
__device__ uint32_t Add(uint32_t a, uint32_t b)             { return a + b;     }
__device__ uint32_t Mul(uint32_t a, uint32_t b)             { return a * b;     }
__device__ uint32_t Fma(uint32_t a, uint32_t b, uint32_t c) { return a * b + c; }
__device__ uint32_t Div(uint32_t a, uint32_t b)             { return a / b;     }
__device__ int32_t  Add(int32_t a, int32_t b) {
  return (int32_t)Add((uint32_t)a, (uint32_t)b);
}
__device__ int32_t  Mul(int32_t a, int32_t b) {
  return (int32_t)Mul((uint32_t)a, (uint32_t)b);
}
__device__ int32_t  Fma(int32_t a, int32_t b, int32_t c) {
  return (int32_t)Fma((uint32_t)a, (uint32_t)b, (uint32_t)c);
}

__device__ int32_t  Div(int32_t a, int32_t b) { return a / b; }

#if defined(MATH_SFU)
  __device__ float  Sin(float x)  { return __sinf(x); }
  __device__ float  Cos(float x)  { return __cosf(x); }
  __device__ float  Exp(float x)  { return __expf(x); }
  __device__ float  Log(float x)  { return __logf(x); }
#else
  __device__ float  Sin(float x)  { return sinf(x); }
  __device__ float  Cos(float x)  { return cosf(x); }
  __device__ float  Exp(float x)  { return expf(x); }
  __device__ float  Log(float x)  { return logf(x); }

  __device__ double Sin(double x) { return sin(x); }
  __device__ double Cos(double x) { return cos(x); }
  __device__ double Exp(double x) { return exp(x); }
  __device__ double Log(double x) { return log(x); }

  __device__ double Add(double a, double b) { return a + b; }
  __device__ double Neg(double a)           { return -a;    }
#endif

#if defined(FP16_SUPPORT)

  template <> __host__ __device__ __half MakeValue<__half>(float value) {
    return __float2half(value);
  }

  __device__ __half Sub(__half a, __half b)           { return __hsub(a, b);    }
  __device__ __half Mul(__half a, __half b)           { return __hmul(a, b);    }
  __device__ __half Fma(__half a, __half b, __half c) { return __hfma(a, b, c); }
  __device__ __half Div(__half a, __half b)           { return __hdiv(a, b);    }

  #if defined(MATH_LIBM)
    __device__ __half Sin(__half x) { return hsin(x); }
    __device__ __half Cos(__half x) { return hcos(x); }
    __device__ __half Exp(__half x) { return hexp(x); }
    __device__ __half Log(__half x) { return hlog(x); }

    __device__ __half Add(__half a, __half b) { return __hadd(a, b); }
    __device__ __half Neg(__half a)           { return __hneg(a);    }
  #endif

#endif // FP16_SUPPORT

} // unnamed namespace


//-----------------
//--- Operators ---
//-----------------

namespace {

// Integer add, mul and madd use the previous value 'p' so the compiler cannot fold successive steps
struct AddOp {
  // Unroll enough steps to amortize the loop overhead
  static constexpr size_t kSteps = 256;
  static constexpr float  kV1 = 1.0f, kInit = 0.5f;
  static constexpr int    kIntV1 = 0x5bd1e995, kIntInit = 12345;

  template <typename T>
  static __device__ __forceinline__ T Apply(T s, T p, T v1) {
    if constexpr (std::is_integral_v<T>) {
      return Add(s, p);
    } else {
      return Sub(v1, s);
    }
  }
};

// Odd seeds keep the integer product odd after wraparound
struct MulOp {
  static constexpr size_t kSteps = 256;
  static constexpr float  kV1 = -1.0f, kInit = 1.0f;
  static constexpr int    kIntV1 = 0x5bd1e995, kIntInit = 12345;

  template <typename T>
  static __device__ __forceinline__ T Apply(T s, T p, T v1) {
    if constexpr (std::is_integral_v<T>) {
      return Mul(s, p);
    } else {
      return Mul(s, v1);
    }
  }
};

struct MAddOp {
  static constexpr size_t kSteps = 256;
  static constexpr float  kV1 = 0.5f, kInit = 1.0f;
  static constexpr int    kIntV1 = 0x5bd1e995, kIntInit = 12345;

  template <typename T>
  static __device__ __forceinline__ T Apply(T s, T p, T v1) {
    if constexpr (std::is_integral_v<T>) {
      return Fma(s, p, v1);
    } else {
      return Fma(s, v1, v1);
    }
  }
};

struct DivOp {
  // Unroll fewer divisions to keep the loop body small
  static constexpr size_t kSteps = 8;
  static constexpr float  kV1 = 1.0f, kInit = 2.0f;
  static constexpr int    kIntV1 = 0x7fffffff, kIntInit = 12345;

  template <typename T>
  static __device__ __forceinline__ T Apply(T s, T, T v1) {
    return Div(v1, s);
  }
};

struct SqrtOp {
  static constexpr size_t kSteps = 8;
  static constexpr float  kV1 = 0.0f, kInit = 2.0f;

  template <typename T>
  static __device__ __forceinline__ T Apply(T s, T, T) {
    return Sqrt(s);
  }
};

struct SinOp {
  static constexpr size_t kSteps = 8;
  static constexpr float  kV1 = 0.0f, kInit = 1.0f;

  template <typename T>
  static __device__ __forceinline__ T Apply(T s, T, T) {
    return Sin(s);
  }
};

// The cos, exp and log chains start near their fixed points
struct CosOp {
  static constexpr size_t kSteps = 8;
  static constexpr float  kV1 = 0.0f, kInit = 0.7391f;

  template <typename T>
  static __device__ __forceinline__ T Apply(T s, T, T) {
    return Cos(s);
  }
};

struct ExpOp {
  static constexpr size_t kSteps = 8;
  static constexpr float  kV1 = 0.0f, kInit = 0.5671f;

  template <typename T>
  static __device__ __forceinline__ T Apply(T s, T, T) {
    return Exp(Neg(s));
  }
};

struct LogOp {
  static constexpr size_t kSteps = 8;
  static constexpr float  kV1 = 10.0f, kInit = 12.5280f;

  template <typename T>
  static __device__ __forceinline__ T Apply(T s, T, T v1) {
    return Add(Log(s), v1);
  }
};

template <typename T, typename OP> __host__ T V1() {
  if constexpr (std::is_integral_v<T>) {
    return static_cast<T>(OP::kIntV1);
  } else {
    return MakeValue<T>(OP::kV1);
  }
}

template <typename T, typename OP> __host__ T InitialValue() {
  if constexpr (std::is_integral_v<T>) {
    return static_cast<T>(OP::kIntInit);
  } else {
    return MakeValue<T>(OP::kInit);
  }
}

template <typename T, typename OP> __host__ T PreviousValue() {
  if constexpr (std::is_integral_v<T>) {
    return static_cast<T>(OP::kIntV1);
  } else {
    return MakeValue<T>(OP::kInit);
  }
}

} // unnamed namespace


//----------------
//--- Geometry ---
//----------------

namespace {

// A single thread keeps other warps from hiding the latency
constexpr unsigned kThreads = 1;

constexpr size_t kMaxIlp = 8;

constexpr size_t kRuns = 3;

constexpr double kMaxFixedPart = 0.25;

// Time a long kernel to keep event overhead small
constexpr double kRateSeconds = 0.05;

constexpr uint32_t kRateProbeIterations = 1024;
constexpr uint32_t kRateMaxIterations = 1u << 20;

constexpr uint32_t kOverheadIterations = 1024;

} // unnamed namespace


//---------------
//--- Kernels ---
//---------------

namespace {

// The total number of steps per iteration is independent of ILP
template <typename T, int ILP, typename OP>
__device__ __forceinline__ void RunChains(T (&s)[ILP], T (&p)[ILP], T v1, uint32_t iterations) {
  static_assert(OP::kSteps % ILP == 0, "Every chain must get the same number of steps");
  constexpr int UNROLL = (int)OP::kSteps / ILP;

  #pragma unroll 1
  for (uint32_t j = 0; j < iterations; j++) {
    #pragma unroll
    for (int u = 0; u < UNROLL; u++) {
      #pragma unroll
      for (int i = 0; i < ILP; i++) {
        T next = OP::template Apply<T>(s[i], p[i], v1);
        p[i] = s[i];
        s[i] = next;
      }
    }
  }
}

template <typename T, int ILP, typename OP>
__global__ void LatencyKernel(const T *seeds, T v1, uint32_t iterations, long long *cycles, T *values) {
  // Load the seeds from memory so the compiler cannot precompute the chains
  T s[ILP], p[ILP];
  #pragma unroll
  for (int i = 0; i < ILP; i++) {
    s[i] = seeds[i];
    p[i] = seeds[kMaxIlp + i];
  }

  // Warm up, then time N and 2N iterations of the same loop body
  #pragma unroll 1
  for (uint32_t run = 0; run < (uint32_t)kRuns; run++) {
    uint32_t n = iterations << (run / 2);
    long long start = clock64();
    RunChains<T, ILP, OP>(s, p, v1, n);
    long long stop = clock64();
    cycles[run] = stop - start;
  }

  // Store the results so the compiler keeps the loop
  #pragma unroll
  for (int i = 0; i < ILP; i++) {
    values[i] = s[i];
  }
}

__global__ void ClockRateKernel(const float *seeds, float v1, uint32_t iterations,
                                long long *cycles, float *values) {
  float s[1] = { seeds[0] };
  float p[1] = { seeds[kMaxIlp] };

  long long start = clock64();
  RunChains<float, 1, AddOp>(s, p, v1, iterations);
  long long stop = clock64();

  cycles[0] = stop - start;
  values[0] = s[0];
}

// Take the minimum to exclude stalls between clock reads
__global__ void ClockOverheadKernel(uint32_t iterations, long long *cycles) {
  long long best = INT64_MAX;

  #pragma unroll 1
  for (uint32_t j = 0; j < iterations; j++) {
    long long start = clock64();
    long long stop = clock64();
    best = stop - start < best ? stop - start : best;
  }
  cycles[0] = best;
}

} // unnamed namespace


//------------------
//--- Validation ---
//------------------

namespace {

template <typename T> bool IsFinite(T value) {
  return std::isfinite(static_cast<double>(value));
}

#if defined(FP16_SUPPORT)

bool IsFinite(__half value) {
  return std::isfinite(__half2float(value));
}

#endif // FP16_SUPPORT

} // unnamed namespace


//-----------------
//--- Resources ---
//-----------------

namespace {

template <typename T>
class DeviceBuffer {
  public:
    explicit DeviceBuffer(size_t elements) {
      HANDLE_ERROR(Api::cudaMalloc(&data_, elements * sizeof(T)));
    }

    ~DeviceBuffer() {
      if (data_) {
        (void)Api::cudaFree(data_);
      }
    }

    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;

    T *get() const { return data_; }

  private:
    T *data_{};
};

class Event {
  public:
    Event() {
      HANDLE_ERROR(Api::cudaEventCreate(&event_));
    }

    ~Event() {
      (void)Api::cudaEventDestroy(event_);
    }

    Event(const Event &) = delete;
    Event &operator=(const Event &) = delete;

    Api::cudaEvent_t get() const { return event_; }

  private:
    Api::cudaEvent_t event_{};
};

template <typename T, typename OP>
void UploadSeeds(T *seeds) {
  std::vector<T> host(2 * kMaxIlp);
  std::fill(host.begin(), host.begin() + kMaxIlp, InitialValue<T, OP>());
  std::fill(host.begin() + kMaxIlp, host.end(), PreviousValue<T, OP>());
  HANDLE_ERROR(Api::cudaMemcpy(seeds, host.data(), host.size() * sizeof(T), Api::cudaMemcpyHostToDevice));
}

} // unnamed namespace


//-----------------
//--- Benchmark ---
//-----------------

namespace {

template <typename TAG, typename OP>
class LatencyImpl : public IMicrobenchmark<latency::Ilp, latency::Steps> {
    using T = typename DeviceType<TAG>::Type;

  public:
    LatencyImpl(std::string name, latency::Chains chains) : name_(std::move(name)), chains_(chains) {}

    virtual std::string Name() const override { return name_; }

    virtual void Configure(size_t iterations, size_t sub_iterations,
                           latency::Ilp ilp, latency::Steps steps) override {
      const auto &supported = latency::SupportedIlp(chains_);
      if (std::find(supported.begin(), supported.end(), ilp) == supported.end()) {
        throw std::invalid_argument(name_ + ": unsupported level of ILP " + std::to_string(ilp));
      }
      if (iterations == 0 || sub_iterations == 0) {
        throw std::invalid_argument(name_ + ": the numbers of iterations must be positive");
      }

      size_t loop_iterations = std::max<size_t>(1, steps / OP::kSteps);
      if (2 * loop_iterations > UINT32_MAX) {
        throw std::invalid_argument(name_ + ": too many steps " + std::to_string(steps));
      }

      iterations_ = iterations;
      sub_iterations_ = sub_iterations;
      ilp_ = ilp;
      loop_iterations_ = static_cast<uint32_t>(loop_iterations);
    }

    virtual std::vector<double> Run() override {
      DeviceBuffer<T> seeds(2 * kMaxIlp);
      DeviceBuffer<T> values(kMaxIlp);
      DeviceBuffer<long long> cycles(kRuns);
      UploadSeeds<T, OP>(seeds.get());

      std::vector<double> results;
      results.reserve(iterations_);
      for (size_t i = 0; i < iterations_; i++) {
        double sum = 0.0;
        for (size_t j = 0; j < sub_iterations_; j++) {
          Launch(seeds.get(), cycles.get(), values.get());
          sum += CyclesPerStep(cycles.get());
        }
        results.emplace_back(sum / sub_iterations_);
      }

      // All launches use the same seeds, so check the last one
      Validate(values.get());
      return results;
    }

  private:
    void Launch(const T *seeds, long long *cycles, T *values) {
      switch (ilp_) {
        case 1: Launch<1>(seeds, cycles, values); break;
        case 2: Launch<2>(seeds, cycles, values); break;
        case 4: Launch<4>(seeds, cycles, values); break;
        case 8: Launch<8>(seeds, cycles, values); break;
        default:
          throw std::runtime_error("Unsupported level of ILP: " + std::to_string(ilp_));
      }
      HANDLE_ERROR(Api::cudaGetLastError());
    }

    template <int ILP>
    void Launch(const T *seeds, long long *cycles, T *values) {
      LatencyKernel<T, ILP, OP><<<1, kThreads>>>(seeds, V1<T, OP>(), loop_iterations_, cycles, values);
    }

    double CyclesPerStep(const long long *cycles) const {
      long long host[kRuns]{};
      HANDLE_ERROR(Api::cudaMemcpy(host, cycles, sizeof(host), Api::cudaMemcpyDeviceToHost));

      long long shorter = host[1], longer = host[2];
      if (longer <= shorter) {
        throw std::runtime_error(name_ + ": the longer run is not longer, the steps were removed");
      }

      // The difference gives the cost of N iterations without the fixed timing overhead
      double difference = static_cast<double>(longer - shorter);
      if (std::abs(static_cast<double>(shorter) - difference) > kMaxFixedPart * difference) {
        throw std::runtime_error(name_ + ": the cycles do not grow linearly with the steps");
      }
      return difference / (static_cast<double>(loop_iterations_) * OP::kSteps);
    }

    void Validate(const T *values) const {
      std::vector<T> host(ilp_);
      HANDLE_ERROR(Api::cudaMemcpy(host.data(), values, ilp_ * sizeof(T), Api::cudaMemcpyDeviceToHost));
      for (const T &value : host) {
        if (!IsFinite(value)) {
          throw std::runtime_error(name_ + ": the chain of operations has diverged");
        }
      }
    }

    std::string name_;
    latency::Chains chains_;
    size_t iterations_{};
    size_t sub_iterations_{};
    size_t ilp_{};
    uint32_t loop_iterations_{};
};

class ClockRateImpl : public IMicrobenchmark<> {
  public:
    virtual std::string Name() const override { return "latency::clock64()::rate"; }

    virtual void Configure(size_t iterations, size_t sub_iterations) override {
      if (iterations == 0 || sub_iterations == 0) {
        throw std::invalid_argument(Name() + ": the numbers of iterations must be positive");
      }
      iterations_ = iterations;
      sub_iterations_ = sub_iterations;
    }

    virtual std::vector<double> Run() override {
      DeviceBuffer<float> seeds(2 * kMaxIlp);
      DeviceBuffer<float> values(1);
      DeviceBuffer<long long> cycles(1);
      UploadSeeds<float, AddOp>(seeds.get());

      Event start, stop;
      HANDLE_ERROR(Api::cudaDeviceSynchronize());

      double probe = Measure(kRateProbeIterations, seeds.get(), cycles.get(), values.get(), start, stop).second;
      double scaled = kRateProbeIterations * kRateSeconds / probe;
      uint32_t loop_iterations = static_cast<uint32_t>(
        std::clamp(scaled, (double)kRateProbeIterations, (double)kRateMaxIterations));

      std::vector<double> results;
      results.reserve(iterations_);
      for (size_t i = 0; i < iterations_; i++) {
        double sum = 0.0;
        for (size_t j = 0; j < sub_iterations_; j++) {
          auto [counted, seconds] = Measure(loop_iterations, seeds.get(), cycles.get(), values.get(),
                                            start, stop);
          sum += counted / seconds;
        }
        results.emplace_back(sum / sub_iterations_);
      }

      float value{};
      HANDLE_ERROR(Api::cudaMemcpy(&value, values.get(), sizeof(value), Api::cudaMemcpyDeviceToHost));
      if (!IsFinite(value)) {
        throw std::runtime_error(Name() + ": the chain of operations has diverged");
      }
      return results;
    }

  private:
    // Returns device cycles and elapsed seconds
    std::pair<double, double> Measure(uint32_t loop_iterations, const float *seeds, long long *cycles,
                                      float *values, const Event &start, const Event &stop) const {
      HANDLE_ERROR(Api::cudaEventRecord(start.get()));
      ClockRateKernel<<<1, kThreads>>>(seeds, V1<float, AddOp>(), loop_iterations, cycles, values);
      HANDLE_ERROR(Api::cudaGetLastError());
      HANDLE_ERROR(Api::cudaEventRecord(stop.get()));
      HANDLE_ERROR(Api::cudaEventSynchronize(stop.get()));

      float ms{};
      long long counted{};
      HANDLE_ERROR(Api::cudaEventElapsedTime(&ms, start.get(), stop.get()));
      HANDLE_ERROR(Api::cudaMemcpy(&counted, cycles, sizeof(counted), Api::cudaMemcpyDeviceToHost));
      if (ms <= 0.0f || counted <= 0) {
        throw std::runtime_error(Name() + ": neither the clock nor the events may stand still");
      }
      return { static_cast<double>(counted), ms * 1e-3 };
    }

    size_t iterations_{};
    size_t sub_iterations_{};
};

class ClockOverheadImpl : public IMicrobenchmark<> {
  public:
    virtual std::string Name() const override { return "latency::clock64()::overhead"; }

    virtual void Configure(size_t iterations, size_t sub_iterations) override {
      if (iterations == 0 || sub_iterations == 0) {
        throw std::invalid_argument(Name() + ": the numbers of iterations must be positive");
      }
      iterations_ = iterations;
      sub_iterations_ = sub_iterations;
    }

    virtual std::vector<double> Run() override {
      DeviceBuffer<long long> cycles(1);

      std::vector<double> results;
      results.reserve(iterations_);
      for (size_t i = 0; i < iterations_; i++) {
        double sum = 0.0;
        for (size_t j = 0; j < sub_iterations_; j++) {
          ClockOverheadKernel<<<1, kThreads>>>(kOverheadIterations, cycles.get());
          HANDLE_ERROR(Api::cudaGetLastError());

          long long counted{};
          HANDLE_ERROR(Api::cudaMemcpy(&counted, cycles.get(), sizeof(counted), Api::cudaMemcpyDeviceToHost));
          sum += static_cast<double>(counted);
        }
        results.emplace_back(sum / sub_iterations_);
      }
      return results;
    }

  private:
    size_t iterations_{};
    size_t sub_iterations_{};
};

template <typename TAG, typename OP>
std::unique_ptr<IMicrobenchmark<latency::Ilp, latency::Steps>> MakeTest(std::string_view op_name,
                                                                     latency::Chains chains) {
  std::string name{ "latency::" };
  name += op_name;
  name += '<';
  name += TypeName<TAG>();
  name += ">()";
  if (chains == latency::Chains::Independent) {
    name += "::independent";
  }
  return std::make_unique<LatencyImpl<TAG, OP>>(std::move(name), chains);
}

} // unnamed namespace


//---------------
//--- Exports ---
//---------------

namespace latency {

const std::vector<Ilp> &SupportedIlp(Chains chains) {
  static const std::vector<Ilp> dependent = { 1 };
  static const std::vector<Ilp> independent = { 2, 4, 8 };
  return chains == Chains::Dependent ? dependent : independent;
}

template <typename T> bool IsMathSupported() {
#if defined(MATH_SFU)
  return std::is_same_v<T, float>;
#else
  return true;
#endif
}

std::function<double(double, Ilp, Steps)> ToCyclesPerStep() {
  return [](double cycles, Ilp, Steps) -> double {
    return cycles;
  };
}

std::unique_ptr<IMicrobenchmark<>> clockRateTest() {
  return std::make_unique<ClockRateImpl>();
}

std::unique_ptr<IMicrobenchmark<>> clockOverheadTest() {
  return std::make_unique<ClockOverheadImpl>();
}

template <typename T> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> addTest(Chains chains) {
  return MakeTest<T, AddOp>("add", chains);
}

template <typename T> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> mulTest(Chains chains) {
  return MakeTest<T, MulOp>("mul", chains);
}

template <typename T> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> maddTest(Chains chains) {
  return MakeTest<T, MAddOp>("madd", chains);
}

template <typename T> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> divTest(Chains chains) {
  return MakeTest<T, DivOp>("div", chains);
}

template <typename T> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> sqrtTest(Chains chains) {
  return MakeTest<T, SqrtOp>("sqrt", chains);
}

template <typename T> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> sinTest(Chains chains) {
  return MakeTest<T, SinOp>("sin", chains);
}

template <typename T> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> cosTest(Chains chains) {
  return MakeTest<T, CosOp>("cos", chains);
}

template <typename T> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> expTest(Chains chains) {
  return MakeTest<T, ExpOp>("exp", chains);
}

template <typename T> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> logTest(Chains chains) {
  return MakeTest<T, LogOp>("log", chains);
}

template bool IsMathSupported<double>();
template bool IsMathSupported<float>();
template bool IsMathSupported<half_t>();

template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> addTest<double>(Chains);
template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> mulTest<double>(Chains);
template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> maddTest<double>(Chains);
template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> divTest<double>(Chains);
template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> sqrtTest<double>(Chains);

template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> addTest<float>(Chains);
template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> mulTest<float>(Chains);
template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> maddTest<float>(Chains);
template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> divTest<float>(Chains);
template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> sqrtTest<float>(Chains);

template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> sinTest<float>(Chains);
template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> cosTest<float>(Chains);
template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> expTest<float>(Chains);
template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> logTest<float>(Chains);

template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> addTest<int32_t>(Chains);
template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> mulTest<int32_t>(Chains);
template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> maddTest<int32_t>(Chains);
template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> divTest<int32_t>(Chains);

template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> addTest<uint32_t>(Chains);
template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> mulTest<uint32_t>(Chains);
template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> maddTest<uint32_t>(Chains);
template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> divTest<uint32_t>(Chains);

#if defined(FP16_SUPPORT)
  template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> addTest<half_t>(Chains);
  template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> mulTest<half_t>(Chains);
  template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> maddTest<half_t>(Chains);
  template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> divTest<half_t>(Chains);
#endif

#if defined(MATH_SFU)

  // The host still needs these symbols in SFU builds
  std::runtime_error NoIntrinsics() {
    return std::runtime_error("only float32 has intrinsics for sin(), cos(), exp() and log()");
  }

  template <> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> sinTest<double>(Chains) { throw NoIntrinsics(); }
  template <> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> cosTest<double>(Chains) { throw NoIntrinsics(); }
  template <> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> expTest<double>(Chains) { throw NoIntrinsics(); }
  template <> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> logTest<double>(Chains) { throw NoIntrinsics(); }

  #if defined(FP16_SUPPORT)
    template <> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> sinTest<half_t>(Chains) { throw NoIntrinsics(); }
    template <> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> cosTest<half_t>(Chains) { throw NoIntrinsics(); }
    template <> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> expTest<half_t>(Chains) { throw NoIntrinsics(); }
    template <> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> logTest<half_t>(Chains) { throw NoIntrinsics(); }
  #endif

#else

  template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> sinTest<double>(Chains);
  template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> cosTest<double>(Chains);
  template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> expTest<double>(Chains);
  template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> logTest<double>(Chains);

  #if defined(FP16_SUPPORT)
    template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> sinTest<half_t>(Chains);
    template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> cosTest<half_t>(Chains);
    template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> expTest<half_t>(Chains);
    template std::unique_ptr<IMicrobenchmark<Ilp, Steps>> logTest<half_t>(Chains);
  #endif

#endif

#if !defined(FP16_SUPPORT)

// The host still needs these symbols in builds without float16
std::runtime_error NoFp16() {
  return std::runtime_error("float16 is not supported by this toolkit");
}

template <> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> addTest<half_t>(Chains)  { throw NoFp16(); }
template <> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> mulTest<half_t>(Chains)  { throw NoFp16(); }
template <> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> maddTest<half_t>(Chains) { throw NoFp16(); }
template <> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> divTest<half_t>(Chains)  { throw NoFp16(); }
template <> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> sinTest<half_t>(Chains)  { throw NoFp16(); }
template <> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> cosTest<half_t>(Chains)  { throw NoFp16(); }
template <> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> expTest<half_t>(Chains)  { throw NoFp16(); }
template <> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> logTest<half_t>(Chains)  { throw NoFp16(); }

#endif

} // namespace latency
