#pragma once
#include "Defs.h"

#include "Api/Default.h"
#include "Framework/IMicrobenchmark.h"

// Measures clock64() cycles per C++ step in one thread
// The chains follow Abdelkhalik et al. (2022), section IV-A
namespace latency {

// Host tag for float16
struct half_t;

enum class Chains {
  Dependent,   // One chain measures latency
  Independent  // Several chains measure cycles per step with overlap
};

// Chains per thread
using Ilp = size_t;

// Steps in the shorter timed run
using Steps = size_t;

const std::vector<Ilp> &SupportedIlp(Chains chains);

template <typename T> bool IsMathSupported();

std::function<double(double, Ilp, Steps)> ToCyclesPerStep();

std::unique_ptr<IMicrobenchmark<>> clockRateTest();

std::unique_ptr<IMicrobenchmark<>> clockOverheadTest();

// Floats use 'v1 - s' for add. Integer add, mul and madd use the previous value as an operand
template <typename T> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> addTest(Chains chains);

template <typename T> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> mulTest(Chains chains);

template <typename T> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> maddTest(Chains chains);

template <typename T> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> divTest(Chains chains);

// float32 and float64 only
template <typename T> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> sqrtTest(Chains chains);

template <typename T> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> sinTest(Chains chains);

template <typename T> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> cosTest(Chains chains);

// s = exp(-s)
template <typename T> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> expTest(Chains chains);

// s = log(s) + v1 keeps the next argument positive
template <typename T> std::unique_ptr<IMicrobenchmark<Ilp, Steps>> logTest(Chains chains);

} // namespace latency
