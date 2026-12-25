#ifndef INFINI_OPS_CUDA_CONTIGUOUS_POINTWISE_H_
#define INFINI_OPS_CUDA_CONTIGUOUS_POINTWISE_H_

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

#include "base/cast.h"
#include "base/clamp.h"
#include "base/div.h"
#include "base/softplus.h"
#include "base/tanh.h"
#include "native/cuda/caster.cuh"

namespace infini::ops {
namespace cuda_pointwise {

inline bool FloatType(DataType type) {
  return type == DataType::kFloat32 || type == DataType::kBFloat16;
}

inline bool Overlap(const Tensor& a, const Tensor& b) {
  if (!a.numel() || !b.numel() || !a.data() || !b.data()) return false;
  const auto lhs = reinterpret_cast<std::uintptr_t>(a.data());
  const auto rhs = reinterpret_cast<std::uintptr_t>(b.data());
  return lhs <= rhs ? rhs - lhs < a.numel() * a.element_size()
                    : lhs - rhs < b.numel() * b.element_size();
}

template <Device::Type Dev>
bool Valid(const Tensor& input, const Tensor& out) {
  return input.device().type() == Dev && input.device() == out.device() &&
         input.shape() == out.shape() && FloatType(input.dtype()) &&
         FloatType(out.dtype()) && input.IsContiguous() && out.IsContiguous() &&
         !input.HasBroadcastDim() && !out.HasBroadcastDim() &&
         (!Overlap(input, out) ||
          (input.data() == out.data() && input.dtype() == out.dtype()));
}

template <Device::Type Dev, typename In, typename Out, typename Transform>
__global__ void Apply(const In* input, Out* out, std::size_t size,
                      Transform transform) {
  const auto start = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto step = std::size_t(gridDim.x) * blockDim.x;
  for (auto i = start; i < size; i += step) {
    auto x = Caster<Dev>::template Cast<float>(input[i]);
    out[i] = Caster<Dev>::template Cast<Out>(transform(x));
  }
}

template <Device::Type Dev, typename In, typename Out, typename Transform>
void LaunchTyped(const Tensor& input, Tensor& out, cudaStream_t stream,
                 Transform transform) {
  constexpr unsigned threads = 256;
  const auto blocks =
      std::min<std::size_t>((out.numel() - 1) / threads + 1, 65535);
  Apply<Dev><<<static_cast<unsigned>(blocks), threads, 0, stream>>>(
      static_cast<const In*>(input.data()), static_cast<Out*>(out.data()),
      out.numel(), transform);
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) {
    throw std::runtime_error(
        std::string("Contiguous pointwise launch failed: ") +
        cudaGetErrorString(status));
  }
}

template <Device::Type Dev, typename Transform>
void Launch(const Tensor& input, Tensor& out, void* stream, Transform transform,
            bool cast = false) {
  if (!Valid<Dev>(input, out) || (!cast && input.dtype() != out.dtype())) {
    throw std::invalid_argument(
        "Expected compatible contiguous floating point tensors");
  }
  if (!out.numel()) return;
  if (!input.data() || !out.data()) {
    throw std::invalid_argument(
        "Pointwise execution requires allocated storage");
  }
  using Bf16 = TypeMapType<Dev, DataType::kBFloat16>;
  const auto s = static_cast<cudaStream_t>(stream);
  if (input.dtype() == DataType::kFloat32) {
    if (out.dtype() == DataType::kFloat32)
      LaunchTyped<Dev, float, float>(input, out, s, transform);
    else
      LaunchTyped<Dev, float, Bf16>(input, out, s, transform);
  } else if (out.dtype() == DataType::kFloat32) {
    LaunchTyped<Dev, Bf16, float>(input, out, s, transform);
  } else {
    LaunchTyped<Dev, Bf16, Bf16>(input, out, s, transform);
  }
}

struct Identity {
  __device__ float operator()(float x) const { return x; }
};

template <typename T>
struct Bounds {
  const T* lo;
  const T* hi;
  float min;
  float max;

  template <Device::Type Dev>
  __device__ float ApplyTo(float x) const {
    return fminf(fmaxf(x, lo ? Caster<Dev>::template Cast<float>(*lo) : min),
                 hi ? Caster<Dev>::template Cast<float>(*hi) : max);
  }
};

template <Device::Type Dev, typename T>
struct ClampValue : Bounds<T> {
  __device__ float operator()(float x) const {
    return this->template ApplyTo<Dev>(x);
  }
};

struct SoftplusValue {
  float beta;
  float threshold;
  __device__ float operator()(float x) const {
    const float scaled = beta * x;
    if (scaled > threshold) return x;
    if (scaled <= 20.f) return log1pf(expf(scaled)) / beta;
    return (scaled + log1pf(expf(-scaled))) / beta;
  }
};

struct TanhValue {
  __device__ float operator()(float x) const { return tanhf(x); }
};

struct DivideValue {
  float divisor;
  __device__ float operator()(float x) const { return x / divisor; }
};

}  // namespace cuda_pointwise

template <Device::Type Dev>
class ContiguousCast : public Cast {
 public:
  using Cast::Cast;
  static bool supports(const Tensor input, const Tensor out) {
    return input.dtype() != out.dtype() &&
           cuda_pointwise::Valid<Dev>(input, out);
  }

  void operator()(const Tensor input, Tensor out) const override {
    if (!supports(input, out)) {
      throw std::invalid_argument("Expected a contiguous BF16/FP32 cast");
    }
    cuda_pointwise::Launch<Dev>(input, out, stream_, cuda_pointwise::Identity{},
                                true);
  }
};

template <Device::Type Dev>
class ContiguousClamp : public Clamp {
 public:
  using Clamp::Clamp;
  static bool supports(const Tensor input, std::optional<double> min,
                       std::optional<double> max, const Tensor out) {
    return (min || max) && SameType(input, out);
  }

  static bool supports(const Tensor input, const std::optional<Tensor>& min,
                       const std::optional<Tensor>& max, const Tensor out) {
    return (min || max) && SameType(input, out) && Scalar(min, out) &&
           Scalar(max, out);
  }

  void operator()(const Tensor input, std::optional<double> min,
                  std::optional<double> max, Tensor out) const override {
    if (!supports(input, min, max, out)) {
      throw std::invalid_argument("Unsupported scalar Clamp arguments");
    }
    constexpr auto inf = std::numeric_limits<float>::infinity();
    cuda_pointwise::Launch<Dev>(
        input, out, stream_,
        cuda_pointwise::ClampValue<Dev, float>{
            {nullptr, nullptr, static_cast<float>(min.value_or(-inf)),
             static_cast<float>(max.value_or(inf))}});
  }

  void operator()(const Tensor input, const std::optional<Tensor> min,
                  const std::optional<Tensor> max, Tensor out) const override {
    if (!supports(input, min, max, out) ||
        (out.numel() && ((min && !min->data()) || (max && !max->data())))) {
      throw std::invalid_argument("Expected Clamp bounds to be device scalars");
    }
    if (input.dtype() == DataType::kFloat32) {
      RunWithBounds<float>(input, min, max, out);
    } else {
      RunWithBounds<TypeMapType<Dev, DataType::kBFloat16>>(input, min, max,
                                                           out);
    }
  }

 private:
  static bool SameType(const Tensor& input, const Tensor& out) {
    return input.dtype() == out.dtype() &&
           cuda_pointwise::Valid<Dev>(input, out);
  }

  static bool Scalar(const std::optional<Tensor>& bound, const Tensor& out) {
    return !bound || (bound->numel() == 1 && bound->device() == out.device() &&
                      bound->dtype() == out.dtype() &&
                      !cuda_pointwise::Overlap(*bound, out));
  }

  template <typename T>
  void RunWithBounds(const Tensor& input, const std::optional<Tensor>& min,
                     const std::optional<Tensor>& max, Tensor& out) const {
    constexpr auto inf = std::numeric_limits<float>::infinity();
    cuda_pointwise::Launch<Dev>(
        input, out, stream_,
        cuda_pointwise::ClampValue<Dev, T>{
            {min ? static_cast<const T*>(min->data()) : nullptr,
             max ? static_cast<const T*>(max->data()) : nullptr, -inf, inf}});
  }
};

template <Device::Type Dev>
class ContiguousSoftplus : public Softplus {
 public:
  using Softplus::Softplus;
  static bool supports(const Tensor input, double beta, double threshold,
                       const Tensor out) {
    const auto b = static_cast<float>(beta);
    return b > 0.f && std::isfinite(b) && std::isfinite(threshold) &&
           input.dtype() == out.dtype() &&
           cuda_pointwise::Valid<Dev>(input, out);
  }
  void operator()(const Tensor input, double beta, double threshold,
                  Tensor out) const override {
    if (!supports(input, beta, threshold, out)) {
      throw std::invalid_argument("Unsupported Softplus arguments");
    }
    cuda_pointwise::Launch<Dev>(
        input, out, stream_,
        cuda_pointwise::SoftplusValue{static_cast<float>(beta),
                                      static_cast<float>(threshold)});
  }
};

template <Device::Type Dev>
class ContiguousTanh : public Tanh {
 public:
  using Tanh::Tanh;
  static bool supports(const Tensor input, const Tensor out) {
    return input.dtype() == out.dtype() &&
           cuda_pointwise::Valid<Dev>(input, out);
  }
  void operator()(const Tensor input, Tensor out) const override {
    cuda_pointwise::Launch<Dev>(input, out, stream_,
                                cuda_pointwise::TanhValue{});
  }
};

template <Device::Type Dev>
class ContiguousScalarDiv : public Div {
 public:
  using Div::Div;

  static bool supports(const Tensor input, double, const Tensor out) {
    return input.dtype() == out.dtype() &&
           cuda_pointwise::Valid<Dev>(input, out);
  }
  static bool supports(const Tensor input, double scalar,
                       const std::optional<std::string>& rounding,
                       const Tensor out) {
    return !rounding && supports(input, scalar, out);
  }
  static bool supports(const Tensor, const Tensor, const Tensor) {
    return false;
  }
  static bool supports(const Tensor, const Tensor,
                       const std::optional<std::string>&, const Tensor) {
    return false;
  }
  static bool supports(Tensor, const Tensor) { return false; }
  static bool supports(Tensor, const Tensor,
                       const std::optional<std::string>&) {
    return false;
  }

  void operator()(const Tensor input, double divisor,
                  Tensor out) const override {
    cuda_pointwise::Launch<Dev>(
        input, out, stream_,
        cuda_pointwise::DivideValue{static_cast<float>(divisor)});
  }
  void operator()(const Tensor input, double divisor,
                  const std::optional<std::string> rounding,
                  Tensor out) const override {
    if (rounding)
      throw std::invalid_argument("Scalar Div has no rounding mode");
    (*this)(input, divisor, out);
  }

  void operator()(const Tensor, const Tensor, Tensor) const override {
    Reject();
  }
  void operator()(const Tensor, const Tensor, const std::optional<std::string>,
                  Tensor) const override {
    Reject();
  }
  void operator()(Tensor, const Tensor) const override { Reject(); }
  void operator()(Tensor, const Tensor,
                  const std::optional<std::string>) const override {
    Reject();
  }

 private:
  [[noreturn]] static void Reject() {
    throw std::invalid_argument(
        "This Div implementation requires a scalar divisor");
  }
};

}  // namespace infini::ops
#endif
