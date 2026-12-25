#ifndef INFINI_OPS_ASCEND_CLAMP_KERNEL_H_
#define INFINI_OPS_ASCEND_CLAMP_KERNEL_H_

#include <memory>

#include "aclnnop/aclnn_clamp.h"
#include "base/clamp.h"
#include "native/ascend/ops/floating_unary.h"

namespace infini::ops {

template <>
class Operator<Clamp, Device::Type::kAscend> : public Clamp {
 public:
  using Clamp::Clamp;

  static bool supports(const Tensor input, std::optional<double> lo,
                       std::optional<double> hi, const Tensor out) {
    return (lo || hi) && Compatible(input, out);
  }

  static bool supports(const Tensor input, const std::optional<Tensor>& lo,
                       const std::optional<Tensor>& hi, const Tensor out) {
    return (lo || hi) && Compatible(input, out) && DeviceScalar(lo, input) &&
           DeviceScalar(hi, input);
  }

  void operator()(const Tensor input, const std::optional<double> lo,
                  const std::optional<double> hi, Tensor out) const override {
    if (!supports(input, lo, hi, out)) {
      throw std::invalid_argument("Unsupported Ascend Clamp input or bounds");
    }
    auto lower = ScalarDescriptor(lo);
    auto upper = ScalarDescriptor(hi);
    ascend::RunFloatingUnary(
        input, out, static_cast<aclrtStream>(stream_),
        [&](const aclTensor* x, aclTensor* y, uint64_t* bytes,
            aclOpExecutor** executor) {
          return aclnnClampGetWorkspaceSize(x, lower.get(), upper.get(), y,
                                            bytes, executor);
        },
        aclnnClamp, "aclnnClampGetWorkspaceSize", "aclnnClamp");
  }

  void operator()(const Tensor input, const std::optional<Tensor> lo,
                  const std::optional<Tensor> hi, Tensor out) const override {
    if (!supports(input, lo, hi, out)) {
      throw std::invalid_argument("Ascend Clamp expects same-device tensor scalars");
    }
    auto lower = BoundDescriptor(lo);
    auto upper = BoundDescriptor(hi);
    ascend::RunFloatingUnary(
        input, out, static_cast<aclrtStream>(stream_),
        [&](const aclTensor* x, aclTensor* y, uint64_t* bytes,
            aclOpExecutor** executor) {
          return aclnnClampTensorGetWorkspaceSize(x, lower.get(), upper.get(), y,
                                                  bytes, executor);
        },
        aclnnClampTensor, "aclnnClampTensorGetWorkspaceSize", "aclnnClampTensor");
  }

 private:
  static bool Compatible(const Tensor& x, const Tensor& y) {
    return x.device().type() == Device::Type::kAscend && x.device() == y.device() &&
           x.ndim() >= 1 && x.ndim() <= 8 && x.shape() == y.shape() &&
           x.dtype() == y.dtype() && !y.HasBroadcastDim() &&
           (x.dtype() == DataType::kBFloat16 || x.dtype() == DataType::kFloat16 ||
            x.dtype() == DataType::kFloat32);
  }

  static bool DeviceScalar(const std::optional<Tensor>& bound, const Tensor& x) {
    return !bound || (bound->numel() == 1 && bound->ndim() <= x.ndim() &&
                      bound->device() == x.device() && bound->dtype() == x.dtype());
  }

  static ascend::AclTensorOwner BoundDescriptor(const std::optional<Tensor>& bound) {
    if (!bound) return {nullptr, &aclDestroyTensor};
    // Gemma checkpoint bounds have rank zero. ACLNN accepts a rank-one view.
    if (bound->ndim() == 0) {
      return ascend::MakeUnaryDescriptor(
          Tensor{const_cast<void*>(bound->data()), {1}, bound->dtype(), bound->device()});
    }
    return ascend::MakeUnaryDescriptor(*bound);
  }

  using AclScalarOwner = std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)>;

  static AclScalarOwner ScalarDescriptor(const std::optional<double>& bound) {
    if (!bound) return {nullptr, &aclDestroyScalar};
    double value = *bound;
    AclScalarOwner scalar{aclCreateScalar(&value, ACL_DOUBLE), &aclDestroyScalar};
    if (!scalar) throw std::runtime_error("aclCreateScalar failed for Ascend Clamp");
    return scalar;
  }
};

}  // namespace infini::ops
#endif
