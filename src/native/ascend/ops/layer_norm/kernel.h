#ifndef INFINI_OPS_ASCEND_LAYER_NORM_KERNEL_H_
#define INFINI_OPS_ASCEND_LAYER_NORM_KERNEL_H_

#include <cmath>

#include "aclnnop/aclnn_layer_norm.h"
#include "base/layer_norm.h"
#include "native/ascend/ops/parameter_descriptors.h"

namespace infini::ops {

template <>
class Operator<LayerNorm, Device::Type::kAscend> : public LayerNorm {
 public:
  using LayerNorm::LayerNorm;

  static bool supports(const Tensor input, const Tensor weight,
                       const std::optional<Tensor>& bias, float eps,
                       const Tensor out) {
    return ascend::SupportsUnary(input, out) && weight.ndim() == 1 &&
           weight.size(0) == input.size(-1) && weight.size(0) > 0 &&
           weight.device() == input.device() &&
           (weight.dtype() == input.dtype() || weight.dtype() == DataType::kFloat32) &&
           (!bias || (bias->device() == weight.device() &&
                      bias->dtype() == weight.dtype() && bias->shape() == weight.shape())) &&
           std::isfinite(eps) && eps >= 0.f;
  }

  void operator()(const Tensor input, const Tensor weight,
                  const std::optional<Tensor> bias, float eps,
                  Tensor out) const override {
    if (!supports(input, weight, bias, eps, out)) {
      throw std::invalid_argument("Unsupported Ascend LayerNorm inputs");
    }
    auto dimensions = ascend::MakeIntArray({static_cast<int64_t>(weight.size(0))});
    auto gamma = ascend::MakeUnaryDescriptor(weight);
    auto beta = ascend::OptionalDescriptor(bias);
    ascend::RunFloatingUnary(
        input, out, static_cast<aclrtStream>(stream_),
        [&](const aclTensor* x, aclTensor* y, uint64_t* bytes,
            aclOpExecutor** executor) {
          return aclnnLayerNormGetWorkspaceSize(x, dimensions.get(), gamma.get(),
                                                beta.get(), eps, y, nullptr,
                                                nullptr, bytes, executor);
        },
        aclnnLayerNorm, "aclnnLayerNormGetWorkspaceSize", "aclnnLayerNorm");
  }
};

}  // namespace infini::ops
#endif
