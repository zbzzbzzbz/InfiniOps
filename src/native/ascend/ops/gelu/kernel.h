#ifndef INFINI_OPS_ASCEND_GELU_KERNEL_H_
#define INFINI_OPS_ASCEND_GELU_KERNEL_H_

#include "aclnnop/aclnn_gelu_v2.h"
#include "base/gelu.h"
#include "native/ascend/ops/floating_unary.h"

namespace infini::ops {

template <>
class Operator<Gelu, Device::Type::kAscend> : public Gelu {
 public:
  Operator(const Tensor input, const std::string approximate, Tensor output)
      : Gelu(input, approximate, output) {
    ascend::ValidateFloatingUnary(input, output, "Gelu");
  }

  void operator()(const Tensor input, const std::string approximate,
                  Tensor output) const override {
    if (approximate != approximate_) {
      throw std::invalid_argument("Gelu approximation changed after creation");
    }
    if (approximate != "none" && approximate != "tanh") {
      throw std::invalid_argument("Unsupported Gelu approximation");
    }

    // aclnnGeluV2 uses 0 for erf and 1 for the tanh approximation.
    const int64_t mode = approximate == "tanh" ? 1 : 0;
    ascend::RunFloatingUnary(
        input, output, static_cast<aclrtStream>(stream_),
        [mode](const aclTensor* x, aclTensor* y, uint64_t* bytes,
               aclOpExecutor** executor) {
          return aclnnGeluV2GetWorkspaceSize(x, mode, y, bytes, executor);
        },
        aclnnGeluV2, "aclnnGeluV2GetWorkspaceSize", "aclnnGeluV2");
  }
};

}  // namespace infini::ops

#endif
