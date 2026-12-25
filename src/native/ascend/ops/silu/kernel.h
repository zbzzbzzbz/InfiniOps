#ifndef INFINI_OPS_ASCEND_SILU_KERNEL_H_
#define INFINI_OPS_ASCEND_SILU_KERNEL_H_

#include "aclnnop/aclnn_silu.h"
#include "base/silu.h"
#include "native/ascend/ops/parameter_descriptors.h"

namespace infini::ops {

template <>
class Operator<Silu, Device::Type::kAscend> : public Silu {
 public:
  using Silu::Silu;

  static bool supports(const Tensor input, const Tensor out) {
    return ascend::SupportsUnary(input, out);
  }

  void operator()(const Tensor input, Tensor out) const override {
    ascend::ValidateFloatingUnary(input, out, "Silu");
    ascend::RunFloatingUnary(input, out, static_cast<aclrtStream>(stream_),
                              aclnnSiluGetWorkspaceSize, aclnnSilu,
                              "aclnnSiluGetWorkspaceSize", "aclnnSilu");
  }
};

}  // namespace infini::ops
#endif
