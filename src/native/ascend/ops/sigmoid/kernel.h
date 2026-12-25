#ifndef INFINI_OPS_ASCEND_SIGMOID_KERNEL_H_
#define INFINI_OPS_ASCEND_SIGMOID_KERNEL_H_

#include "aclnnop/aclnn_sigmoid.h"
#include "base/sigmoid.h"
#include "native/ascend/ops/parameter_descriptors.h"

namespace infini::ops {

template <>
class Operator<Sigmoid, Device::Type::kAscend> : public Sigmoid {
 public:
  using Sigmoid::Sigmoid;

  static bool supports(const Tensor input, const Tensor out) {
    return ascend::SupportsUnary(input, out);
  }

  void operator()(const Tensor input, Tensor out) const override {
    ascend::ValidateFloatingUnary(input, out, "Sigmoid");
    ascend::RunFloatingUnary(input, out, static_cast<aclrtStream>(stream_),
                              aclnnSigmoidGetWorkspaceSize, aclnnSigmoid,
                              "aclnnSigmoidGetWorkspaceSize", "aclnnSigmoid");
  }
};

}  // namespace infini::ops
#endif
