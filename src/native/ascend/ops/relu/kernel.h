#ifndef INFINI_OPS_ASCEND_RELU_KERNEL_H_
#define INFINI_OPS_ASCEND_RELU_KERNEL_H_

#include "aclnnop/aclnn_relu.h"
#include "base/relu.h"
#include "native/ascend/ops/parameter_descriptors.h"

namespace infini::ops {

template <>
class Operator<Relu, Device::Type::kAscend> : public Relu {
 public:
  using Relu::Relu;

  static bool supports(const Tensor input, const Tensor out) {
    return ascend::SupportsUnary(input, out);
  }

  void operator()(const Tensor input, Tensor out) const override {
    ascend::ValidateFloatingUnary(input, out, "Relu");
    ascend::RunFloatingUnary(input, out, static_cast<aclrtStream>(stream_),
                              aclnnReluGetWorkspaceSize, aclnnRelu,
                              "aclnnReluGetWorkspaceSize", "aclnnRelu");
  }
};

}  // namespace infini::ops
#endif
