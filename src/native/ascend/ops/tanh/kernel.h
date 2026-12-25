#ifndef INFINI_OPS_ASCEND_TANH_KERNEL_H_
#define INFINI_OPS_ASCEND_TANH_KERNEL_H_

#include "aclnnop/aclnn_tanh.h"
#include "base/tanh.h"
#include "native/ascend/ops/floating_unary.h"

namespace infini::ops {

template <>
class Operator<Tanh, Device::Type::kAscend> : public Tanh {
 public:
  Operator(const Tensor input, Tensor output) : Tanh(input, output) {
    ascend::ValidateFloatingUnary(input, output, "Tanh");
  }

  void operator()(const Tensor input, Tensor output) const override {
    ascend::RunFloatingUnary(input, output, static_cast<aclrtStream>(stream_),
                             aclnnTanhGetWorkspaceSize, aclnnTanh,
                             "aclnnTanhGetWorkspaceSize", "aclnnTanh");
  }
};

}  // namespace infini::ops

#endif
