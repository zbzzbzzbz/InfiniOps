#ifndef INFINI_OPS_ASCEND_SOFTPLUS_KERNEL_H_
#define INFINI_OPS_ASCEND_SOFTPLUS_KERNEL_H_

#include <cmath>

#include "aclnnop/aclnn_softplus.h"
#include "base/softplus.h"
#include "native/ascend/ops/parameter_descriptors.h"

namespace infini::ops {

template <>
class Operator<Softplus, Device::Type::kAscend> : public Softplus {
 public:
  using Softplus::Softplus;

  static bool supports(const Tensor input, double beta, double threshold,
                       const Tensor out) {
    return beta > 0 && std::isfinite(beta) && std::isfinite(threshold) &&
           ascend::SupportsUnary(input, out);
  }

  void operator()(const Tensor input, double beta, double threshold,
                  Tensor out) const override {
    if (!supports(input, beta, threshold, out)) {
      throw std::invalid_argument("Unsupported Ascend Softplus inputs");
    }
    auto beta_descriptor = ascend::MakeScalar(beta);
    auto threshold_descriptor = ascend::MakeScalar(threshold);
    ascend::RunFloatingUnary(
        input, out, static_cast<aclrtStream>(stream_),
        [&](const aclTensor* x, aclTensor* y, uint64_t* bytes,
            aclOpExecutor** executor) {
          return aclnnSoftplusGetWorkspaceSize(x, beta_descriptor.get(),
                                               threshold_descriptor.get(), y,
                                               bytes, executor);
        },
        aclnnSoftplus, "aclnnSoftplusGetWorkspaceSize", "aclnnSoftplus");
  }
};

}  // namespace infini::ops
#endif
