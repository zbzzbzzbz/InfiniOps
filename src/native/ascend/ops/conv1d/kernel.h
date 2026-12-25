#ifndef INFINI_OPS_ASCEND_CONV1D_KERNEL_H_
#define INFINI_OPS_ASCEND_CONV1D_KERNEL_H_

#include "base/conv1d.h"
#include "native/ascend/ops/convolution/kernel.h"

namespace infini::ops {

template <>
class Operator<Conv1d, Device::Type::kAscend>
    : public AscendConvolution<Conv1d, 1> {
 public:
  using AscendConvolution<Conv1d, 1>::AscendConvolution;
};

}  // namespace infini::ops
#endif
