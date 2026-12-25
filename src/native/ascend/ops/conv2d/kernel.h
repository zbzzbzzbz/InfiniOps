#ifndef INFINI_OPS_ASCEND_CONV2D_KERNEL_H_
#define INFINI_OPS_ASCEND_CONV2D_KERNEL_H_

#include "base/conv2d.h"
#include "native/ascend/ops/convolution/kernel.h"

namespace infini::ops {

template <>
class Operator<Conv2d, Device::Type::kAscend>
    : public AscendConvolution<Conv2d, 2> {
 public:
  using AscendConvolution<Conv2d, 2>::AscendConvolution;
};

}  // namespace infini::ops
#endif
