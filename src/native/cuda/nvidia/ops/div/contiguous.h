#ifndef INFINI_OPS_NVIDIA_DIV_CONTIGUOUS_H_
#define INFINI_OPS_NVIDIA_DIV_CONTIGUOUS_H_
#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/ops/pointwise/contiguous.h"

namespace infini::ops {
template <>
class Operator<Div, Device::Type::kNvidia, 9>
    : public ContiguousScalarDiv<Device::Type::kNvidia> {
 public:
  using ContiguousScalarDiv<Device::Type::kNvidia>::ContiguousScalarDiv;
};
}  // namespace infini::ops
#endif
