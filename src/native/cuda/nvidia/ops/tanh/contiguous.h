#ifndef INFINI_OPS_NVIDIA_TANH_CONTIGUOUS_H_
#define INFINI_OPS_NVIDIA_TANH_CONTIGUOUS_H_
#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/ops/pointwise/contiguous.h"

namespace infini::ops {
template <>
class Operator<Tanh, Device::Type::kNvidia, 9>
    : public ContiguousTanh<Device::Type::kNvidia> {
 public:
  using ContiguousTanh<Device::Type::kNvidia>::ContiguousTanh;
};
}  // namespace infini::ops
#endif
