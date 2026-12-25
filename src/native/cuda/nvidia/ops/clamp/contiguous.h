#ifndef INFINI_OPS_NVIDIA_CLAMP_CONTIGUOUS_H_
#define INFINI_OPS_NVIDIA_CLAMP_CONTIGUOUS_H_
#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/ops/pointwise/contiguous.h"

namespace infini::ops {
template <>
class Operator<Clamp, Device::Type::kNvidia, 9>
    : public ContiguousClamp<Device::Type::kNvidia> {
 public:
  using ContiguousClamp<Device::Type::kNvidia>::ContiguousClamp;
};
}  // namespace infini::ops
#endif
