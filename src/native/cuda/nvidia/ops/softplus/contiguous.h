#ifndef INFINI_OPS_NVIDIA_SOFTPLUS_CONTIGUOUS_H_
#define INFINI_OPS_NVIDIA_SOFTPLUS_CONTIGUOUS_H_
#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/ops/pointwise/contiguous.h"

namespace infini::ops {
template <>
class Operator<Softplus, Device::Type::kNvidia, 9>
    : public ContiguousSoftplus<Device::Type::kNvidia> {
 public:
  using ContiguousSoftplus<Device::Type::kNvidia>::ContiguousSoftplus;
};
}  // namespace infini::ops
#endif
