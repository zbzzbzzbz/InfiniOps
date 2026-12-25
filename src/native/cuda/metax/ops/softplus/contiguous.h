#ifndef INFINI_OPS_METAX_SOFTPLUS_CONTIGUOUS_H_
#define INFINI_OPS_METAX_SOFTPLUS_CONTIGUOUS_H_
#include "native/cuda/metax/caster.cuh"
#include "native/cuda/ops/pointwise/contiguous.h"

namespace infini::ops {
template <>
class Operator<Softplus, Device::Type::kMetax, 9>
    : public ContiguousSoftplus<Device::Type::kMetax> {
 public:
  using ContiguousSoftplus<Device::Type::kMetax>::ContiguousSoftplus;
};
}  // namespace infini::ops
#endif
