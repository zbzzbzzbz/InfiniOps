#ifndef INFINI_OPS_METAX_DIV_CONTIGUOUS_H_
#define INFINI_OPS_METAX_DIV_CONTIGUOUS_H_

#include <cmath>

#include "native/cuda/metax/mcdnn_pointwise.h"

namespace infini::ops {

template <>
class Operator<Div, Device::Type::kMetax, 9>
    : public ContiguousScalarDiv<Device::Type::kMetax> {
 public:
  using Base = ContiguousScalarDiv<Device::Type::kMetax>;
  using Base::Base;
  using Base::operator();

  void operator()(const Tensor input, double divisor,
                  Tensor out) const override {
    using namespace metax_pointwise;
    const auto value = static_cast<float>(divisor);
    const auto inverse = std::isnormal(value) ? 1.f / value : 0.f;
    if (!std::isnormal(inverse) || !Fits(input)) {
      Base::operator()(input, divisor, out);
      return;
    }
    if (!Base::supports(input, divisor, out)) {
      throw std::invalid_argument(
          "mcDNN Div requires matching contiguous tensors");
    }
    if (!out.numel()) return;
    RequireStorage(input, out);
    Context ctx(out.device().index(), stream_);
    const auto size = static_cast<int>(input.numel());
    // The SDK scales both operands in FP32 before the maximum and cast.
    Binary(ctx.handle(), input.dtype(), out.dtype(), size, size)
        .Run(MCDNN_OP_TENSOR_MAX, input.data(), input.data(), out.data(),
             MCDNN_PROPAGATE_NAN, inverse);
  }
};

}  // namespace infini::ops
#endif
