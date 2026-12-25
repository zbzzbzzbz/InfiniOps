#ifndef INFINI_OPS_METAX_CLAMP_CONTIGUOUS_H_
#define INFINI_OPS_METAX_CLAMP_CONTIGUOUS_H_

#include "native/cuda/metax/mcdnn_pointwise.h"

namespace infini::ops {

template <>
class Operator<Clamp, Device::Type::kMetax, 9>
    : public ContiguousClamp<Device::Type::kMetax> {
 public:
  using Base = ContiguousClamp<Device::Type::kMetax>;
  using Base::Base;
  using Base::operator();

  void operator()(const Tensor input, const std::optional<Tensor> min,
                  const std::optional<Tensor> max, Tensor out) const override {
    using namespace metax_pointwise;
    if (!min || !Fits(input)) {
      Base::operator()(input, min, max, out);
      return;
    }
    if (!Base::supports(input, min, max, out)) {
      throw std::invalid_argument("mcDNN Clamp requires device scalar bounds");
    }
    if (!out.numel()) return;
    RequireStorage(input, out);
    if ((min && !min->data()) || (max && !max->data())) {
      throw std::invalid_argument("mcDNN Clamp requires allocated bounds");
    }
    Context ctx(out.device().index(), stream_);
    Binary binary(ctx.handle(), input.dtype(), out.dtype(),
                  static_cast<int>(out.numel()), 1);
    binary.Run(MCDNN_OP_TENSOR_MAX, input.data(), min->data(), out.data());
    if (max) {
      binary.Run(MCDNN_OP_TENSOR_MIN, out.data(), max->data(), out.data());
    }
  }
};

}  // namespace infini::ops
#endif
