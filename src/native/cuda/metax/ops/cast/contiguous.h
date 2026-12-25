#ifndef INFINI_OPS_METAX_CAST_CONTIGUOUS_H_
#define INFINI_OPS_METAX_CAST_CONTIGUOUS_H_

#include "native/cuda/metax/mcdnn_pointwise.h"

namespace infini::ops {

template <>
class Operator<Cast, Device::Type::kMetax> : public Cast {
 public:
  using Cast::Cast;

  static bool supports(const Tensor input, const Tensor out) {
    return metax_pointwise::Fits(input) &&
           ContiguousCast<Device::Type::kMetax>::supports(input, out);
  }

  void operator()(const Tensor input, Tensor out) const override {
    using namespace metax_pointwise;
    if (!supports(input, out)) {
      throw std::invalid_argument("mcDNN Cast requires contiguous BF16/FP32");
    }
    if (!out.numel()) return;
    RequireStorage(input, out);
    Context ctx(out.device().index(), stream_);
    const auto size = static_cast<int>(out.numel());
    // max(x, x) leaves the value intact while mcDNN converts its output type.
    Binary(ctx.handle(), input.dtype(), out.dtype(), size, size)
        .Run(MCDNN_OP_TENSOR_MAX, input.data(), input.data(), out.data(),
             MCDNN_PROPAGATE_NAN);
  }
};

}  // namespace infini::ops
#endif
