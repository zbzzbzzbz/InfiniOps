#ifndef INFINI_OPS_METAX_TANH_CONTIGUOUS_H_
#define INFINI_OPS_METAX_TANH_CONTIGUOUS_H_

#include "native/cuda/metax/mcdnn_pointwise.h"

namespace infini::ops {

template <>
class Operator<Tanh, Device::Type::kMetax, 9> : public Tanh {
 public:
  using Tanh::Tanh;

  static bool supports(const Tensor input, const Tensor out) {
    return metax_pointwise::Fits(input) &&
           ContiguousTanh<Device::Type::kMetax>::supports(input, out);
  }

  void operator()(const Tensor input, Tensor out) const override {
    using namespace metax_pointwise;
    if (!supports(input, out)) {
      throw std::invalid_argument(
          "mcDNN Tanh requires matching contiguous tensors");
    }
    if (!out.numel()) return;
    RequireStorage(input, out);
    Context ctx(out.device().index(), stream_);
    TensorDesc desc;
    SetTensor(desc, input.dtype(), static_cast<int>(input.numel()));
    ActivationDesc activation;
    Check(mcdnnSetActivationDescriptor(activation.get(), MCDNN_ACTIVATION_TANH,
                                       MCDNN_PROPAGATE_NAN, 0.0),
          "mcdnnSetActivationDescriptor");
    Check(mcdnnActivationForward(ctx.handle(), activation.get(), &kOne,
                                 desc.get(), input.data(), &kZero, desc.get(),
                                 out.data()),
          "mcdnnActivationForward(Tanh)");
  }
};

}  // namespace infini::ops
#endif
