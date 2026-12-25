#ifndef INFINI_OPS_ASCEND_DIV_SCALAR_H_
#define INFINI_OPS_ASCEND_DIV_SCALAR_H_

#include "aclnnop/aclnn_div.h"
#include "base/div.h"
#include "native/ascend/ops/parameter_descriptors.h"

namespace infini::ops {

template <>
class Operator<Div, Device::Type::kAscend> : public Div {
 public:
  using Div::Div;

  static bool supports(const Tensor input, double, const Tensor out) {
    return ascend::SupportsUnary(input, out);
  }

  static bool supports(const Tensor input, double value,
                       const std::optional<std::string>& rounding,
                       const Tensor out) {
    return !rounding && supports(input, value, out);
  }

  static bool supports(Tensor, const Tensor) { return false; }
  static bool supports(Tensor, const Tensor, const std::optional<std::string>&) {
    return false;
  }
  static bool supports(const Tensor, const Tensor, const Tensor) { return false; }
  static bool supports(const Tensor, const Tensor, const std::optional<std::string>&,
                       const Tensor) { return false; }

  void operator()(const Tensor input, double value, Tensor out) const override {
    if (!supports(input, value, out)) {
      throw std::invalid_argument("Unsupported Ascend scalar Div inputs");
    }
    auto divisor = ascend::MakeScalar(value);
    ascend::RunFloatingUnary(
        input, out, static_cast<aclrtStream>(stream_),
        [&](const aclTensor* x, aclTensor* y, uint64_t* bytes,
            aclOpExecutor** executor) {
          return aclnnDivsGetWorkspaceSize(x, divisor.get(), y, bytes, executor);
        },
        aclnnDivs, "aclnnDivsGetWorkspaceSize", "aclnnDivs");
  }

  void operator()(const Tensor input, double value,
                  const std::optional<std::string> rounding, Tensor out) const override {
    if (rounding) Reject();
    (*this)(input, value, out);
  }

  void operator()(Tensor, const Tensor) const override { Reject(); }
  void operator()(Tensor, const Tensor, const std::optional<std::string>) const override {
    Reject();
  }
  void operator()(const Tensor, const Tensor, Tensor) const override { Reject(); }
  void operator()(const Tensor, const Tensor, const std::optional<std::string>,
                  Tensor) const override { Reject(); }

 private:
  [[noreturn]] static void Reject() {
    throw std::invalid_argument("Ascend Div requires a scalar divisor and no rounding mode");
  }
};

}  // namespace infini::ops
#endif
