#ifndef INFINI_OPS_ASCEND_CONVOLUTION_KERNEL_H_
#define INFINI_OPS_ASCEND_CONVOLUTION_KERNEL_H_

#include "aclnnop/aclnn_convolution.h"
#include "common/op_utils/conv.h"
#include "native/ascend/ops/parameter_descriptors.h"

namespace infini::ops {

template <typename Key, size_t Spatial>
class AscendConvolution : public Key {
 public:
  using Key::Key;
  using Key::operator();
  using Parameters = std::vector<int64_t>;

  static bool supports(const Tensor input, const Tensor weight,
                       const std::optional<Tensor>& bias, const Parameters& stride,
                       const Parameters& padding, const Parameters& dilation,
                       int64_t groups, const Tensor out) {
    if (input.ndim() != Spatial + 2 || weight.ndim() != input.ndim() ||
        out.ndim() != input.ndim() || input.device().type() != Device::Type::kAscend ||
        input.device() != weight.device() || input.device() != out.device() ||
        !ascend::IsFloating(input.dtype()) || input.dtype() != weight.dtype() ||
        input.dtype() != out.dtype() || !input.IsContiguous() ||
        !weight.IsContiguous() || !out.IsContiguous() || !input.numel() ||
        !weight.numel() || !out.numel() ||
        (out.data() && (out.data() == input.data() || out.data() == weight.data())) ||
        stride.size() != Spatial || padding.size() != Spatial ||
        dilation.size() != Spatial || groups <= 0) {
      return false;
    }
    const auto group_count = static_cast<size_t>(groups);
    if (input.size(1) % group_count || weight.size(0) % group_count ||
        weight.size(1) != input.size(1) / group_count ||
        out.size(0) != input.size(0) || out.size(1) != weight.size(0) ||
        (bias && (bias->device() != input.device() || bias->dtype() != input.dtype() ||
                  bias->ndim() != 1 || bias->size(0) != weight.size(0)))) {
      return false;
    }
    for (size_t i = 0; i < Spatial; ++i) {
      if (stride[i] <= 0 || dilation[i] <= 0 || padding[i] < 0) return false;
      const auto input_width = static_cast<int64_t>(input.size(i + 2));
      const auto filter_width = static_cast<int64_t>(weight.size(i + 2));
      const auto width = input_width + 2 * padding[i] - dilation[i] * (filter_width - 1) - 1;
      if (width < 0 || out.size(i + 2) != static_cast<size_t>(width / stride[i] + 1)) {
        return false;
      }
    }
    return true;
  }

  static bool supports(const Tensor input, const Tensor weight,
                       const std::optional<Tensor>& bias, const Parameters& stride,
                       const std::string& padding, const Parameters& dilation,
                       int64_t groups, const Tensor out) {
    if (weight.ndim() != Spatial + 2 || stride.size() != Spatial ||
        dilation.size() != Spatial || (padding != "valid" && padding != "same")) {
      return false;
    }
    Parameters resolved(Spatial, 0);
    if (padding == "same") {
      for (size_t i = 0; i < Spatial; ++i) {
        if (stride[i] != 1 || dilation[i] <= 0 || weight.size(i + 2) == 0) {
          return false;
        }
        const auto total = dilation[i] * static_cast<int64_t>(weight.size(i + 2) - 1);
        if (total % 2) return false;
        resolved[i] = total / 2;
      }
    }
    return supports(input, weight, bias, stride, resolved, dilation, groups, out);
  }

  void operator()(const Tensor input, const Tensor weight, std::optional<Tensor> bias,
                  const Parameters stride, const Parameters padding,
                  const Parameters dilation, int64_t groups, Tensor out) const override {
    if (!supports(input, weight, bias, stride, padding, dilation, groups, out)) {
      throw std::invalid_argument("Unsupported Ascend convolution shape or parameters");
    }
    auto x = Describe(input);
    auto w = Describe(weight);
    auto b = ascend::OptionalDescriptor(bias);
    auto y = Describe(out);
    auto stride_descriptor = ascend::MakeIntArray(stride);
    auto padding_descriptor = ascend::MakeIntArray(padding);
    auto dilation_descriptor = ascend::MakeIntArray(dilation);
    auto output_padding = ascend::MakeIntArray(Parameters(Spatial, 0));
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    constexpr int8_t keep_dtype = 0;
    ascend::CheckUnaryStatus(
        aclnnConvolutionGetWorkspaceSize(x.get(), w.get(), b.get(), stride_descriptor.get(),
                                         padding_descriptor.get(), dilation_descriptor.get(),
                                         false, output_padding.get(), groups, y.get(),
                                         keep_dtype, &bytes, &executor),
        "aclnnConvolutionGetWorkspaceSize");
    const auto stream = static_cast<aclrtStream>(this->stream_);
    ascend::CheckUnaryStatus(
        aclnnConvolution(ascend::UnaryWorkspace(stream, bytes), bytes, executor, stream),
        "aclnnConvolution");
  }

 private:
  static ascend::AclTensorOwner Describe(const Tensor& tensor) {
    const std::vector<int64_t> shape(tensor.shape().begin(), tensor.shape().end());
    const std::vector<int64_t> strides(tensor.strides().begin(), tensor.strides().end());
    constexpr auto format = Spatial == 1 ? ACL_FORMAT_NCL : ACL_FORMAT_NCHW;
    auto* descriptor = aclCreateTensor(shape.data(), shape.size(),
                                       ascend::ToAclDtype(tensor.dtype()),
                                       strides.data(), 0, format, shape.data(),
                                       shape.size(), const_cast<void*>(tensor.data()));
    if (!descriptor) throw std::runtime_error("aclCreateTensor failed for Ascend convolution");
    return ascend::OwnAclTensor(descriptor);
  }
};

}  // namespace infini::ops
#endif
