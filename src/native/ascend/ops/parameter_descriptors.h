#ifndef INFINI_OPS_ASCEND_PARAMETER_DESCRIPTORS_H_
#define INFINI_OPS_ASCEND_PARAMETER_DESCRIPTORS_H_

#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

#include "aclnn/aclnn_base.h"
#include "native/ascend/ops/floating_unary.h"

namespace infini::ops::ascend {

using IntArrayOwner = std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)>;
using ScalarOwner = std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)>;

inline IntArrayOwner MakeIntArray(const std::vector<int64_t>& values) {
  IntArrayOwner result{aclCreateIntArray(values.data(), values.size()),
                       &aclDestroyIntArray};
  if (!result) throw std::runtime_error("aclCreateIntArray failed");
  return result;
}

inline ScalarOwner MakeScalar(double value) {
  ScalarOwner result{aclCreateScalar(&value, ACL_DOUBLE), &aclDestroyScalar};
  if (!result) throw std::runtime_error("aclCreateScalar failed");
  return result;
}

inline AclTensorOwner OptionalDescriptor(const std::optional<Tensor>& value) {
  if (!value) return {nullptr, &aclDestroyTensor};
  return MakeUnaryDescriptor(*value);
}

inline bool IsFloating(DataType dtype) {
  return dtype == DataType::kFloat16 || dtype == DataType::kBFloat16 ||
         dtype == DataType::kFloat32;
}

inline bool SupportsUnary(const Tensor& input, const Tensor& out) {
  return input.device().type() == Device::Type::kAscend &&
         input.device() == out.device() && input.ndim() > 0 &&
         input.ndim() <= 8 && input.shape() == out.shape() &&
         input.dtype() == out.dtype() && IsFloating(input.dtype()) &&
         !out.HasBroadcastDim();
}

}  // namespace infini::ops::ascend
#endif
