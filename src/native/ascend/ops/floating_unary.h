#ifndef INFINI_OPS_ASCEND_FLOATING_UNARY_H_
#define INFINI_OPS_ASCEND_FLOATING_UNARY_H_

#include <stdexcept>
#include <string>

#include "aclnn_copy.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"

namespace infini::ops::ascend {

inline void ValidateFloatingUnary(const Tensor& input, const Tensor& output,
                                  const char* name) {
  const auto dtype = input.dtype();
  if (input.device() != output.device() || input.shape() != output.shape() ||
      dtype != output.dtype() || input.ndim() > 8 || output.HasBroadcastDim() ||
      (dtype != DataType::kFloat32 && dtype != DataType::kFloat16 &&
       dtype != DataType::kBFloat16)) {
    throw std::invalid_argument(std::string(name) +
                                " requires matching Ascend floating tensors");
  }
}

inline void CheckUnaryStatus(int64_t status, const char* operation) {
  if (status != ACL_SUCCESS) {
    throw std::runtime_error(std::string(operation) + " failed with ACL status " +
                             std::to_string(status));
  }
}

inline AclTensorOwner MakeUnaryDescriptor(const Tensor& tensor) {
  auto* descriptor = BuildAclTensor(tensor);
  if (!descriptor) {
    throw std::runtime_error("aclCreateTensor failed for Ascend unary operator");
  }
  return OwnAclTensor(descriptor);
}

inline void* UnaryWorkspace(aclrtStream stream, uint64_t bytes,
                            const char* slot = "workspace") {
  if (!bytes) return nullptr;
  auto* workspace = GetWorkspacePool().Ensure(stream, bytes, slot).buf;
  if (!workspace) {
    throw std::runtime_error("Ascend unary workspace allocation failed");
  }
  return workspace;
}

template <class Query, class Launch>
void RunFloatingUnary(const Tensor& input, const Tensor& output,
                      aclrtStream stream, Query query, Launch launch,
                      const char* query_name, const char* launch_name) {
  if (!output.numel()) return;

  // ACLNN's out-of-place operators receive separate storage on in-place calls.
  const bool inplace = input.data() == output.data();
  const auto destination = inplace
      ? Tensor{UnaryWorkspace(stream, output.numel() * output.element_size(),
                              "floating_unary_output"),
               output.shape(), output.dtype(), output.device()}
      : output;

  auto source_descriptor = MakeUnaryDescriptor(input);
  auto destination_descriptor = MakeUnaryDescriptor(destination);
  uint64_t bytes = 0;
  aclOpExecutor* executor = nullptr;
  CheckUnaryStatus(query(source_descriptor.get(), destination_descriptor.get(),
                         &bytes, &executor),
                   query_name);
  CheckUnaryStatus(launch(UnaryWorkspace(stream, bytes), bytes, executor, stream),
                   launch_name);

  if (inplace) {
    auto output_descriptor = MakeUnaryDescriptor(output);
    bytes = 0;
    executor = nullptr;
    CheckUnaryStatus(aclnnInplaceCopyGetWorkspaceSize(
                         output_descriptor.get(), destination_descriptor.get(),
                         &bytes, &executor),
                     "aclnnInplaceCopyGetWorkspaceSize");
    CheckUnaryStatus(aclnnInplaceCopy(UnaryWorkspace(stream, bytes), bytes,
                                      executor, stream),
                     "aclnnInplaceCopy");
  }
}

}  // namespace infini::ops::ascend

#endif
