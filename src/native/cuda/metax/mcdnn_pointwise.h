#ifndef INFINI_OPS_METAX_MCDNN_POINTWISE_H_
#define INFINI_OPS_METAX_MCDNN_POINTWISE_H_

#if __has_include(<mcdnn/mcdnn.h>)
#include <mcdnn/mcdnn.h>
#elif __has_include(<mcdnn.h>)
#include <mcdnn.h>
#elif __has_include(<mcdnn/mcdnn_ops_infer.h>)
#include <mcdnn/mcdnn_ops_infer.h>
#else
#include <mcdnn_ops_infer.h>
#endif

#include <cuda_runtime.h>

#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/ops/pointwise/contiguous.h"

namespace infini::ops::metax_pointwise {

inline constexpr auto kDevice = Device::Type::kMetax;
inline constexpr float kOne = 1.0f;
inline constexpr float kZero = 0.0f;

inline void Check(mcdnnStatus_t status, const char* operation) {
  if (status != MCDNN_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(operation) + ": " +
                             mcdnnGetErrorString(status));
  }
}

inline void Check(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

template <typename Desc, auto Create, auto Destroy>
class Descriptor {
 public:
  Descriptor() { Check(Create(&desc_), "creating an mcDNN descriptor"); }
  ~Descriptor() { Destroy(desc_); }

  Descriptor(const Descriptor&) = delete;
  Descriptor& operator=(const Descriptor&) = delete;

  Desc get() const { return desc_; }

 private:
  Desc desc_{};
};

class DeviceScope {
 public:
  explicit DeviceScope(int device) {
    Check(cudaGetDevice(&previous_), "getting the current MACA device");
    if (previous_ != device) {
      Check(cudaSetDevice(device), "selecting the MACA device");
      restore_ = true;
    }
  }

  ~DeviceScope() {
    if (restore_) cudaSetDevice(previous_);
  }

  DeviceScope(const DeviceScope&) = delete;
  DeviceScope& operator=(const DeviceScope&) = delete;

 private:
  int previous_{};
  bool restore_{};
};

class DeviceResources {
 public:
  explicit DeviceResources(int device) : device_(device) {
    Check(mcdnnCreate(&handle_), "mcdnnCreate");
  }

  ~DeviceResources() {
    int previous;
    if (cudaGetDevice(&previous) != cudaSuccess) return;
    if (previous != device_ && cudaSetDevice(device_) != cudaSuccess) return;
    mcdnnDestroy(handle_);
    if (previous != device_) cudaSetDevice(previous);
  }

  DeviceResources(const DeviceResources&) = delete;
  DeviceResources& operator=(const DeviceResources&) = delete;

  mcdnnHandle_t handle() const { return handle_; }

 private:
  int device_;
  mcdnnHandle_t handle_{};
};

class Context {
 public:
  Context(int device, void* stream)
      : device_(device),
        stream_(static_cast<cudaStream_t>(stream)),
        resources_(GetResources(device)) {
    Check(mcdnnSetStream(handle(), reinterpret_cast<mcStream_t>(stream_)),
          "mcdnnSetStream");
  }

  mcdnnHandle_t handle() const { return resources_.handle(); }

 private:
  static DeviceResources& GetResources(int device) {
    thread_local std::unordered_map<int, std::unique_ptr<DeviceResources>>
        resources;
    auto& entry = resources[device];
    if (!entry) entry = std::make_unique<DeviceResources>(device);
    return *entry;
  }

  DeviceScope device_;
  cudaStream_t stream_;
  DeviceResources& resources_;
};

using TensorDesc =
    Descriptor<mcdnnTensorDescriptor_t, mcdnnCreateTensorDescriptor,
               mcdnnDestroyTensorDescriptor>;
using OpDesc =
    Descriptor<mcdnnOpTensorDescriptor_t, mcdnnCreateOpTensorDescriptor,
               mcdnnDestroyOpTensorDescriptor>;
using ActivationDesc =
    Descriptor<mcdnnActivationDescriptor_t, mcdnnCreateActivationDescriptor,
               mcdnnDestroyActivationDescriptor>;

inline bool Fits(const Tensor& tensor) {
  return tensor.numel() <=
         static_cast<std::size_t>(std::numeric_limits<int>::max());
}

inline void SetTensor(const TensorDesc& desc, DataType dtype, int size) {
  const auto native_type =
      dtype == DataType::kFloat32 ? MCDNN_DATA_FLOAT : MCDNN_DATA_BFLOAT16;
  Check(mcdnnSetTensor4dDescriptor(desc.get(), MCDNN_TENSOR_NCHW, native_type,
                                   1, 1, 1, size),
        "mcdnnSetTensor4dDescriptor");
}

inline void RequireStorage(const Tensor& input, const Tensor& output) {
  if (!input.data() || !output.data()) {
    throw std::invalid_argument("mcDNN pointwise requires allocated storage");
  }
}

class Binary {
 public:
  Binary(mcdnnHandle_t handle, DataType input_type, DataType output_type,
         int size, int other_size)
      : handle_(handle) {
    SetTensor(input_, input_type, size);
    SetTensor(other_, input_type, other_size);
    SetTensor(output_, output_type, size);
  }

  void Run(mcdnnOpTensorOp_t operation, const void* input, const void* other,
           void* output, mcdnnNanPropagation_t nan = MCDNN_NOT_PROPAGATE_NAN,
           float scale = kOne) {
    Check(
        mcdnnSetOpTensorDescriptor(op_.get(), operation, MCDNN_DATA_FLOAT, nan),
        "mcdnnSetOpTensorDescriptor");
    Check(mcdnnOpTensor(handle_, op_.get(), &scale, input_.get(), input, &scale,
                        other_.get(), other, &kZero, output_.get(), output),
          "mcdnnOpTensor");
  }

 private:
  mcdnnHandle_t handle_;
  TensorDesc input_;
  TensorDesc other_;
  TensorDesc output_;
  OpDesc op_;
};

}  // namespace infini::ops::metax_pointwise

#endif
