#ifndef INFINI_OPS_ASCEND_GEMM_KERNEL_H_
#define INFINI_OPS_ASCEND_GEMM_KERNEL_H_

#include <stdexcept>
#include <string>
#include <tuple>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_addmm.h"
#include "aclnnop/aclnn_baddbmm.h"
#include "base/gemm.h"
#include "native/ascend/common.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<Gemm, Device::Type::kAscend> : public Gemm {
 public:
  template <typename... Tail>
  static bool supports(const Config& config, const Tensor a, const Tensor b,
                       const Tail&... tail) {
    static_assert(sizeof...(Tail) == 1 || sizeof...(Tail) == 6);
    const auto& y = std::get<sizeof...(Tail) - 1>(std::tie(tail...));
    if (!GemmConfig::SupportsMetadata(config, a, b, y)) return false;
    if (GemmConfig::PrecisionFrom(config) != GemmConfig::Fp32Precision::FullFp32) {
      return true;
    }
    return (y.ndim() == 2 || y.ndim() == 3) && a.ndim() == y.ndim() &&
           b.ndim() == y.ndim() && a.device() == b.device() && a.device() == y.device() &&
           (y.ndim() != 3 || (a.size(0) == y.size(0) && b.size(0) == y.size(0)));
  }

  Operator(const Tensor a, const Tensor b, const std::optional<Tensor> c,
           std::optional<float> alpha, std::optional<float> beta,
           std::optional<int> trans_a, std::optional<int> trans_b, Tensor y)
      : Gemm(a, b, c, alpha, beta, trans_a, trans_b, y),
        batched_{batch_count_ > 1 || (a.ndim() == 3 && b.ndim() == 3 && y.ndim() == 3)},
        alpha_val_{alpha.value_or(1.0f)},
        beta_val_{0.0f},
        self_cache_(y),
        a_cache_(a, trans_a_),
        b_cache_(b, trans_b_),
        out_cache_(y) {
    alpha_scalar_ = aclCreateScalar(&alpha_val_, ACL_FLOAT);
    beta_scalar_ = aclCreateScalar(&beta_val_, ACL_FLOAT);
  }

  Operator(const Tensor a, const Tensor b, Tensor y)
      : Operator{a,
                 b,
                 std::nullopt,
                 std::nullopt,
                 std::nullopt,
                 std::nullopt,
                 std::nullopt,
                 y} {}

  using Gemm::operator();

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;

    // Null cached descriptors — see `AclTensorCache::release()`.
    self_cache_.release();
    a_cache_.release();
    b_cache_.release();
    out_cache_.release();

    if (alpha_scalar_) aclDestroyScalar(alpha_scalar_);
    if (beta_scalar_) aclDestroyScalar(beta_scalar_);
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor a, const Tensor b, const std::optional<Tensor> c,
                  std::optional<float> alpha, std::optional<float> beta,
                  std::optional<int> trans_a, std::optional<int> trans_b,
                  Tensor y) const override {
    static_cast<void>(EffectiveBeta(c, beta));
    auto stream = static_cast<aclrtStream>(stream_);

    auto t_self = self_cache_.get(y.data());
    auto t_a = a_cache_.get(const_cast<void*>(a.data()));
    auto t_b = b_cache_.get(const_cast<void*>(b.data()));
    auto t_out = out_cache_.get(y.data());
    // CANN's KEEP_DTYPE mode preserves FP32 for the FullFp32 provider contract.
    constexpr int8_t keep_dtype = 0;

    if (!executor_) {
      if (batched_) {
        CheckStatus(aclnnBaddbmmGetWorkspaceSize(t_self, t_a, t_b, beta_scalar_,
                                                 alpha_scalar_, t_out, keep_dtype,
                                                 &ws_size_, &executor_),
                    "aclnnBaddbmmGetWorkspaceSize");
      } else {
        CheckStatus(aclnnAddmmGetWorkspaceSize(t_self, t_a, t_b, beta_scalar_,
                                               alpha_scalar_, t_out, keep_dtype,
                                               &ws_size_, &executor_),
                    "aclnnAddmmGetWorkspaceSize");
      }
      aclSetAclOpExecutorRepeatable(executor_);
    } else {
      aclSetInputTensorAddr(executor_, 0, t_self, y.data());
      aclSetInputTensorAddr(executor_, 1, t_a, const_cast<void*>(a.data()));
      aclSetInputTensorAddr(executor_, 2, t_b, const_cast<void*>(b.data()));
      aclSetOutputTensorAddr(executor_, 0, t_out, y.data());
    }

    auto& arena = ascend::GetWorkspacePool().Ensure(stream, ws_size_);

    if (batched_) {
      CheckStatus(aclnnBaddbmm(arena.buf, ws_size_, executor_, stream), "aclnnBaddbmm");
    } else {
      CheckStatus(aclnnAddmm(arena.buf, ws_size_, executor_, stream), "aclnnAddmm");
    }
  }

 private:
  static void CheckStatus(int64_t status, const char* api) {
    if (status != ACL_SUCCESS) {
      throw std::runtime_error(std::string(api) + " failed with ACL status " +
                               std::to_string(status));
    }
  }

  bool batched_;

  float alpha_val_;

  float beta_val_;

  aclScalar* alpha_scalar_ = nullptr;

  aclScalar* beta_scalar_ = nullptr;

  mutable ascend::AclTensorCache self_cache_;

  mutable ascend::AclTensorCache a_cache_;

  mutable ascend::AclTensorCache b_cache_;

  mutable ascend::AclTensorCache out_cache_;

  mutable aclOpExecutor* executor_ = nullptr;

  mutable uint64_t ws_size_ = 0;
};

}  // namespace infini::ops

#endif
