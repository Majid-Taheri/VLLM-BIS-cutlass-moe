#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/all.h>
#include <cstdint>

#include "moe_cutlass/config.h"

#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "cutlass/layout/matrix.h"
#include "cutlass/numeric_types.h"
#include "cutlass/util/packed_stride.hpp"
#include "cute/tensor.hpp"

using namespace cute;

// ============================================================================
// Type mapping: CUDA native → CUTLASS
// ============================================================================
template <typename T> struct cutlass_dtype { using type = T; };
template <> struct cutlass_dtype<half> { using type = cutlass::half_t; };
template <> struct cutlass_dtype<nv_bfloat16> { using type = cutlass::bfloat16_t; };

// ============================================================================
// CUTLASS GemmConfiguration for MoE
// ============================================================================
using MoeProblemShape = cutlass::gemm::GroupProblemShape<Shape<int, int, int>>;

template <typename Element, typename KernelConfig>
struct MoeGemmConfig {
  using TileShape = typename KernelConfig::TileShape;
  using ClusterShape = typename KernelConfig::ClusterShape;
  using KernelSchedule = typename KernelConfig::KernelSchedule;
  using EpilogueSchedule = typename KernelConfig::EpilogueSchedule;
  using ElementAccumulator = float;

  static constexpr int AlignmentA = 128 / cutlass::sizeof_bits<Element>::value;
  static constexpr int AlignmentB = 128 / cutlass::sizeof_bits<Element>::value;
  static constexpr int AlignmentC = 128 / cutlass::sizeof_bits<Element>::value;

  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::ColumnMajor;
  using LayoutC = cutlass::layout::RowMajor;
  using LayoutD = cutlass::layout::RowMajor;

  using ArchTag = cutlass::arch::Sm90;
  using OperatorClass = cutlass::arch::OpClassTensorOp;

  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    ArchTag, OperatorClass,
    TileShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAccumulator, ElementAccumulator,
    Element, LayoutC *, AlignmentC,
    Element, LayoutD *, AlignmentC,
    EpilogueSchedule,
    cutlass::epilogue::fusion::LinearCombination<Element, ElementAccumulator>
  >::CollectiveOp;

  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    ArchTag, OperatorClass,
    Element, LayoutA *, AlignmentA,
    Element, LayoutB *, AlignmentB,
    ElementAccumulator,
    TileShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<
      static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
    KernelSchedule
  >::CollectiveOp;

  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
    MoeProblemShape, CollectiveMainloop, CollectiveEpilogue>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

  using StrideA = typename GemmKernel::InternalStrideA;
  using StrideB = typename GemmKernel::InternalStrideB;
  using StrideC = typename GemmKernel::InternalStrideC;
  using StrideD = typename GemmKernel::InternalStrideD;
};

// Instantiate configs for fp16 and bf16
using MoeShrinkFp16  = MoeGemmConfig<cutlass::half_t,     MoeShrinkKernelConfig>;
using MoeShrinkBf16  = MoeGemmConfig<cutlass::bfloat16_t, MoeShrinkKernelConfig>;
using MoeExpandFp16  = MoeGemmConfig<cutlass::half_t,     MoeExpandKernelConfig>;
using MoeExpandBf16  = MoeGemmConfig<cutlass::bfloat16_t, MoeExpandKernelConfig>;

// ============================================================================
// GPU kernel: precompute_moe_gemm_args
//
// Runs on GPU, reads from device-resident tensors only.
// One thread-block per expert.
// CUDA Graph safe: no H↔D memcpy, no host logic.
// ============================================================================
template <typename GemmConfig, typename cutlass_t>
__global__ void precompute_moe_gemm_args(
    typename MoeProblemShape::UnderlyingProblemShape *all_problems,
    cutlass_t **ptr_Y,
    cutlass_t **ptr_X,
    cutlass_t **ptr_W,
    typename GemmConfig::StrideA *stride_X,
    typename GemmConfig::StrideB *stride_W,
    typename GemmConfig::StrideC *stride_C,
    typename GemmConfig::StrideD *stride_Y,
    cutlass_t *x_packed,
    cutlass_t *y_packed,
    int64_t *w_ptr_device,
    int32_t *expert_offsets,
    int32_t *num_tokens_per_expert,
    int d_in,
    int d_out,
    int num_experts)
{
  int expert_id = blockIdx.x;
  if (expert_id >= num_experts) return;

  int m = num_tokens_per_expert[expert_id];
  int k = d_in;
  int n = d_out;
  int start = expert_offsets[expert_id];

  all_problems[expert_id] = {m, n, k};
  ptr_X[expert_id] = x_packed + start * d_in;
  ptr_W[expert_id] = reinterpret_cast<cutlass_t *>(w_ptr_device[expert_id]);
  ptr_Y[expert_id] = y_packed + start * d_out;

  stride_X[expert_id] = cutlass::make_cute_packed_stride(
      typename GemmConfig::StrideA{}, cute::make_shape(m, k, 1));
  stride_W[expert_id] = cutlass::make_cute_packed_stride(
      typename GemmConfig::StrideB{}, cute::make_shape(n, k, 1));
  stride_C[expert_id] = cutlass::make_cute_packed_stride(
      typename GemmConfig::StrideC{}, cute::make_shape(m, n, 1));
  stride_Y[expert_id] = cutlass::make_cute_packed_stride(
      typename GemmConfig::StrideD{}, cute::make_shape(m, n, 1));
}

// ============================================================================
// alloc_from_buf: carve sequential allocations from a pre-allocated buffer
// ============================================================================
template <typename T>
inline T *alloc_from_buf(void **buf, int n) {
  auto *p = (T *)*buf;
  *buf = (void *)(p + n);
  return p;
}

inline void *align_ptr(void *ptr, size_t alignment) {
  uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  uintptr_t aligned = (addr + alignment - 1) & ~(alignment - 1);
  return reinterpret_cast<void *>(aligned);
}

// ============================================================================
// run_moe_packed_kernel: CUTLASS Grouped GEMM launch
//
// CUDA Graph compatible: matches the pattern used by vLLM's FP8 CUTLASS MoE
// (cutlass_group_gemm_caller in grouped_mm_c3x.cuh):
//   - Stack-local GemmOp (created fresh each call)
//   - Fresh workspace via torch::empty (graph pool safe)
//   - Single-shot gemm_op.run(args, workspace, stream)
// ============================================================================
template <typename GemmConfig, typename DType>
bool run_moe_packed_kernel(
    DType *y_packed,
    DType *x_packed,
    int64_t *w_ptr_device,
    int32_t *expert_offsets_padded,
    int32_t *num_tokens_per_expert,
    void *tmp_d,
    int num_experts,
    int d_in,
    int d_out,
    cudaStream_t stream,
    float alpha = 1.0f,
    float beta = 0.0f)
{
  using cutlass_t = typename cutlass_dtype<DType>::type;
  using Gemm = typename GemmConfig::Gemm;
  using StrideA = typename GemmConfig::StrideA;
  using StrideB = typename GemmConfig::StrideB;
  using StrideC = typename GemmConfig::StrideC;
  using StrideD = typename GemmConfig::StrideD;
  using UnderlyingProblemShape = typename MoeProblemShape::UnderlyingProblemShape;

  if (num_experts == 0) return true;

  // ---- Carve arrays from pre-allocated tmp buffer ----
  auto ptr_Y = alloc_from_buf<cutlass_t *>(&tmp_d, num_experts);
  auto ptr_X = alloc_from_buf<cutlass_t *>(&tmp_d, num_experts);
  auto ptr_W = alloc_from_buf<cutlass_t *>(&tmp_d, num_experts);
  auto s_X   = alloc_from_buf<StrideA>(&tmp_d, num_experts);
  auto s_W   = alloc_from_buf<StrideB>(&tmp_d, num_experts);
  auto s_C   = alloc_from_buf<StrideC>(&tmp_d, num_experts);
  auto s_Y   = alloc_from_buf<StrideD>(&tmp_d, num_experts);
  auto all_problems = alloc_from_buf<UnderlyingProblemShape>(&tmp_d, num_experts);

  // DEBUG: Check if LoRA CUTLASS MoE runs inside CUDA graph capture
  {
    cudaStreamCaptureStatus capture_status;
    cudaStreamIsCapturing(stream, &capture_status);
    if (capture_status == cudaStreamCaptureStatusActive) {
      fprintf(stderr, "[DEBUG LORA_CUTLASS_MOE] run_moe_packed_kernel: "
              "INSIDE CUDA graph capture! num_experts=%d d_in=%d d_out=%d\n",
              num_experts, d_in, d_out);
    } else {
      fprintf(stderr, "[DEBUG LORA_CUTLASS_MOE] run_moe_packed_kernel: "
              "NOT inside CUDA graph capture. num_experts=%d d_in=%d d_out=%d\n",
              num_experts, d_in, d_out);
    }
  }

  // ---- GPU-side arg precomputation ----
  precompute_moe_gemm_args<GemmConfig, cutlass_t>
      <<<num_experts, 1, 0, stream>>>(
          all_problems, ptr_Y, ptr_X, ptr_W, s_X, s_W, s_C, s_Y,
          (cutlass_t *)x_packed,
          (cutlass_t *)y_packed,
          w_ptr_device,
          expert_offsets_padded,
          num_tokens_per_expert,
          d_in, d_out, num_experts);

  // ---- CUTLASS Grouped GEMM ----
  // Match the EXACT pattern from vLLM's FP8 CUTLASS MoE
  // (cutlass_group_gemm_caller in grouped_mm_c3x.cuh):
  // Stack-local hw_info, stack-local args, stack-local gemm_op,
  // fresh workspace allocation, single-shot run(args, workspace, stream).
  static const cutlass::KernelHardwareInfo hw_info = [] {
    cutlass::KernelHardwareInfo info;
    cudaGetDevice(&info.device_id);
    info.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(
        info.device_id);
    return info;
  }();

  typename Gemm::Arguments args{
    cutlass::gemm::GemmUniversalMode::kGrouped,
    {num_experts, all_problems, nullptr},
    {(const cutlass_t **)ptr_X, s_X, (const cutlass_t **)ptr_W, s_W},
    {{alpha, beta}, (const cutlass_t **)ptr_Y, s_C, ptr_Y, s_Y},
    hw_info
  };

  Gemm gemm_op;
  if (gemm_op.can_implement(args) != cutlass::Status::kSuccess) {
    return false;
  }

  // Fresh workspace allocation — during CUDA graph capture, this allocates
  // from the graph's private memory pool. The address is deterministic
  // within a given graph capture. This is the same pattern used by vLLM's
  // FP8 CUTLASS MoE which works with CUDA graphs.
  size_t workspace_size = gemm_op.get_workspace_size(args);
  auto workspace_options = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
  auto workspace = torch::empty(workspace_size, workspace_options);

  // Single-shot run: initialize + launch in one call.
  // The args struct lives on the stack — same as FP8 CUTLASS MoE path.
  cutlass::Status status = gemm_op.run(args, workspace.data_ptr(), stream);
  if (status != cutlass::Status::kSuccess) {
    return false;
  }

  return true;
}

// ============================================================================
// Compute required tmp buffer size
// ============================================================================
size_t moe_cutlass_tmp_size(int num_experts, size_t max_gemm_workspace) {
  constexpr size_t per_expert =
      sizeof(void *) * 3 +
      sizeof(typename MoeShrinkFp16::StrideA) * 4 +
      sizeof(typename MoeProblemShape::UnderlyingProblemShape);
  return per_expert * num_experts + max_gemm_workspace;
}

// ============================================================================
// PyTorch entry points
// ============================================================================
void dispatch_moe_shrink_packed(torch::Tensor y_packed,
                                torch::Tensor x_packed,
                                torch::Tensor expert_offsets_padded,
                                torch::Tensor num_tokens_per_expert,
                                torch::Tensor w_ptr,
                                torch::Tensor s,
                                torch::Tensor tmp)
{
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  TORCH_CHECK(y_packed.is_cuda() && x_packed.is_cuda(), "Tensors must be on CUDA");
  TORCH_CHECK(y_packed.is_contiguous() && x_packed.is_contiguous(), "Must be contiguous");
  TORCH_CHECK(w_ptr.is_cuda() && w_ptr.scalar_type() == at::kLong, "w_ptr must be int64 CUDA");

  int num_experts = num_tokens_per_expert.size(0);
  int d_in  = x_packed.size(1);
  int d_out = y_packed.size(1);

  bool ok = false;
  if (x_packed.scalar_type() == at::kHalf) {
    ok = run_moe_packed_kernel<MoeShrinkFp16, half>(
        (half *)y_packed.data_ptr(), (half *)x_packed.data_ptr(),
        (int64_t *)w_ptr.data_ptr(),
        (int32_t *)expert_offsets_padded.data_ptr(),
        (int32_t *)num_tokens_per_expert.data_ptr(),
        tmp.data_ptr(), num_experts, d_in, d_out, stream);
  } else if (x_packed.scalar_type() == at::kBFloat16) {
    ok = run_moe_packed_kernel<MoeShrinkBf16, nv_bfloat16>(
        (nv_bfloat16 *)y_packed.data_ptr(), (nv_bfloat16 *)x_packed.data_ptr(),
        (int64_t *)w_ptr.data_ptr(),
        (int32_t *)expert_offsets_padded.data_ptr(),
        (int32_t *)num_tokens_per_expert.data_ptr(),
        tmp.data_ptr(), num_experts, d_in, d_out, stream);
  } else {
    TORCH_CHECK(false, "Unsupported dtype: ", x_packed.scalar_type());
  }
  TORCH_CHECK(ok, "CUTLASS MoE shrink packed kernel failed");
}

void dispatch_moe_expand_packed(torch::Tensor y_packed,
                                torch::Tensor x_packed,
                                torch::Tensor expert_offsets_padded,
                                torch::Tensor num_tokens_per_expert,
                                torch::Tensor w_ptr,
                                torch::Tensor s,
                                torch::Tensor tmp)
{
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  TORCH_CHECK(y_packed.is_cuda() && x_packed.is_cuda(), "Tensors must be on CUDA");
  TORCH_CHECK(y_packed.is_contiguous() && x_packed.is_contiguous(), "Must be contiguous");
  TORCH_CHECK(w_ptr.is_cuda() && w_ptr.scalar_type() == at::kLong, "w_ptr must be int64 CUDA");

  int num_experts = num_tokens_per_expert.size(0);
  int d_in  = x_packed.size(1);
  int d_out = y_packed.size(1);

  bool ok = false;
  if (x_packed.scalar_type() == at::kHalf) {
    ok = run_moe_packed_kernel<MoeExpandFp16, half>(
        (half *)y_packed.data_ptr(), (half *)x_packed.data_ptr(),
        (int64_t *)w_ptr.data_ptr(),
        (int32_t *)expert_offsets_padded.data_ptr(),
        (int32_t *)num_tokens_per_expert.data_ptr(),
        tmp.data_ptr(), num_experts, d_in, d_out, stream);
  } else if (x_packed.scalar_type() == at::kBFloat16) {
    ok = run_moe_packed_kernel<MoeExpandBf16, nv_bfloat16>(
        (nv_bfloat16 *)y_packed.data_ptr(), (nv_bfloat16 *)x_packed.data_ptr(),
        (int64_t *)w_ptr.data_ptr(),
        (int32_t *)expert_offsets_padded.data_ptr(),
        (int32_t *)num_tokens_per_expert.data_ptr(),
        tmp.data_ptr(), num_experts, d_in, d_out, stream);
  } else {
    TORCH_CHECK(false, "Unsupported dtype: ", x_packed.scalar_type());
  }
  TORCH_CHECK(ok, "CUTLASS MoE expand packed kernel failed");
}

void dispatch_moe_expand_packed_add(torch::Tensor y_packed,
                                    torch::Tensor x_packed,
                                    torch::Tensor expert_offsets_padded,
                                    torch::Tensor num_tokens_per_expert,
                                    torch::Tensor w_ptr,
                                    torch::Tensor s,
                                    torch::Tensor tmp,
                                    double alpha)
{
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  TORCH_CHECK(y_packed.is_cuda() && x_packed.is_cuda(), "Tensors must be on CUDA");
  TORCH_CHECK(y_packed.is_contiguous() && x_packed.is_contiguous(), "Must be contiguous");
  TORCH_CHECK(w_ptr.is_cuda() && w_ptr.scalar_type() == at::kLong, "w_ptr must be int64 CUDA");

  int num_experts = num_tokens_per_expert.size(0);
  int d_in  = x_packed.size(1);
  int d_out = y_packed.size(1);
  float alpha_f = static_cast<float>(alpha);

  bool ok = false;
  if (x_packed.scalar_type() == at::kHalf) {
    ok = run_moe_packed_kernel<MoeExpandFp16, half>(
        (half *)y_packed.data_ptr(), (half *)x_packed.data_ptr(),
        (int64_t *)w_ptr.data_ptr(),
        (int32_t *)expert_offsets_padded.data_ptr(),
        (int32_t *)num_tokens_per_expert.data_ptr(),
        tmp.data_ptr(), num_experts, d_in, d_out, stream,
        alpha_f, 1.0f);
  } else if (x_packed.scalar_type() == at::kBFloat16) {
    ok = run_moe_packed_kernel<MoeExpandBf16, nv_bfloat16>(
        (nv_bfloat16 *)y_packed.data_ptr(), (nv_bfloat16 *)x_packed.data_ptr(),
        (int64_t *)w_ptr.data_ptr(),
        (int32_t *)expert_offsets_padded.data_ptr(),
        (int32_t *)num_tokens_per_expert.data_ptr(),
        tmp.data_ptr(), num_experts, d_in, d_out, stream,
        alpha_f, 1.0f);
  } else {
    TORCH_CHECK(false, "Unsupported dtype: ", x_packed.scalar_type());
  }
  TORCH_CHECK(ok, "CUTLASS MoE expand packed add kernel failed");
}