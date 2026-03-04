#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/all.h>
#include <cstdint>
#include <unordered_map>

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
// Type mapping: CUDA native -> CUTLASS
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
// GPU kernel: fused_moe_lora_prepare
// Fuses 5 small tensor ops into 1 kernel launch:
//   permuted_idx.fill_(max_padded)
//   m_indices.fill_(-1)
//   topk_ids_i32.copy_(topk_ids_2d[:num_tokens])
//   expert_offsets_i32.copy_(expert_first_token_offset[:E+1])
//   num_tokens_per_expert = expert_offsets_i32[1:E+1] - expert_offsets_i32[:E]
// Called BEFORE moe_permute (for fill+copy) and AFTER moe_permute (for CSR).
// Split into two phases via `phase` parameter:
//   phase=0: pre-permute (fill + copy)
//   phase=1: post-permute (CSR offset derive)
// ============================================================================
__global__ void fused_moe_lora_prepare_pre(
    int32_t *permuted_idx,
    int32_t *m_indices,
    int32_t *topk_ids_i32,
    const int32_t *topk_ids_src,
    int max_padded,
    int num_tokens_topk)       // num_tokens * top_k for topk copy
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;

  // Fill permuted_idx with max_padded
  if (idx < max_padded) {
    permuted_idx[idx] = max_padded;
    m_indices[idx] = -1;
  }

  // Copy topk_ids (only for valid range)
  if (idx < num_tokens_topk) {
    topk_ids_i32[idx] = topk_ids_src[idx];
  }
}

__global__ void fused_moe_lora_prepare_post(
    int32_t *expert_offsets_i32,
    int32_t *num_tokens_per_expert,
    const int64_t *expert_first_token_offset,
    int num_experts)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;

  // Copy int64 offsets to int32 (E+1 elements)
  if (idx <= num_experts) {
    expert_offsets_i32[idx] = (int32_t)expert_first_token_offset[idx];
  }

  // Derive per-expert token counts (E elements)
  if (idx < num_experts) {
    int32_t start = (int32_t)expert_first_token_offset[idx];
    int32_t end = (int32_t)expert_first_token_offset[idx + 1];
    num_tokens_per_expert[idx] = end - start;
  }
}

// PyTorch entry points for fused prepare kernels
void dispatch_moe_lora_prepare_pre(
    torch::Tensor permuted_idx,
    torch::Tensor m_indices,
    torch::Tensor topk_ids_i32,
    torch::Tensor topk_ids_src,
    int64_t max_padded,
    int64_t num_tokens_topk)
{
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  int max_n = std::max((int)max_padded, (int)num_tokens_topk);
  int threads = 256;
  int blocks = (max_n + threads - 1) / threads;
  fused_moe_lora_prepare_pre<<<blocks, threads, 0, stream>>>(
      (int32_t*)permuted_idx.data_ptr(),
      (int32_t*)m_indices.data_ptr(),
      (int32_t*)topk_ids_i32.data_ptr(),
      (const int32_t*)topk_ids_src.data_ptr(),
      (int)max_padded, (int)num_tokens_topk);
}

void dispatch_moe_lora_prepare_post(
    torch::Tensor expert_offsets_i32,
    torch::Tensor num_tokens_per_expert,
    torch::Tensor expert_first_token_offset,
    int64_t num_experts)
{
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  int threads = 256;
  int blocks = ((int)num_experts + 1 + threads - 1) / threads;
  fused_moe_lora_prepare_post<<<blocks, threads, 0, stream>>>(
      (int32_t*)expert_offsets_i32.data_ptr(),
      (int32_t*)num_tokens_per_expert.data_ptr(),
      (const int64_t*)expert_first_token_offset.data_ptr(),
      (int)num_experts);
}

// ============================================================================
// GPU kernel: precompute_moe_gemm_args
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
// alloc_from_buf / align_buf
// ============================================================================
template <typename T>
inline T *alloc_from_buf(void **buf, int n) {
  auto *p = (T *)*buf;
  *buf = (void *)(p + n);
  return p;
}

inline void *align_buf(void **buf, size_t alignment) {
  uintptr_t addr = reinterpret_cast<uintptr_t>(*buf);
  uintptr_t aligned = (addr + alignment - 1) & ~(alignment - 1);
  *buf = reinterpret_cast<void *>(aligned);
  return *buf;
}

// ============================================================================
// Per-workspace initialization tracking for Approach B.
// Key = tmp buffer data_ptr. Each MoE layer has unique tmp buffer.
// ============================================================================
static thread_local std::unordered_map<uintptr_t, bool> g_workspace_initialized;

// ============================================================================
// run_moe_packed_kernel: Approach B -- CUDA Graph compatible
//
// First call (warmup, eager):
//   gemm_op.initialize(args, workspace, stream)
//     -> GemmKernel::initialize_workspace()  [sets up barriers - NOT graph safe]
//     -> params_ = GemmKernel::to_underlying_arguments()
//     -> cudaFuncSetAttribute for smem
//   gemm_op.run(gemm_op.params(), stream)
//     -> just kernel launch
//
// Subsequent calls (graph capture + replay):
//   params = GemmKernel::to_underlying_arguments(args, workspace)
//     -> host-only computation, builds Params with stable device pointers
//   gemm_op.run(params, stream)
//     -> just kernel launch (the only thing recorded in the graph)
//
// NO initialize_workspace() during capture/replay.
// NO cudaMemcpyAsync from host stack during capture/replay.
// NO torch::empty in hot path.
// ============================================================================
template <typename GemmConfig, typename DType>
bool run_moe_packed_kernel(
    DType *y_packed,
    DType *x_packed,
    int64_t *w_ptr_device,
    int32_t *expert_offsets_padded,
    int32_t *num_tokens_per_expert,
    void *tmp_d,
    size_t tmp_size_bytes,
    int num_experts,
    int d_in,
    int d_out,
    cudaStream_t stream,
    float alpha = 1.0f,
    float beta = 0.0f)
{
  using cutlass_t = typename cutlass_dtype<DType>::type;
  using Gemm = typename GemmConfig::Gemm;
  using GemmKernel = typename GemmConfig::GemmKernel;
  using Params = typename GemmKernel::Params;
  using StrideA = typename GemmConfig::StrideA;
  using StrideB = typename GemmConfig::StrideB;
  using StrideC = typename GemmConfig::StrideC;
  using StrideD = typename GemmConfig::StrideD;
  using UnderlyingProblemShape = typename MoeProblemShape::UnderlyingProblemShape;

  if (num_experts == 0) return true;

  uintptr_t tmp_key = reinterpret_cast<uintptr_t>(tmp_d);
  void *buf_cursor = tmp_d;

  // Carve arrays from pre-allocated tmp buffer (fixed addresses)
  auto ptr_Y = alloc_from_buf<cutlass_t *>(&buf_cursor, num_experts);
  auto ptr_X = alloc_from_buf<cutlass_t *>(&buf_cursor, num_experts);
  auto ptr_W = alloc_from_buf<cutlass_t *>(&buf_cursor, num_experts);
  auto s_X   = alloc_from_buf<StrideA>(&buf_cursor, num_experts);
  auto s_W   = alloc_from_buf<StrideB>(&buf_cursor, num_experts);
  auto s_C   = alloc_from_buf<StrideC>(&buf_cursor, num_experts);
  auto s_Y   = alloc_from_buf<StrideD>(&buf_cursor, num_experts);
  auto all_problems = alloc_from_buf<UnderlyingProblemShape>(&buf_cursor, num_experts);

  // Align and carve GEMM workspace (for barriers etc.)
  align_buf(&buf_cursor, 256);
  void *gemm_workspace = buf_cursor;
  uintptr_t ws_start = reinterpret_cast<uintptr_t>(gemm_workspace);
  uintptr_t buf_end = reinterpret_cast<uintptr_t>(tmp_d) + tmp_size_bytes;
  size_t available_workspace = (buf_end > ws_start) ? (buf_end - ws_start) : 0;

  // GPU-side arg precomputation -- runs every call, graph-safe
  precompute_moe_gemm_args<GemmConfig, cutlass_t>
      <<<num_experts, 1, 0, stream>>>(
          all_problems, ptr_Y, ptr_X, ptr_W, s_X, s_W, s_C, s_Y,
          (cutlass_t *)x_packed, (cutlass_t *)y_packed,
          w_ptr_device, expert_offsets_padded, num_tokens_per_expert,
          d_in, d_out, num_experts);

  // Cached hw_info (no cudaGetDevice in hot path)
  static const cutlass::KernelHardwareInfo hw_info = [] {
    cutlass::KernelHardwareInfo info;
    cudaGetDevice(&info.device_id);
    info.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(
        info.device_id);
    return info;
  }();

  // Build Arguments on host stack -- all device pointers are stable (from tmp_d)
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

  size_t needed_workspace = gemm_op.get_workspace_size(args);
  TORCH_CHECK(available_workspace >= needed_workspace,
      "CUTLASS MoE: tmp buffer too small. Need ", needed_workspace,
      " bytes, have ", available_workspace);

  // ---- Approach B: split initialize vs run ----
  auto it = g_workspace_initialized.find(tmp_key);
  bool first_call = (it == g_workspace_initialized.end() || !it->second);

  if (first_call) {
    // FIRST CALL (warmup, eager mode — NOT inside graph capture):
    // Use convenience run(args, workspace, stream) which internally does:
    //   1. initialize_workspace() -- barrier setup (NOT graph safe, OK in eager)
    //   2. params_ = to_underlying_arguments() -- builds Params
    //   3. cudaFuncSetAttribute for shared memory
    //   4. kernel launch
    cutlass::Status status = gemm_op.run(args, gemm_workspace, stream);
    if (status != cutlass::Status::kSuccess) {
      return false;
    }
    g_workspace_initialized[tmp_key] = true;
  } else {
    // SUBSEQUENT CALLS (graph capture + replay):
    // Skip initialize_workspace() entirely -- barriers already set up.
    // Just rebuild Params (host-only, no CUDA ops) and launch kernel.
    //
    // to_underlying_arguments() builds a Params struct on the host stack
    // containing device pointers from our stable tmp_d buffer.
    // run(params) launches the kernel -- THIS is what gets recorded in the graph.
    // On replay, the kernel re-reads from the fixed device addresses where
    // precompute_moe_gemm_args has deposited fresh data.
    typename Gemm::Params params = GemmKernel::to_underlying_arguments(args, gemm_workspace);
    cutlass::Status run_status = gemm_op.run(params, stream);
    if (run_status != cutlass::Status::kSuccess) {
      return false;
    }
  }

  return true;
}

// ============================================================================
// GPU kernel: precompute_moe_gemm_args_splitk
// Generates num_experts * split_k sub-problems for split-K grouped GEMM.
// Each sub-problem handles K/split_k of the K dimension.
// Output goes to a float32 temp buffer (splitk_buf) for later reduction.
// ============================================================================
template <typename GemmConfig, typename cutlass_t>
__global__ void precompute_moe_gemm_args_splitk(
    typename MoeProblemShape::UnderlyingProblemShape *all_problems,
    cutlass_t **ptr_Y,
    cutlass_t **ptr_X,
    cutlass_t **ptr_W,
    typename GemmConfig::StrideA *stride_X,
    typename GemmConfig::StrideB *stride_W,
    typename GemmConfig::StrideC *stride_C,
    typename GemmConfig::StrideD *stride_Y,
    cutlass_t *x_packed,
    cutlass_t *splitk_buf,      // float-casted as cutlass_t* for CUTLASS API
    int64_t *w_ptr_device,
    int32_t *expert_offsets,
    int32_t *num_tokens_per_expert,
    int d_in,
    int d_out,
    int num_experts,
    int split_k,
    int max_M_padded)
{
  int idx = blockIdx.x;
  if (idx >= num_experts * split_k) return;

  int expert_id = idx / split_k;
  int k_slice = idx % split_k;

  int m = num_tokens_per_expert[expert_id];
  int k_full = d_in;
  int k_per_slice = k_full / split_k;
  int k_offset = k_slice * k_per_slice;
  // Last slice gets remainder
  int k_this = (k_slice == split_k - 1) ? (k_full - k_offset) : k_per_slice;
  int n = d_out;
  int start = expert_offsets[expert_id];

  all_problems[idx] = {m, n, k_this};

  // Input: same rows, but columns offset by k_offset
  // A is RowMajor [M, K_full] — we read k_this columns starting at k_offset
  ptr_X[idx] = x_packed + (int64_t)start * d_in + k_offset;

  // Weight: same expert weight, but row-offset by k_offset
  // B is ColumnMajor [N, K_full] — offset by k_offset rows
  ptr_W[idx] = reinterpret_cast<cutlass_t *>(w_ptr_device[expert_id]) + k_offset;

  // Output: write to splitk temp buffer at [idx * max_M_padded * d_out]
  ptr_Y[idx] = splitk_buf + (int64_t)idx * max_M_padded * d_out;

  // Strides: A stride must be FULL d_in (not k_this) because we read a
  // sub-range of columns from a matrix with full row stride.
  stride_X[idx] = cutlass::make_cute_packed_stride(
      typename GemmConfig::StrideA{}, cute::make_shape(m, d_in, 1));
  // B stride must be FULL k_full
  stride_W[idx] = cutlass::make_cute_packed_stride(
      typename GemmConfig::StrideB{}, cute::make_shape(n, k_full, 1));
  // C and D strides use d_out (the output slice dimensions)
  stride_C[idx] = cutlass::make_cute_packed_stride(
      typename GemmConfig::StrideC{}, cute::make_shape(m, n, 1));
  stride_Y[idx] = cutlass::make_cute_packed_stride(
      typename GemmConfig::StrideD{}, cute::make_shape(m, n, 1));
}

// ============================================================================
// GPU kernel: splitk_reduction
// Reduces split-K partial results from float32 splitk_buf into the final
// output tensor (in the model's native dtype).
// ============================================================================
template <typename T>
__global__ void splitk_reduction(
    T *output,                    // [total_tokens, d_out] — final output
    const T *partials,            // [num_experts * split_k * max_M_padded * d_out]
    const int32_t *expert_offsets,
    const int32_t *num_tokens_per_expert,
    int num_experts,
    int split_k,
    int max_M_padded,
    int d_out)
{
  // Each block handles one expert
  int expert_id = blockIdx.x;
  if (expert_id >= num_experts) return;

  int m = num_tokens_per_expert[expert_id];
  int start = expert_offsets[expert_id];

  int total_elems = m * d_out;
  for (int i = threadIdx.x + blockIdx.y * blockDim.x;
       i < total_elems;
       i += blockDim.x * gridDim.y) {
    int row = i / d_out;
    int col = i % d_out;

    float sum = 0.0f;
    for (int s = 0; s < split_k; s++) {
      int64_t partial_idx = ((int64_t)(expert_id * split_k + s)) * max_M_padded * d_out
                            + (int64_t)row * d_out + col;
      sum += (float)partials[partial_idx];
    }

    int64_t out_idx = ((int64_t)(start + row)) * d_out + col;
    output[out_idx] = (T)sum;
  }
}

// ============================================================================
// run_moe_packed_kernel_splitk: Split-K variant of run_moe_packed_kernel
//
// Creates num_experts * split_k sub-problems, writes to splitk_buf,
// then launches reduction kernel.
// Uses Approach B (initialize/run split) for CUDA graph safety.
// ============================================================================
template <typename GemmConfig, typename DType>
bool run_moe_packed_kernel_splitk(
    DType *y_packed,                    // final output
    DType *x_packed,                    // input
    int64_t *w_ptr_device,
    int32_t *expert_offsets_padded,
    int32_t *num_tokens_per_expert,
    DType *splitk_buf,                  // pre-allocated [E*split_k*max_M_padded*d_out]
    void *tmp_d,
    size_t tmp_size_bytes,
    int num_experts,
    int d_in,
    int d_out,
    int split_k,
    int max_M_padded,
    cudaStream_t stream)
{
  using cutlass_t = typename cutlass_dtype<DType>::type;
  using Gemm = typename GemmConfig::Gemm;
  using GemmKernel = typename GemmConfig::GemmKernel;
  using Params = typename GemmKernel::Params;
  using StrideA = typename GemmConfig::StrideA;
  using StrideB = typename GemmConfig::StrideB;
  using StrideC = typename GemmConfig::StrideC;
  using StrideD = typename GemmConfig::StrideD;
  using UnderlyingProblemShape = typename MoeProblemShape::UnderlyingProblemShape;

  if (num_experts == 0) return true;

  int total_problems = num_experts * split_k;
  uintptr_t tmp_key = reinterpret_cast<uintptr_t>(tmp_d);
  void *buf_cursor = tmp_d;

  // Carve arrays from pre-allocated tmp buffer for total_problems sub-problems
  auto ptr_Y = alloc_from_buf<cutlass_t *>(&buf_cursor, total_problems);
  auto ptr_X = alloc_from_buf<cutlass_t *>(&buf_cursor, total_problems);
  auto ptr_W = alloc_from_buf<cutlass_t *>(&buf_cursor, total_problems);
  auto s_X   = alloc_from_buf<StrideA>(&buf_cursor, total_problems);
  auto s_W   = alloc_from_buf<StrideB>(&buf_cursor, total_problems);
  auto s_C   = alloc_from_buf<StrideC>(&buf_cursor, total_problems);
  auto s_Y   = alloc_from_buf<StrideD>(&buf_cursor, total_problems);
  auto all_problems = alloc_from_buf<UnderlyingProblemShape>(&buf_cursor, total_problems);

  // Align and carve GEMM workspace
  align_buf(&buf_cursor, 256);
  void *gemm_workspace = buf_cursor;
  uintptr_t ws_start = reinterpret_cast<uintptr_t>(gemm_workspace);
  uintptr_t buf_end = reinterpret_cast<uintptr_t>(tmp_d) + tmp_size_bytes;
  size_t available_workspace = (buf_end > ws_start) ? (buf_end - ws_start) : 0;

  // GPU-side arg precomputation — runs every call, graph-safe
  precompute_moe_gemm_args_splitk<GemmConfig, cutlass_t>
      <<<total_problems, 1, 0, stream>>>(
          all_problems, ptr_Y, ptr_X, ptr_W, s_X, s_W, s_C, s_Y,
          (cutlass_t *)x_packed, (cutlass_t *)splitk_buf,
          w_ptr_device, expert_offsets_padded, num_tokens_per_expert,
          d_in, d_out, num_experts, split_k, max_M_padded);

  // Cached hw_info
  static const cutlass::KernelHardwareInfo hw_info = [] {
    cutlass::KernelHardwareInfo info;
    cudaGetDevice(&info.device_id);
    info.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(
        info.device_id);
    return info;
  }();

  // Build Arguments — all device pointers stable (from tmp_d and splitk_buf)
  typename Gemm::Arguments args{
    cutlass::gemm::GemmUniversalMode::kGrouped,
    {total_problems, all_problems, nullptr},
    {(const cutlass_t **)ptr_X, s_X, (const cutlass_t **)ptr_W, s_W},
    {{1.0f, 0.0f}, (const cutlass_t **)ptr_Y, s_C, ptr_Y, s_Y},
    hw_info
  };

  Gemm gemm_op;
  if (gemm_op.can_implement(args) != cutlass::Status::kSuccess) {
    return false;
  }

  size_t needed_workspace = gemm_op.get_workspace_size(args);
  TORCH_CHECK(available_workspace >= needed_workspace,
      "CUTLASS MoE split-K: tmp buffer too small. Need ", needed_workspace,
      " bytes, have ", available_workspace);

  // ---- Approach B: split initialize vs run ----
  auto it = g_workspace_initialized.find(tmp_key);
  bool first_call = (it == g_workspace_initialized.end() || !it->second);

  if (first_call) {
    cutlass::Status status = gemm_op.run(args, gemm_workspace, stream);
    if (status != cutlass::Status::kSuccess) {
      return false;
    }
    g_workspace_initialized[tmp_key] = true;
  } else {
    typename Gemm::Params params = GemmKernel::to_underlying_arguments(args, gemm_workspace);
    cutlass::Status run_status = gemm_op.run(params, stream);
    if (run_status != cutlass::Status::kSuccess) {
      return false;
    }
  }

  // Launch reduction kernel: sum split-K partials into final output
  {
    int threads = 256;
    // y-dim of grid for parallelism within an expert
    int max_elems_per_expert = max_M_padded * d_out;
    int y_blocks = (max_elems_per_expert + threads - 1) / threads;
    if (y_blocks > 64) y_blocks = 64;  // cap to avoid excessive grid
    dim3 grid(num_experts, y_blocks);
    splitk_reduction<DType><<<grid, threads, 0, stream>>>(
        y_packed, splitk_buf,
        expert_offsets_padded, num_tokens_per_expert,
        num_experts, split_k, max_M_padded, d_out);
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
  return per_expert * num_experts + 256 + max_gemm_workspace;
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
  size_t tmp_bytes = static_cast<size_t>(tmp.numel()) * tmp.element_size();

  bool ok = false;
  if (x_packed.scalar_type() == at::kHalf) {
    ok = run_moe_packed_kernel<MoeShrinkFp16, half>(
        (half *)y_packed.data_ptr(), (half *)x_packed.data_ptr(),
        (int64_t *)w_ptr.data_ptr(),
        (int32_t *)expert_offsets_padded.data_ptr(),
        (int32_t *)num_tokens_per_expert.data_ptr(),
        tmp.data_ptr(), tmp_bytes, num_experts, d_in, d_out, stream);
  } else if (x_packed.scalar_type() == at::kBFloat16) {
    ok = run_moe_packed_kernel<MoeShrinkBf16, nv_bfloat16>(
        (nv_bfloat16 *)y_packed.data_ptr(), (nv_bfloat16 *)x_packed.data_ptr(),
        (int64_t *)w_ptr.data_ptr(),
        (int32_t *)expert_offsets_padded.data_ptr(),
        (int32_t *)num_tokens_per_expert.data_ptr(),
        tmp.data_ptr(), tmp_bytes, num_experts, d_in, d_out, stream);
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
  size_t tmp_bytes = static_cast<size_t>(tmp.numel()) * tmp.element_size();

  bool ok = false;
  if (x_packed.scalar_type() == at::kHalf) {
    ok = run_moe_packed_kernel<MoeExpandFp16, half>(
        (half *)y_packed.data_ptr(), (half *)x_packed.data_ptr(),
        (int64_t *)w_ptr.data_ptr(),
        (int32_t *)expert_offsets_padded.data_ptr(),
        (int32_t *)num_tokens_per_expert.data_ptr(),
        tmp.data_ptr(), tmp_bytes, num_experts, d_in, d_out, stream);
  } else if (x_packed.scalar_type() == at::kBFloat16) {
    ok = run_moe_packed_kernel<MoeExpandBf16, nv_bfloat16>(
        (nv_bfloat16 *)y_packed.data_ptr(), (nv_bfloat16 *)x_packed.data_ptr(),
        (int64_t *)w_ptr.data_ptr(),
        (int32_t *)expert_offsets_padded.data_ptr(),
        (int32_t *)num_tokens_per_expert.data_ptr(),
        tmp.data_ptr(), tmp_bytes, num_experts, d_in, d_out, stream);
  } else {
    TORCH_CHECK(false, "Unsupported dtype: ", x_packed.scalar_type());
  }
  TORCH_CHECK(ok, "CUTLASS MoE expand packed kernel failed");
}

// ============================================================================
// Split-K dispatch for shrink GEMM
// ============================================================================
void dispatch_moe_shrink_packed_splitk(torch::Tensor y_packed,
                                       torch::Tensor x_packed,
                                       torch::Tensor expert_offsets_padded,
                                       torch::Tensor num_tokens_per_expert,
                                       torch::Tensor w_ptr,
                                       torch::Tensor s,
                                       torch::Tensor tmp,
                                       torch::Tensor splitk_buf,
                                       int64_t split_k,
                                       int64_t max_M_padded)
{
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(y_packed.is_cuda() && x_packed.is_cuda(), "Tensors must be on CUDA");
  TORCH_CHECK(y_packed.is_contiguous() && x_packed.is_contiguous(), "Must be contiguous");
  TORCH_CHECK(w_ptr.is_cuda() && w_ptr.scalar_type() == at::kLong, "w_ptr must be int64 CUDA");
  TORCH_CHECK(splitk_buf.is_cuda() && splitk_buf.is_contiguous(), "splitk_buf must be contiguous CUDA");
  TORCH_CHECK(split_k > 0, "split_k must be > 0");

  int num_experts_val = num_tokens_per_expert.size(0);
  int d_in  = x_packed.size(1);
  int d_out = y_packed.size(1);
  size_t tmp_bytes = static_cast<size_t>(tmp.numel()) * tmp.element_size();

  bool ok = false;
  if (x_packed.scalar_type() == at::kHalf) {
    ok = run_moe_packed_kernel_splitk<MoeShrinkFp16, half>(
        (half *)y_packed.data_ptr(), (half *)x_packed.data_ptr(),
        (int64_t *)w_ptr.data_ptr(),
        (int32_t *)expert_offsets_padded.data_ptr(),
        (int32_t *)num_tokens_per_expert.data_ptr(),
        (half *)splitk_buf.data_ptr(),
        tmp.data_ptr(), tmp_bytes, num_experts_val, d_in, d_out,
        static_cast<int>(split_k), static_cast<int>(max_M_padded), stream);
  } else if (x_packed.scalar_type() == at::kBFloat16) {
    ok = run_moe_packed_kernel_splitk<MoeShrinkBf16, nv_bfloat16>(
        (nv_bfloat16 *)y_packed.data_ptr(), (nv_bfloat16 *)x_packed.data_ptr(),
        (int64_t *)w_ptr.data_ptr(),
        (int32_t *)expert_offsets_padded.data_ptr(),
        (int32_t *)num_tokens_per_expert.data_ptr(),
        (nv_bfloat16 *)splitk_buf.data_ptr(),
        tmp.data_ptr(), tmp_bytes, num_experts_val, d_in, d_out,
        static_cast<int>(split_k), static_cast<int>(max_M_padded), stream);
  } else {
    TORCH_CHECK(false, "Unsupported dtype: ", x_packed.scalar_type());
  }
  TORCH_CHECK(ok, "CUTLASS MoE shrink packed split-K kernel failed");
}

// ============================================================================
// GPU kernel: scatter_add_permuted
// Fused scatter: y_output[i] += scale * src[perm[i]]  for i in [0, num_elems)
// Replaces: copy_(int32→int64) + index_select + mul_(scale) + add_
// into a single kernel launch.
// ============================================================================
template <typename T>
__global__ void scatter_add_permuted_kernel(
    T *__restrict__ y_output,          // [num_tokens * top_k, d_out]
    const T *__restrict__ src,         // [max_padded, d_out] — permuted expand output
    const int32_t *__restrict__ perm,  // [num_tokens, top_k] — inv_permuted_idx
    float scale,
    int num_rows,                      // num_tokens * top_k (padded rows to process)
    int d_out)
{
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t total = (int64_t)num_rows * d_out;
  if (idx >= total) return;

  int row = idx / d_out;
  int col = idx % d_out;

  int src_row = perm[row];  // permuted index
  int64_t src_idx = (int64_t)src_row * d_out + col;
  int64_t dst_idx = (int64_t)row * d_out + col;

  float val = (float)src[src_idx] * scale;
  y_output[dst_idx] = (T)((float)y_output[dst_idx] + val);
}

// PyTorch entry point for fused scatter-add
void dispatch_scatter_add_permuted(torch::Tensor y_output,
                                   torch::Tensor src,
                                   torch::Tensor perm,
                                   double scale,
                                   int64_t num_rows)
{
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(y_output.is_cuda() && src.is_cuda() && perm.is_cuda());
  TORCH_CHECK(y_output.is_contiguous() && src.is_contiguous());
  TORCH_CHECK(perm.scalar_type() == at::kInt, "perm must be int32");

  int d_out = src.size(1);
  float scale_f = static_cast<float>(scale);
  int64_t total = num_rows * d_out;
  int threads = 256;
  int blocks = (total + threads - 1) / threads;

  if (src.scalar_type() == at::kHalf) {
    scatter_add_permuted_kernel<half><<<blocks, threads, 0, stream>>>(
        (half *)y_output.data_ptr(), (half *)src.data_ptr(),
        (int32_t *)perm.data_ptr(), scale_f, num_rows, d_out);
  } else if (src.scalar_type() == at::kBFloat16) {
    scatter_add_permuted_kernel<nv_bfloat16><<<blocks, threads, 0, stream>>>(
        (nv_bfloat16 *)y_output.data_ptr(), (nv_bfloat16 *)src.data_ptr(),
        (int32_t *)perm.data_ptr(), scale_f, num_rows, d_out);
  } else {
    TORCH_CHECK(false, "Unsupported dtype for scatter_add_permuted");
  }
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
  size_t tmp_bytes = static_cast<size_t>(tmp.numel()) * tmp.element_size();

  bool ok = false;
  if (x_packed.scalar_type() == at::kHalf) {
    ok = run_moe_packed_kernel<MoeExpandFp16, half>(
        (half *)y_packed.data_ptr(), (half *)x_packed.data_ptr(),
        (int64_t *)w_ptr.data_ptr(),
        (int32_t *)expert_offsets_padded.data_ptr(),
        (int32_t *)num_tokens_per_expert.data_ptr(),
        tmp.data_ptr(), tmp_bytes, num_experts, d_in, d_out, stream,
        alpha_f, 1.0f);
  } else if (x_packed.scalar_type() == at::kBFloat16) {
    ok = run_moe_packed_kernel<MoeExpandBf16, nv_bfloat16>(
        (nv_bfloat16 *)y_packed.data_ptr(), (nv_bfloat16 *)x_packed.data_ptr(),
        (int64_t *)w_ptr.data_ptr(),
        (int32_t *)expert_offsets_padded.data_ptr(),
        (int32_t *)num_tokens_per_expert.data_ptr(),
        tmp.data_ptr(), tmp_bytes, num_experts, d_in, d_out, stream,
        alpha_f, 1.0f);
  } else {
    TORCH_CHECK(false, "Unsupported dtype: ", x_packed.scalar_type());
  }
  TORCH_CHECK(ok, "CUTLASS MoE expand packed add kernel failed");
}