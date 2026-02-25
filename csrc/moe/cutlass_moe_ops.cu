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
// alloc_from_buf: carve sequential allocations from a pre-allocated buffer
// ============================================================================
template <typename T>
inline T *alloc_from_buf(void **buf, int n) {
  auto *p = (T *)*buf;
  *buf = (void *)(p + n);
  return p;
}

// Align a void pointer up to `alignment` bytes
inline void *align_ptr(void *ptr, size_t alignment) {
  uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  uintptr_t aligned = (addr + alignment - 1) & ~(alignment - 1);
  return reinterpret_cast<void *>(aligned);
}

// ============================================================================
// GPU kernel: precompute_moe_gemm_args
//
// Runs on GPU, reads from
// device-resident tensors only. One thread-block per expert.
//
// CUDA Graph safe: no H↔D memcpy, no host logic.
// Single-stream contract: launched on `stream` from dispatch function.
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
    // Device-resident inputs:
    cutlass_t *x_packed,       // [total_padded, d_in]
    cutlass_t *y_packed,       // [total_padded, d_out]
    int64_t *w_ptr_device,     // [num_experts] device pointers to weights
    int32_t *expert_offsets,   // [num_experts+1] CSR offsets (padded)
    int32_t *num_tokens_per_expert, // [num_experts] REAL M per expert
    int d_in,
    int d_out,
    int num_experts)
{
  int expert_id = blockIdx.x;
  if (expert_id >= num_experts) return;

  // REAL token count for GEMM (not padded — CUTLASS uses this for M)
  int m = num_tokens_per_expert[expert_id];
  int k = d_in;
  int n = d_out;

  // Padded offset into packed buffers
  int start = expert_offsets[expert_id];

  // Fill problem shape
  all_problems[expert_id] = {m, n, k};

  // Fill pointers — x_packed and y_packed are contiguous expert-major
  ptr_X[expert_id] = x_packed + start * d_in;
  ptr_W[expert_id] = reinterpret_cast<cutlass_t *>(w_ptr_device[expert_id]);
  ptr_Y[expert_id] = y_packed + start * d_out;

  // Fill strides using CUTLASS packed stride helpers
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
// Cached hardware info — queried once, reused for all GEMM launches.
// This avoids calling cudaGetDevice() in the hot path, which is a
// host-side CUDA runtime API call that can interfere with CUDA graph
// capture/replay.
// ============================================================================
static cutlass::KernelHardwareInfo g_hw_info;
static bool g_hw_info_initialized = false;

static void ensure_hw_info() {
  if (!g_hw_info_initialized) {
    cudaGetDevice(&g_hw_info.device_id);
    g_hw_info.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(
        g_hw_info.device_id);
    g_hw_info_initialized = true;
  }
}

// ============================================================================
// Per-workspace persistent GEMM state for CUDA graph safety.
//
// Problem: gemm.initialize() calls cudaMemcpyAsync from a HOST address
// (&arguments/&params) to DEVICE workspace. During CUDA graph capture,
// this memcpy is recorded with the HOST source address. On replay, the
// memcpy re-reads from that same host address.
//
// If we use a single `static thread_local` Arguments buffer, ALL layers
// in the same piecewise CUDA graph share that buffer. During capture,
// layer N's initialize() overwrites layer N-1's data. On replay, ALL
// layers' memcpies read the LAST layer's data → stale arguments → crash.
//
// Fix: maintain per-workspace persistent buffers keyed by the workspace
// (tmp) device pointer. Each layer has its own tmp tensor with a unique
// and stable data_ptr, so each layer gets its own persistent Arguments.
// The host addresses remain valid across capture and all replays.
// ============================================================================
#include <unordered_map>
#include <memory>
#include <mutex>

template <typename GemmConfig>
struct PersistentGemmState {
  typename GemmConfig::Gemm::Arguments arguments;
  typename GemmConfig::Gemm gemm;
  bool initialized = false;  // Whether initialize() has been called
};

template <typename GemmConfig>
static PersistentGemmState<GemmConfig>& get_persistent_state(void* workspace_key) {
  // Map from workspace base pointer to persistent state.
  // Each layer's tmp tensor has a unique data_ptr that's stable across
  // CUDA graph capture and replay.
  static std::mutex mu;
  static std::unordered_map<void*, std::unique_ptr<PersistentGemmState<GemmConfig>>> states;

  std::lock_guard<std::mutex> lock(mu);
  auto it = states.find(workspace_key);
  if (it == states.end()) {
    auto [inserted_it, _] = states.emplace(
        workspace_key, std::make_unique<PersistentGemmState<GemmConfig>>());
    return *inserted_it->second;
  }
  return *it->second;
}

// ============================================================================
// run_moe_packed_kernel: core CUTLASS Grouped GEMM launch
//
// Template on GemmConfig (shrink vs expand) and DType (fp16 vs bf16).
// All data is device-resident. No host↔device copies.
// Workspace is carved from `tmp` (persistent, no dynamic allocation).
// ============================================================================
template <typename GemmConfig, typename DType>
bool run_moe_packed_kernel(
    DType *y_packed,
    DType *x_packed,
    int64_t *w_ptr_device,          // [num_experts] device pointers
    int32_t *expert_offsets_padded,  // [num_experts+1] CSR
    int32_t *num_tokens_per_expert,  // [num_experts] real M
    void *tmp_d,                     // pre-allocated workspace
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

  // Save original pointer before carving — used as unique key for
  // per-workspace persistent GEMM state (CUDA graph safety).
  void *workspace_key = tmp_d;

  // ---- Carve arrays from pre-allocated tmp buffer ----
  // Layout: ptr_Y | ptr_X | ptr_W | stride_X | stride_W | stride_C | stride_Y | problems | workspace
  auto ptr_Y = alloc_from_buf<cutlass_t *>(&tmp_d, num_experts);
  auto ptr_X = alloc_from_buf<cutlass_t *>(&tmp_d, num_experts);
  auto ptr_W = alloc_from_buf<cutlass_t *>(&tmp_d, num_experts);
  auto s_X   = alloc_from_buf<StrideA>(&tmp_d, num_experts);
  auto s_W   = alloc_from_buf<StrideB>(&tmp_d, num_experts);
  auto s_C   = alloc_from_buf<StrideC>(&tmp_d, num_experts);
  auto s_Y   = alloc_from_buf<StrideD>(&tmp_d, num_experts);
  auto all_problems = alloc_from_buf<UnderlyingProblemShape>(&tmp_d, num_experts);

  // Align workspace to 128 bytes for TMA descriptor requirements
  void *workspace = align_ptr(tmp_d, 128);

  // ---- GPU-side arg precomputation (no host logic) ----
  precompute_moe_gemm_args<GemmConfig, cutlass_t>
      <<<num_experts, 1, 0, stream>>>(
          all_problems, ptr_Y, ptr_X, ptr_W, s_X, s_W, s_C, s_Y,
          (cutlass_t *)x_packed,
          (cutlass_t *)y_packed,
          w_ptr_device,
          expert_offsets_padded,
          num_tokens_per_expert,
          d_in, d_out, num_experts);

  // NOTE: Do NOT call cudaGetLastError() here — it's a host-side
  // non-stream-ordered call that interferes with CUDA graph capture.
  // Errors will be caught by the subsequent CUTLASS operations.

  // ---- CUTLASS Grouped GEMM ----
  // Use cached hardware info — no host-side CUDA API calls in hot path.
  ensure_hw_info();

  // CUDA Graph compatibility: gemm.initialize() copies the Arguments struct
  // from host to device via cudaMemcpyAsync. During graph capture, this
  // memcpy is recorded with the HOST ADDRESS of the source data. On replay,
  // the memcpy re-reads from that same host address.
  //
  // We use per-workspace persistent buffers so each layer in the model
  // gets its own Arguments/Gemm objects with unique, stable host addresses.
  // The workspace_key (original tmp_d pointer) is unique per layer because
  // each layer has its own pre-allocated tmp tensor.
  //
  // This avoids the bug where a single static thread_local buffer is shared
  // across all layers in a piecewise CUDA graph — during capture, layer N's
  // initialize() would overwrite layer N-1's data, and on replay ALL layers'
  // memcpies would read the LAST layer's stale data → crash.
  auto& state = get_persistent_state<GemmConfig>(workspace_key);
  state.arguments = typename Gemm::Arguments{
    cutlass::gemm::GemmUniversalMode::kGrouped,
    {num_experts, all_problems, nullptr},
    {(const cutlass_t **)ptr_X, s_X, (const cutlass_t **)ptr_W, s_W},
    {{alpha, beta}, (const cutlass_t **)ptr_Y, s_C, ptr_Y, s_Y},
    g_hw_info
  };

  // CUDA Graph safety: gemm.initialize() internally does host→device
  // cudaMemcpyAsync operations (TMA descriptor setup, workspace init).
  // These memcpies read from HOST addresses that may be on the stack
  // inside CUTLASS. During graph capture, these host addresses get baked
  // into the graph. On replay, the stack frames are gone → stale reads → crash.
  //
  // Fix: Call initialize() ONLY ONCE per workspace (during eager warmup,
  // before CUDA graph capture starts). On subsequent calls (including
  // during graph capture and replay), skip initialize() and only call run().
  //
  // This works because:
  // 1. The Params struct stored inside gemm.params_ contains DEVICE pointers
  //    to our ptr/stride/problem arrays in the tmp workspace buffer.
  // 2. These device addresses DON'T change between invocations (same tmp buffer).
  // 3. The CONTENTS of these device arrays are filled by precompute_moe_gemm_args
  //    GPU kernel, which runs every time and updates the data for the current batch.
  // 4. The kernel launch (run()) just reads from device memory — no host reads.
  //
  // So initialize() sets up the device addresses once, and run() uses them
  // with whatever data the GPU kernel put there.
  if (!state.initialized) {
    if (state.gemm.can_implement(state.arguments) != cutlass::Status::kSuccess) {
      return false;
    }
    if (state.gemm.initialize(state.arguments, workspace, stream) != cutlass::Status::kSuccess) {
      return false;
    }
    state.initialized = true;
  }

  if (state.gemm.run(stream) != cutlass::Status::kSuccess) {
    return false;
  }

  return true;
}

// ============================================================================
// Compute required tmp buffer size for a given num_experts
// Call from Python to pre-allocate tmp at model init time.
// ============================================================================
size_t moe_cutlass_tmp_size(int num_experts, size_t max_gemm_workspace) {
  // Header: 3 pointer arrays + 4 stride arrays + 1 problem array
  constexpr size_t per_expert =
      sizeof(void *) * 3 +
      sizeof(typename MoeShrinkFp16::StrideA) * 4 +
      sizeof(typename MoeProblemShape::UnderlyingProblemShape);
  return per_expert * num_experts + max_gemm_workspace;
}

// ============================================================================
// dispatch_moe_shrink_packed — PyTorch entry point
// ============================================================================
void dispatch_moe_shrink_packed(torch::Tensor y_packed,
                                torch::Tensor x_packed,
                                torch::Tensor expert_offsets_padded,
                                torch::Tensor num_tokens_per_expert,
                                torch::Tensor w_ptr,
                                torch::Tensor s,
                                torch::Tensor tmp)
{
  // ---- Single-stream contract ----
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  // ---- Validate ----
  TORCH_CHECK(y_packed.is_cuda() && x_packed.is_cuda(), "Tensors must be on CUDA");
  TORCH_CHECK(y_packed.is_contiguous() && x_packed.is_contiguous(), "Must be contiguous");
  TORCH_CHECK(w_ptr.is_cuda() && w_ptr.scalar_type() == at::kLong, "w_ptr must be int64 CUDA");
  TORCH_CHECK(expert_offsets_padded.is_cuda(), "expert_offsets must be on CUDA");
  TORCH_CHECK(num_tokens_per_expert.is_cuda(), "num_tokens_per_expert must be on CUDA");

  int num_experts = num_tokens_per_expert.size(0);
  int d_in  = x_packed.size(1);
  int d_out = y_packed.size(1);

  bool ok = false;
  if (x_packed.scalar_type() == at::kHalf) {
    ok = run_moe_packed_kernel<MoeShrinkFp16, half>(
        (half *)y_packed.data_ptr(),
        (half *)x_packed.data_ptr(),
        (int64_t *)w_ptr.data_ptr(),
        (int32_t *)expert_offsets_padded.data_ptr(),
        (int32_t *)num_tokens_per_expert.data_ptr(),
        tmp.data_ptr(),
        num_experts, d_in, d_out, stream);
  } else if (x_packed.scalar_type() == at::kBFloat16) {
    ok = run_moe_packed_kernel<MoeShrinkBf16, nv_bfloat16>(
        (nv_bfloat16 *)y_packed.data_ptr(),
        (nv_bfloat16 *)x_packed.data_ptr(),
        (int64_t *)w_ptr.data_ptr(),
        (int32_t *)expert_offsets_padded.data_ptr(),
        (int32_t *)num_tokens_per_expert.data_ptr(),
        tmp.data_ptr(),
        num_experts, d_in, d_out, stream);
  } else {
    TORCH_CHECK(false, "Unsupported dtype: ", x_packed.scalar_type());
  }

  TORCH_CHECK(ok, "CUTLASS MoE shrink packed kernel failed");
}

// ============================================================================
// dispatch_moe_expand_packed — PyTorch entry point
// ============================================================================
void dispatch_moe_expand_packed(torch::Tensor y_packed,
                                torch::Tensor x_packed,
                                torch::Tensor expert_offsets_padded,
                                torch::Tensor num_tokens_per_expert,
                                torch::Tensor w_ptr,
                                torch::Tensor s,
                                torch::Tensor tmp)
{
  // ---- Single-stream contract ----
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  // ---- Validate ----
  TORCH_CHECK(y_packed.is_cuda() && x_packed.is_cuda(), "Tensors must be on CUDA");
  TORCH_CHECK(y_packed.is_contiguous() && x_packed.is_contiguous(), "Must be contiguous");
  TORCH_CHECK(w_ptr.is_cuda() && w_ptr.scalar_type() == at::kLong, "w_ptr must be int64 CUDA");
  TORCH_CHECK(expert_offsets_padded.is_cuda(), "expert_offsets must be on CUDA");
  TORCH_CHECK(num_tokens_per_expert.is_cuda(), "num_tokens_per_expert must be on CUDA");

  int num_experts = num_tokens_per_expert.size(0);
  int d_in  = x_packed.size(1);
  int d_out = y_packed.size(1);

  bool ok = false;
  if (x_packed.scalar_type() == at::kHalf) {
    ok = run_moe_packed_kernel<MoeExpandFp16, half>(
        (half *)y_packed.data_ptr(),
        (half *)x_packed.data_ptr(),
        (int64_t *)w_ptr.data_ptr(),
        (int32_t *)expert_offsets_padded.data_ptr(),
        (int32_t *)num_tokens_per_expert.data_ptr(),
        tmp.data_ptr(),
        num_experts, d_in, d_out, stream);
  } else if (x_packed.scalar_type() == at::kBFloat16) {
    ok = run_moe_packed_kernel<MoeExpandBf16, nv_bfloat16>(
        (nv_bfloat16 *)y_packed.data_ptr(),
        (nv_bfloat16 *)x_packed.data_ptr(),
        (int64_t *)w_ptr.data_ptr(),
        (int32_t *)expert_offsets_padded.data_ptr(),
        (int32_t *)num_tokens_per_expert.data_ptr(),
        tmp.data_ptr(),
        num_experts, d_in, d_out, stream);
  } else {
    TORCH_CHECK(false, "Unsupported dtype: ", x_packed.scalar_type());
  }

  TORCH_CHECK(ok, "CUTLASS MoE expand packed kernel failed");
}

// ============================================================================
// dispatch_moe_expand_packed_add — PyTorch entry point
// y_packed += alpha * (x_packed @ W.T), uses beta=1.0 epilogue
// ============================================================================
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
  TORCH_CHECK(expert_offsets_padded.is_cuda(), "expert_offsets must be on CUDA");
  TORCH_CHECK(num_tokens_per_expert.is_cuda(), "num_tokens_per_expert must be on CUDA");

  int num_experts = num_tokens_per_expert.size(0);
  int d_in  = x_packed.size(1);
  int d_out = y_packed.size(1);
  float alpha_f = static_cast<float>(alpha);

  bool ok = false;
  if (x_packed.scalar_type() == at::kHalf) {
    ok = run_moe_packed_kernel<MoeExpandFp16, half>(
        (half *)y_packed.data_ptr(),
        (half *)x_packed.data_ptr(),
        (int64_t *)w_ptr.data_ptr(),
        (int32_t *)expert_offsets_padded.data_ptr(),
        (int32_t *)num_tokens_per_expert.data_ptr(),
        tmp.data_ptr(),
        num_experts, d_in, d_out, stream,
        alpha_f, 1.0f);
  } else if (x_packed.scalar_type() == at::kBFloat16) {
    ok = run_moe_packed_kernel<MoeExpandBf16, nv_bfloat16>(
        (nv_bfloat16 *)y_packed.data_ptr(),
        (nv_bfloat16 *)x_packed.data_ptr(),
        (int64_t *)w_ptr.data_ptr(),
        (int32_t *)expert_offsets_padded.data_ptr(),
        (int32_t *)num_tokens_per_expert.data_ptr(),
        tmp.data_ptr(),
        num_experts, d_in, d_out, stream,
        alpha_f, 1.0f);
  } else {
    TORCH_CHECK(false, "Unsupported dtype: ", x_packed.scalar_type());
  }

  TORCH_CHECK(ok, "CUTLASS MoE expand packed add kernel failed");
}
