// SPDX-License-Identifier: Apache-2.0
// CUTLASS SM90 Grouped GEMM dispatch for MoE (expert-packed format)
//
// CUDA Graph safe: no H↔D memcpy, no dynamic allocation, single-stream.
// w_ptr is a device-resident int64 tensor (pointers to expert weights).
#pragma once

#include <torch/all.h>

// Fused prepare kernels for MoE LoRA standalone path.
// Reduces 7 PyTorch tensor ops into 2 kernel launches.
// CUDA graph safe: all buffers pre-allocated, no dynamic allocation.
void dispatch_moe_lora_prepare_pre(torch::Tensor permuted_idx,
                                   torch::Tensor m_indices,
                                   torch::Tensor topk_ids_i32,
                                   torch::Tensor topk_ids_src,
                                   int64_t max_padded,
                                   int64_t num_tokens_topk);

void dispatch_moe_lora_prepare_post(torch::Tensor expert_offsets_i32,
                                    torch::Tensor num_tokens_per_expert,
                                    torch::Tensor expert_first_token_offset,
                                    int64_t num_experts);

// MoE Shrink Packed: pure Grouped GEMM on expert-major packed data
// y_packed: [total_padded, d_out] output (expert-major, padded, zeroed by caller)
// x_packed: [total_padded, d_in]  input  (expert-major, padded)
// expert_offsets_padded: [num_experts+1] CSR offsets with block padding (int32, CUDA)
// num_tokens_per_expert: [num_experts] REAL token counts for GEMM M sizing (int32, CUDA)
// w_ptr: [num_experts] device pointers to expert weight matrices (int64, CUDA)
// s: unused legacy arg (kept for API compat; pass empty tensor)
// tmp: pre-allocated workspace for CUTLASS problem arrays + GEMM workspace
void dispatch_moe_shrink_packed(torch::Tensor y_packed,
                                torch::Tensor x_packed,
                                torch::Tensor expert_offsets_padded,
                                torch::Tensor num_tokens_per_expert,
                                torch::Tensor w_ptr,
                                torch::Tensor s,
                                torch::Tensor tmp);

// MoE Expand Packed: same contract as shrink but for up-projection
void dispatch_moe_expand_packed(torch::Tensor y_packed,
                                torch::Tensor x_packed,
                                torch::Tensor expert_offsets_padded,
                                torch::Tensor num_tokens_per_expert,
                                torch::Tensor w_ptr,
                                torch::Tensor s,
                                torch::Tensor tmp);

// MoE Shrink Packed Split-K: emulates split-K via expanded grouped GEMM
// Creates num_experts * split_k sub-problems, each handling K/split_k of K dim.
// Partial results go to splitk_buf, then reduced into y_packed.
// splitk_buf: pre-allocated [E * split_k * max_M_padded * d_out] in model dtype
// split_k: number of K-dimension splits (e.g. 4)
// max_M_padded: max tokens per expert (padded), used to index splitk_buf
void dispatch_moe_shrink_packed_splitk(torch::Tensor y_packed,
                                       torch::Tensor x_packed,
                                       torch::Tensor expert_offsets_padded,
                                       torch::Tensor num_tokens_per_expert,
                                       torch::Tensor w_ptr,
                                       torch::Tensor s,
                                       torch::Tensor tmp,
                                       torch::Tensor splitk_buf,
                                       int64_t split_k,
                                       int64_t max_M_padded);

// Fused scatter-add: y_output[i] += scale * src[perm[i]]
// Replaces separate copy_ + index_select + mul_ + add_ with single kernel.
void dispatch_scatter_add_permuted(torch::Tensor y_output,
                                   torch::Tensor src,
                                   torch::Tensor perm,
                                   double scale,
                                   int64_t num_rows);

// MoE Expand Packed Add: y_packed += alpha * (x_packed @ W.T)
// Accumulates into y_packed in-place with configurable scale (beta=1.0).
// Used by LoRA to avoid allocating a large output scratch buffer.
void dispatch_moe_expand_packed_add(torch::Tensor y_packed,
                                    torch::Tensor x_packed,
                                    torch::Tensor expert_offsets_padded,
                                    torch::Tensor num_tokens_per_expert,
                                    torch::Tensor w_ptr,
                                    torch::Tensor s,
                                    torch::Tensor tmp,
                                    double alpha);
