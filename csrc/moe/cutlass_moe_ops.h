// SPDX-License-Identifier: Apache-2.0
// CUTLASS SM90 Grouped GEMM dispatch for MoE (expert-packed format)
//
// CUDA Graph safe: no H↔D memcpy, no dynamic allocation, single-stream.
// w_ptr is a device-resident int64 tensor (pointers to expert weights).
#pragma once

#include <torch/all.h>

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
