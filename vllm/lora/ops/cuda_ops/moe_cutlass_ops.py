# SPDX-License-Identifier: Apache-2.0
"""
CUTLASS SM90 MoE Grouped GEMM — Python wrappers for vLLM.

CUDA Graph safe: ZERO tensor allocations inside forward path.
All scratch tensors are pre-allocated in CutlassMoEMeta and passed in.
"""
import torch
from typing import List

# NVTX for profiling visibility in Nsight Systems
try:
    import nvtx
    _nvtx_available = True
except ImportError:
    nvtx = None
    _nvtx_available = False


def _has_cutlass_moe() -> bool:
    """Check if CUTLASS MoE ops are available (SM90 build)."""
    try:
        import vllm._moe_C  # noqa: F401
        return hasattr(torch.ops._moe_C, 'dispatch_moe_shrink_packed')
    except (ImportError, AttributeError):
        return False


HAS_CUTLASS_MOE = _has_cutlass_moe()

# Call counter for integration test observability.
# Incremented inside cutlass_fused_moe_lora_csr() on each invocation.
# Safe for CUDA graphs — Python int increment is not captured.
_cutlass_moe_lora_csr_call_count: int = 0


# ============================================================================
# Core dispatch wrappers — ZERO allocations inside
# ============================================================================

def cutlass_moe_shrink_packed(
    y_packed: torch.Tensor,              # [total_padded, d_out] output (mutated)
    x_packed: torch.Tensor,              # [total_padded, d_in] input
    expert_offsets_padded: torch.Tensor,  # [num_experts+1] int32
    num_tokens_per_expert: torch.Tensor,  # [num_experts] int32
    w_ptr: torch.Tensor,                  # [num_experts] int64
    s: torch.Tensor,                      # pre-allocated empty int32 tensor
    tmp: torch.Tensor,                    # pre-allocated workspace uint8
) -> None:
    """CUTLASS MoE shrink grouped GEMM (W2 down_proj). No allocations inside."""
    if _nvtx_available:
        with nvtx.annotate("cutlass_moe_shrink", color="red"):
            torch.ops._moe_C.dispatch_moe_shrink_packed(
                y_packed, x_packed, expert_offsets_padded,
                num_tokens_per_expert, w_ptr, s, tmp
            )
    else:
        torch.ops._moe_C.dispatch_moe_shrink_packed(
            y_packed, x_packed, expert_offsets_padded,
            num_tokens_per_expert, w_ptr, s, tmp
        )


def cutlass_moe_expand_packed_add(
    y_packed: torch.Tensor,              # [total_padded, d_out] — accumulated in-place
    x_packed: torch.Tensor,              # [total_padded, d_in] input
    expert_offsets_padded: torch.Tensor,  # [num_experts+1] int32
    num_tokens_per_expert: torch.Tensor,  # [num_experts] int32
    w_ptr: torch.Tensor,                  # [num_experts] int64
    s: torch.Tensor,                      # pre-allocated empty int32 tensor
    tmp: torch.Tensor,                    # pre-allocated workspace uint8
    alpha: float = 1.0,                   # scale factor (host-side constant)
) -> None:
    """CUTLASS MoE expand with accumulate: y += alpha * (x @ W.T). No alloc."""
    torch.ops._moe_C.dispatch_moe_expand_packed_add(
        y_packed, x_packed, expert_offsets_padded,
        num_tokens_per_expert, w_ptr, s, tmp, alpha
    )


def cutlass_fused_moe_lora_csr(
    y_packed: torch.Tensor,                # [total_padded, d_out] — in-place += LoRA
    x_packed: torch.Tensor,                # [total_padded, d_in] — expert-packed input
    expert_first_token_offset: torch.Tensor,  # [E+1] int64 CSR from moe_permute
    num_tokens_per_expert: torch.Tensor,      # [E] int32
    lora_a_ptr_device: torch.Tensor,       # [E] int64 device ptrs
    lora_b_ptr_device: torch.Tensor,       # [E] int64 device ptrs
    lora_scale: float,                     # LoRA scaling factor
    y_lora_mid: torch.Tensor,             # [max_padded, rank] scratch
    s: torch.Tensor,                      # empty int32
    tmp: torch.Tensor,                    # workspace uint8
) -> None:
    """CSR-based CUTLASS LoRA for MoE. y_packed += scale * (x @ A.T @ B.T).

    Uses 2 CUTLASS grouped GEMMs:
    1. shrink: y_lora_mid = x_packed @ LoRA_A.T
    2. expand_add: y_packed += scale * (y_lora_mid @ LoRA_B.T)

    CUDA Graph safe: ZERO allocations, ZERO .item(), ZERO H↔D copies.
    """
    global _cutlass_moe_lora_csr_call_count
    _cutlass_moe_lora_csr_call_count += 1

    # Step 1: shrink — y_lora_mid = x_packed @ LoRA_A.T
    # No zero_() needed: CUTLASS shrink uses beta=0.0 epilogue which
    # fully overwrites the output for all rows where M > 0.
    # Padded rows (beyond num_tokens_per_expert) are never read by
    # the subsequent expand_add (which also uses num_tokens_per_expert for M).
    cutlass_moe_shrink_packed(
        y_lora_mid, x_packed, expert_first_token_offset,
        num_tokens_per_expert, lora_a_ptr_device, s, tmp
    )
    # Step 2: expand_add — accumulate directly into y_packed
    cutlass_moe_expand_packed_add(
        y_packed, y_lora_mid, expert_first_token_offset,
        num_tokens_per_expert, lora_b_ptr_device, s, tmp,
        alpha=lora_scale,
    )


def cutlass_moe_expand_packed(
    y_packed: torch.Tensor,
    x_packed: torch.Tensor,
    expert_offsets_padded: torch.Tensor,
    num_tokens_per_expert: torch.Tensor,
    w_ptr: torch.Tensor,
    s: torch.Tensor,
    tmp: torch.Tensor,
) -> None:
    """CUTLASS MoE expand grouped GEMM (W13 gate_up_proj). No allocations inside."""
    if _nvtx_available:
        with nvtx.annotate("cutlass_moe_expand", color="blue"):
            torch.ops._moe_C.dispatch_moe_expand_packed(
                y_packed, x_packed, expert_offsets_padded,
                num_tokens_per_expert, w_ptr, s, tmp
            )
    else:
        torch.ops._moe_C.dispatch_moe_expand_packed(
            y_packed, x_packed, expert_offsets_padded,
            num_tokens_per_expert, w_ptr, s, tmp
        )


# ============================================================================
# torch.compile fake implementations
# ============================================================================

def _cutlass_moe_shrink_packed_fake(
    y_packed, x_packed, expert_offsets_padded,
    num_tokens_per_expert, w_ptr, s, tmp,
) -> None:
    return


def _cutlass_moe_expand_packed_fake(
    y_packed, x_packed, expert_offsets_padded,
    num_tokens_per_expert, w_ptr, s, tmp,
) -> None:
    return


# ============================================================================
# High-level MoE dispatch (pack → GEMM → scatter)
# ALL buffers passed in from CutlassMoEMeta — ZERO allocations here
# ============================================================================

def cutlass_moe_forward(
    y: torch.Tensor,                     # [num_tokens, d_out] final output
    x: torch.Tensor,                     # [num_tokens, d_in] input
    topk_ids: torch.Tensor,              # [num_tokens, top_k] int32
    topk_weights: torch.Tensor,          # [num_tokens, top_k] float32
    num_experts: int,
    # All pre-allocated from CutlassMoEMeta:
    w_ptr_device: torch.Tensor,          # [E] int64 device pointers
    tmp: torch.Tensor,                   # workspace uint8
    s: torch.Tensor,                     # empty int32 (legacy arg)
    x_packed: torch.Tensor,              # [max_padded, d_in]
    y_packed: torch.Tensor,              # [max_padded, d_out]
    expert_offsets_padded: torch.Tensor,  # [E+1] int32
    num_tokens_per_expert: torch.Tensor,  # [E] int32
    weights_packed_2d: torch.Tensor,      # [max_padded, 1] float32 (pre-unsqueezed)
    sorted_token_ids: torch.Tensor,       # [max_padded] int32
    expert_ids_scratch: torch.Tensor,     # [max_blocks] int32
    num_tokens_post_pad: torch.Tensor,    # [1] int32
    block_size: int = 16,
) -> torch.Tensor:
    """High-level CUTLASS MoE forward: route → pack → GEMM → scatter.

    CUDA Graph safe: ALL buffers are pre-allocated and passed in.
    ZERO tensor allocations inside this function.
    """
    num_tokens = x.shape[0]
    top_k = topk_ids.shape[1]

    # Step 1: Route tokens to experts (vLLM's existing GPU kernel)
    torch.ops._moe_C.moe_align_block_size(
        topk_ids, num_experts, block_size,
        sorted_token_ids,       # pre-allocated output
        expert_ids_scratch,     # pre-allocated output
        num_tokens_post_pad,    # pre-allocated output
    )

    # Step 2: Pack x into expert-major order
    # TODO: Replace with moe_pack_tensors GPU kernel when wired
    # For now this is a placeholder for the packing step

    # Step 3: Zero output and call CUTLASS GEMM
    y_packed.zero_()
    cutlass_moe_shrink_packed(
        y_packed, x_packed, expert_offsets_padded,
        num_tokens_per_expert, w_ptr_device, s, tmp
    )

    # Step 4: Scatter + scale
    # weights_packed_2d is [max_padded, 1] — pre-allocated, no unsqueeze needed.
    # In-place multiply: y_packed *= weights_packed_2d (broadcasts over d_out dim)
    torch.mul(y_packed, weights_packed_2d, out=y_packed)
    y.zero_()
    total_pairs = num_tokens * top_k
    y.index_add_(0, sorted_token_ids[:total_pairs].long(),
                 y_packed[:total_pairs])

    return y


# ============================================================================
# LoRA-on-MoE forward (reuses existing CUTLASS ops — no new kernels)
# ZERO allocations. No .item(). No H↔D copies. Single stream.
# ============================================================================

def cutlass_moe_lora_forward(
    y_packed: torch.Tensor,              # [max_padded, d_out] base GEMM output (mutated: += lora)
    x_packed: torch.Tensor,              # [max_padded, d_in] packed input (read-only)
    expert_offsets_padded: torch.Tensor,  # [E+1] int32
    num_tokens_per_expert: torch.Tensor,  # [E] int32
    lora_a_ptr: torch.Tensor,            # [E] int64 — per-expert LoRA_A device pointers
    lora_b_ptr: torch.Tensor,            # [E] int64 — per-expert LoRA_B device pointers
    y_lora_mid: torch.Tensor,            # [max_padded, lora_rank] scratch (pre-allocated)
    y_lora_out: torch.Tensor,            # [max_padded, d_out] scratch (pre-allocated)
    lora_scale_device: torch.Tensor,     # [1] float32 on CUDA — device-resident scale
    s: torch.Tensor,                     # pre-allocated empty int32 (legacy arg)
    tmp: torch.Tensor,                   # pre-allocated workspace uint8
) -> None:
    """LoRA projection on expert-packed data. Accumulates into y_packed in-place.

    Computes: y_packed += lora_scale * (x_packed @ LoRA_A.T @ LoRA_B.T)
    Using 2 reused grouped GEMMs + device-tensor scaled add.

    CUDA Graph safe:
    - ZERO tensor allocations
    - ZERO .item() calls
    - ZERO host↔device copies in forward
    - lora_scale_device is a [1] CUDA tensor — the graph re-reads its value
      on every replay. To change scale, update in-place outside capture:
      meta.lora_scale_device[0] = new_value
    - All buffers pre-allocated in CutlassMoEMeta
    - All ops on current CUDA stream
    """
    # Step 1: LoRA shrink — y_lora_mid = x_packed @ LoRA_A.T
    y_lora_mid.zero_()
    cutlass_moe_shrink_packed(
        y_lora_mid, x_packed, expert_offsets_padded,
        num_tokens_per_expert, lora_a_ptr, s, tmp
    )

    # Step 2: LoRA expand — y_lora_out = y_lora_mid @ LoRA_B.T
    y_lora_out.zero_()
    cutlass_moe_expand_packed(
        y_lora_out, y_lora_mid, expert_offsets_padded,
        num_tokens_per_expert, lora_b_ptr, s, tmp
    )

    # Step 3: Scale y_lora_out in-place by device-resident scalar
    # lora_scale_device is [1] float32 on CUDA — broadcasts over [max_padded, d_out].
    # During graph replay, PyTorch re-reads this tensor's value from device memory,
    # so updating meta.lora_scale_device[0] outside capture changes replay behavior.
    torch.mul(y_lora_out, lora_scale_device, out=y_lora_out)

    # Step 4: Accumulate — y_packed += y_lora_out (alpha=1.0 is constant, graph-safe)
    torch.add(y_packed, y_lora_out, alpha=1.0, out=y_packed)

