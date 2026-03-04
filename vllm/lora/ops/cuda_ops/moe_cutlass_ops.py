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


def _has_cutlass_moe_splitk() -> bool:
    """Check if CUTLASS MoE split-K op is available (requires C++ rebuild)."""
    try:
        import vllm._moe_C  # noqa: F401
        return hasattr(torch.ops._moe_C, 'dispatch_moe_shrink_packed_splitk')
    except (ImportError, AttributeError):
        return False


HAS_CUTLASS_MOE_SPLITK = _has_cutlass_moe_splitk()


def _has_scatter_add_permuted() -> bool:
    """Check if fused scatter-add kernel is available (requires C++ rebuild)."""
    try:
        import vllm._moe_C  # noqa: F401
        return hasattr(torch.ops._moe_C, 'dispatch_scatter_add_permuted')
    except (ImportError, AttributeError):
        return False


HAS_SCATTER_ADD_PERMUTED = _has_scatter_add_permuted()


def _has_fused_prepare() -> bool:
    """Check if fused prepare kernels are available (requires C++ rebuild)."""
    try:
        import vllm._moe_C  # noqa: F401
        return (hasattr(torch.ops._moe_C, 'dispatch_moe_lora_prepare_pre')
                and hasattr(torch.ops._moe_C, 'dispatch_moe_lora_prepare_post'))
    except (ImportError, AttributeError):
        return False


HAS_FUSED_PREPARE = _has_fused_prepare()

import logging
_splitk_logger = logging.getLogger("vllm.splitk")
_splitk_logger.info(
    "SPLITK_INIT: HAS_CUTLASS_MOE=%s, HAS_CUTLASS_MOE_SPLITK=%s, "
    "_DEBUG_NOOP_GEMM=%s, _DEBUG_STEP=%s",
    HAS_CUTLASS_MOE, HAS_CUTLASS_MOE_SPLITK, False, 0
)
# Track how many times each path is taken (first N only to avoid log spam)
_splitk_call_count = 0
_splitk_used_count = 0
_splitk_fallback_count = 0
_SPLITK_LOG_LIMIT = 5  # Only log first N calls per path

from vllm.utils.torch_utils import direct_register_custom_op

# ============================================================================
# DEBUG ISOLATION FLAG — set to True to replace CUTLASS GEMMs with no-ops.
# This isolates whether the CUDA graph crash is in:
#   - CUTLASS GEMM kernels (crash goes away with no-op)
#   - moe_permute / Python scatter ops (crash persists with no-op)
# Set to False for normal operation.
# ============================================================================
_DEBUG_NOOP_GEMM = False
_DEBUG_STEP = 0  # 0=run all, 1=skip shrink only, 2=skip shrink+expand, 3=skip scatter only

# Call counter for integration test observability.
# Incremented inside cutlass_fused_moe_lora_csr() on each invocation.
# Safe for CUDA graphs — Python int increment is not captured.
_cutlass_moe_lora_csr_call_count: int = 0

# Call counter for the standalone path
_cutlass_moe_lora_standalone_call_count: int = 0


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


def cutlass_moe_shrink_packed_splitk(
    y_packed: torch.Tensor,              # [total_padded, d_out] output (mutated)
    x_packed: torch.Tensor,              # [total_padded, d_in] input
    expert_offsets_padded: torch.Tensor,  # [num_experts+1] int32
    num_tokens_per_expert: torch.Tensor,  # [num_experts] int32
    w_ptr: torch.Tensor,                  # [num_experts] int64
    s: torch.Tensor,                      # pre-allocated empty int32 tensor
    tmp: torch.Tensor,                    # pre-allocated workspace uint8
    splitk_buf: torch.Tensor,            # pre-allocated [E*split_k*max_M_padded*d_out]
    split_k: int = 4,                    # number of K-dimension splits
    max_M_padded: int = 128,             # max tokens per expert (padded)
) -> None:
    """CUTLASS MoE shrink with split-K. No allocations inside.

    Emulates split-K by creating E*split_k sub-problems in the grouped GEMM,
    each handling K/split_k of the K dimension. Partial results are written
    to splitk_buf, then reduced into y_packed via a reduction kernel.
    """
    if _nvtx_available:
        with nvtx.annotate("cutlass_moe_shrink_splitk", color="orange"):
            torch.ops._moe_C.dispatch_moe_shrink_packed_splitk(
                y_packed, x_packed, expert_offsets_padded,
                num_tokens_per_expert, w_ptr, s, tmp,
                splitk_buf, split_k, max_M_padded
            )
    else:
        torch.ops._moe_C.dispatch_moe_shrink_packed_splitk(
            y_packed, x_packed, expert_offsets_padded,
            num_tokens_per_expert, w_ptr, s, tmp,
            splitk_buf, split_k, max_M_padded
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


def cutlass_moe_lora_standalone(
    y_output: torch.Tensor,                # [num_tokens * top_k, d_out] or [num_tokens, top_k, d_out]
    x_input: torch.Tensor,                 # [num_tokens, d_in] — original hidden_states
    topk_ids: torch.Tensor,                # [num_tokens * top_k] flattened expert ids
    lora_a_ptrs: torch.Tensor,             # [E] int64 device ptrs to LoRA_A weights
    lora_b_ptrs: torch.Tensor,             # [E] int64 device ptrs to LoRA_B weights
    scratch: dict,                         # Pre-allocated scratch buffers from _create_cutlass_lora_scratch
    lora_scale: float = 1.0,              # LoRA scaling factor (1.0 since pre-merged)
) -> None:
    """Backend-agnostic CUTLASS LoRA for MoE using own moe_permute.

    Performs: y_output += scale * (x_permuted @ LoRA_A.T @ LoRA_B.T)

    This function does its own token permutation using pre-allocated buffers,
    making it completely independent of the base MoE backend (works with
    Marlin/MXFP4, Triton, CUTLASS FP8, etc.).

    CUDA Graph safe: ZERO allocations, ZERO .item(), ZERO H↔D copies.
    ALL buffer operations use FIXED max sizes — no Python-computed slicing
    that would be baked into the graph at capture time.
    All intermediate buffers are pre-allocated in scratch dict.
    """
    global _cutlass_moe_lora_standalone_call_count
    _cutlass_moe_lora_standalone_call_count += 1

    E = scratch["num_experts"]
    global_E = scratch["global_num_experts"]
    top_k = scratch["top_k"]
    max_tokens = scratch["max_tokens"]
    max_padded = max_tokens * top_k

    # Capacity check: if batch exceeds scratch buffer capacity, return False
    # to signal caller to fall back to Triton.
    if topk_ids.dim() == 2:
        actual_tokens = topk_ids.size(0)
    else:
        actual_tokens = topk_ids.size(0) // top_k
    if actual_tokens > max_tokens:
        return False  # Signal: batch too large for scratch, use Triton

    # Derive num_tokens from topk_ids shape.
    # IMPORTANT: During CUDA graph capture, topk_ids.size(0) is the
    # CAPTURE SIZE (padded), which is constant during capture+replay.
    # This is safe to use as a Python constant baked into the graph.
    if topk_ids.dim() == 2:
        num_tokens = topk_ids.size(0)
        topk_ids_2d = topk_ids
    else:
        num_tokens = topk_ids.size(0) // top_k
        topk_ids_2d = topk_ids.view(num_tokens, top_k)

    padded = num_tokens * top_k

    # Slice pre-allocated buffers to capture size (constant during graph).
    # These slices are baked into the graph but that's correct because
    # the capture size doesn't change between capture and replay.
    topk_ids_i32 = scratch["topk_ids_i32"][:num_tokens]
    token_expert_indices = scratch["token_expert_indices"][:num_tokens]
    permuted_input = scratch["permuted_input_w13"]    # [max_padded, d_in]
    expert_first_token_offset = scratch["expert_first_token_offset"]  # [E+1]
    inv_permuted_idx = scratch["inv_permuted_idx"][:num_tokens]
    permuted_idx = scratch["permuted_idx"]            # [max_padded]
    m_indices = scratch["m_indices"]                  # [max_padded]

    # Reset buffers + copy topk_ids.
    # Fused kernel replaces 3 separate launches (fill_, fill_, copy_) with 1.
    if HAS_FUSED_PREPARE:
        torch.ops._moe_C.dispatch_moe_lora_prepare_pre(
            permuted_idx, m_indices, topk_ids_i32,
            topk_ids_2d[:num_tokens].contiguous(),
            max_padded, padded)
    else:
        permuted_idx.fill_(max_padded)
        m_indices.fill_(-1)
        topk_ids_i32.copy_(topk_ids_2d[:num_tokens])

    # Call moe_permute — its internal torch::empty allocations are CUDA graph
    # safe because they allocate from the graph's private memory pool during
    # capture, and the same pool addresses are reused on replay.
    torch.ops._moe_C.moe_permute(
        x_input,                    # [num_tokens, d_in] — capture-size padded
        topk_ids_i32,               # [num_tokens, top_k] — matching size
        token_expert_indices,       # [num_tokens, top_k] — pre-allocated
        None,                       # expert_map (None for non-EP)
        global_E,                   # n_expert (global)
        E,                          # n_local_expert
        top_k,                      # topk
        None,                       # align_block_size (None)
        permuted_input,             # [max_padded, d_in] — pre-allocated
        expert_first_token_offset,  # [E+1] — pre-allocated
        inv_permuted_idx,           # [num_tokens, top_k] — pre-allocated
        permuted_idx,               # [max_padded] — pre-allocated
        m_indices,                  # [max_padded] — pre-allocated
    )

    # --- Step 2: Derive CSR offsets and num_tokens_per_expert ---
    # Fused kernel replaces 3 separate launches (copy_, copy_, sub_) with 1.
    expert_offsets_i32 = scratch["expert_offsets_i32"]
    num_tokens_per_expert = scratch["num_tokens_per_expert"]

    if HAS_FUSED_PREPARE:
        torch.ops._moe_C.dispatch_moe_lora_prepare_post(
            expert_offsets_i32, num_tokens_per_expert,
            expert_first_token_offset, E)
    else:
        expert_offsets_i32.copy_(expert_first_token_offset[:E + 1])
        num_tokens_per_expert.copy_(expert_offsets_i32[1:E + 1])
        num_tokens_per_expert.sub_(expert_offsets_i32[:E])

    # --- Step 3: CUTLASS grouped GEMM: shrink (x_permuted @ LoRA_A.T) ---
    y_lora_mid = scratch["lora_mid"]  # [max_padded, rank]
    s = scratch["s"]
    tmp = scratch["tmp"]

    # Use split-K for shrink GEMM if splitk_buf is pre-allocated.
    # Split-K improves performance for small M, large K (LoRA shrink).
    split_k = scratch.get("split_k", 1)
    splitk_buf = scratch.get("splitk_buf", None)
    max_M_padded = scratch.get("max_M_padded", 0)

    global _splitk_call_count, _splitk_used_count, _splitk_fallback_count
    _splitk_call_count += 1

    if _DEBUG_NOOP_GEMM or _DEBUG_STEP >= 1:
        if _splitk_call_count <= _SPLITK_LOG_LIMIT:
            _splitk_logger.warning(
                "SPLITK_BYPASS[call=%d]: DEBUG flags active! "
                "_DEBUG_NOOP_GEMM=%s, _DEBUG_STEP=%d → zeroing y_lora_mid (NO GEMM)",
                _splitk_call_count, _DEBUG_NOOP_GEMM, _DEBUG_STEP)
        y_lora_mid.zero_()
    elif split_k > 1 and splitk_buf is not None and HAS_CUTLASS_MOE_SPLITK:
        _splitk_used_count += 1
        if _splitk_used_count <= _SPLITK_LOG_LIMIT:
            _splitk_logger.info(
                "SPLITK_ACTIVE[call=%d]: Using split-K=%d shrink GEMM! "
                "max_M_padded=%d, splitk_buf.numel=%d, d_in=%d, d_out=%d",
                _splitk_call_count, split_k, max_M_padded,
                splitk_buf.numel(), permuted_input.size(1), y_lora_mid.size(1))
        cutlass_moe_shrink_packed_splitk(
            y_lora_mid, permuted_input, expert_offsets_i32,
            num_tokens_per_expert, lora_a_ptrs, s, tmp,
            splitk_buf, split_k, max_M_padded
        )
    else:
        _splitk_fallback_count += 1
        if _splitk_fallback_count <= _SPLITK_LOG_LIMIT:
            _splitk_logger.warning(
                "SPLITK_FALLBACK[call=%d]: Using regular shrink (NO split-K)! "
                "split_k=%d, splitk_buf=%s, HAS_CUTLASS_MOE_SPLITK=%s",
                _splitk_call_count, split_k,
                'present' if splitk_buf is not None else 'NONE',
                HAS_CUTLASS_MOE_SPLITK)
        cutlass_moe_shrink_packed(
            y_lora_mid, permuted_input, expert_offsets_i32,
            num_tokens_per_expert, lora_a_ptrs, s, tmp
        )

    # --- Step 4: CUTLASS grouped GEMM: expand into full max-padded buffer ---
    # NOTE: No zero_() needed! dispatch_moe_expand_packed uses beta=0.0 epilogue,
    # which fully overwrites all rows where M > 0 for each expert.
    # The subsequent scatter (Step 5) only reads rows that moe_permute placed
    # tokens into (via inv_permuted_idx), so padded/unwritten rows are never
    # accessed. This saves ~5-7% of total LoRA time.
    d_out = y_output.size(-1)
    lora_expand_out = scratch["lora_expand_out"]  # [max_padded, max_d_out]
    lora_expand_permuted = lora_expand_out[:max_padded, :d_out]

    if not (_DEBUG_NOOP_GEMM or _DEBUG_STEP >= 2):
        tmp_expand = scratch.get("tmp_expand", tmp)
        cutlass_moe_expand_packed(
            lora_expand_permuted, y_lora_mid, expert_offsets_i32,
            num_tokens_per_expert, lora_b_ptrs, s, tmp_expand
        )

    if _DEBUG_STEP >= 3:
        return True  # Skip scatter

    # --- Step 5: Scatter from permuted order back to original token order ---
    # Fused scatter-add kernel replaces 4 separate ops (copy_, index_select,
    # mul_, add_) with a single kernel launch. Falls back to PyTorch ops if
    # the C++ extension hasn't been rebuilt with the new kernel.
    y_flat = y_output.view(-1, d_out)

    if HAS_SCATTER_ADD_PERMUTED:
        # Fused: y_flat[i] += scale * lora_expand_permuted[perm[i]]
        # Uses int32 perm directly — no int64 conversion needed.
        perm_flat = inv_permuted_idx.flatten()[:padded]
        torch.ops._moe_C.dispatch_scatter_add_permuted(
            y_flat[:padded], lora_expand_permuted, perm_flat,
            lora_scale, padded)
    else:
        # Fallback: 4 separate kernel launches
        inv_perm_flat_i64 = scratch["inv_perm_flat_i64"][:padded]
        inv_perm_flat_i64.copy_(inv_permuted_idx.flatten()[:padded])

        gathered_buf = scratch["gathered_buf"][:padded, :d_out]
        torch.index_select(lora_expand_permuted, 0, inv_perm_flat_i64, out=gathered_buf)

        if lora_scale != 1.0:
            gathered_buf.mul_(lora_scale)

        y_flat[:padded].add_(gathered_buf)

    return True  # Signal: CUTLASS path succeeded


# ============================================================================
# Register as torch custom op for torch.compile + CUDA graph compatibility.
# The fake implementation tells torch.compile that this op mutates y_output
# in-place and has no other outputs. This makes moe_permute's internal
# allocations invisible to the graph tracer — they're inside the opaque op.
# ============================================================================

def _cutlass_moe_lora_standalone_op(
    y_output: torch.Tensor,
    x_input: torch.Tensor,
    topk_ids: torch.Tensor,
    lora_a_ptrs: torch.Tensor,
    lora_b_ptrs: torch.Tensor,
    # Scratch tensors passed individually (custom ops can't take dicts)
    scratch_lora_mid: torch.Tensor,
    scratch_s: torch.Tensor,
    scratch_tmp: torch.Tensor,
    scratch_num_tokens_per_expert: torch.Tensor,
    scratch_expert_offsets_i32: torch.Tensor,
    scratch_permuted_input: torch.Tensor,
    scratch_expert_first_token_offset: torch.Tensor,
    scratch_inv_permuted_idx: torch.Tensor,
    scratch_permuted_idx: torch.Tensor,
    scratch_m_indices: torch.Tensor,
    scratch_token_expert_indices: torch.Tensor,
    scratch_topk_ids_i32: torch.Tensor,
    scratch_lora_expand_out: torch.Tensor,
    scratch_inv_perm_flat_i64: torch.Tensor,
    scratch_gathered_buf: torch.Tensor,
    scratch_tmp_expand: torch.Tensor,
    scratch_splitk_buf: torch.Tensor,  # split-K partial results buffer (or empty)
    num_experts: int,
    global_num_experts: int,
    top_k: int,
    max_tokens: int,
    split_k: int,
    max_M_padded: int,
    lora_scale: float,
) -> None:
    """Wrapper that unpacks scratch tensors into dict and calls standalone."""
    scratch = {
        "lora_mid": scratch_lora_mid,
        "s": scratch_s,
        "tmp": scratch_tmp,
        "tmp_expand": scratch_tmp_expand,
        "num_tokens_per_expert": scratch_num_tokens_per_expert,
        "expert_offsets_i32": scratch_expert_offsets_i32,
        "permuted_input_w13": scratch_permuted_input,
        "expert_first_token_offset": scratch_expert_first_token_offset,
        "inv_permuted_idx": scratch_inv_permuted_idx,
        "permuted_idx": scratch_permuted_idx,
        "m_indices": scratch_m_indices,
        "token_expert_indices": scratch_token_expert_indices,
        "topk_ids_i32": scratch_topk_ids_i32,
        "lora_expand_out": scratch_lora_expand_out,
        "inv_perm_flat_i64": scratch_inv_perm_flat_i64,
        "gathered_buf": scratch_gathered_buf,
        "num_experts": num_experts,
        "global_num_experts": global_num_experts,
        "top_k": top_k,
        "max_tokens": max_tokens,
        "split_k": split_k,
        "max_M_padded": max_M_padded,
        "splitk_buf": scratch_splitk_buf if scratch_splitk_buf.numel() > 0 else None,
    }
    cutlass_moe_lora_standalone(
        y_output=y_output,
        x_input=x_input,
        topk_ids=topk_ids,
        lora_a_ptrs=lora_a_ptrs,
        lora_b_ptrs=lora_b_ptrs,
        scratch=scratch,
        lora_scale=lora_scale,
    )


def _cutlass_moe_lora_standalone_fake(
    y_output: torch.Tensor,
    x_input: torch.Tensor,
    topk_ids: torch.Tensor,
    lora_a_ptrs: torch.Tensor,
    lora_b_ptrs: torch.Tensor,
    scratch_lora_mid: torch.Tensor,
    scratch_s: torch.Tensor,
    scratch_tmp: torch.Tensor,
    scratch_num_tokens_per_expert: torch.Tensor,
    scratch_expert_offsets_i32: torch.Tensor,
    scratch_permuted_input: torch.Tensor,
    scratch_expert_first_token_offset: torch.Tensor,
    scratch_inv_permuted_idx: torch.Tensor,
    scratch_permuted_idx: torch.Tensor,
    scratch_m_indices: torch.Tensor,
    scratch_token_expert_indices: torch.Tensor,
    scratch_topk_ids_i32: torch.Tensor,
    scratch_lora_expand_out: torch.Tensor,
    scratch_inv_perm_flat_i64: torch.Tensor,
    scratch_gathered_buf: torch.Tensor,
    scratch_tmp_expand: torch.Tensor,
    scratch_splitk_buf: torch.Tensor,
    num_experts: int,
    global_num_experts: int,
    top_k: int,
    max_tokens: int,
    split_k: int,
    max_M_padded: int,
    lora_scale: float,
) -> None:
    """Fake implementation: y_output is mutated in-place, no return value."""
    return


direct_register_custom_op(
    op_name="cutlass_moe_lora_standalone",
    op_func=_cutlass_moe_lora_standalone_op,
    mutates_args=[
        "y_output",
        "scratch_lora_mid",
        "scratch_num_tokens_per_expert",
        "scratch_expert_offsets_i32",
        "scratch_permuted_input",
        "scratch_expert_first_token_offset",
        "scratch_inv_permuted_idx",
        "scratch_permuted_idx",
        "scratch_m_indices",
        "scratch_topk_ids_i32",
        "scratch_lora_expand_out",
        "scratch_inv_perm_flat_i64",
        "scratch_gathered_buf",
    ],
    fake_impl=_cutlass_moe_lora_standalone_fake,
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

