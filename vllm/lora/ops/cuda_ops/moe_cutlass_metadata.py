# SPDX-License-Identifier: Apache-2.0
"""
CUTLASS MoE buffer pre-allocation and metadata management.

CUDA Graph safe: ALL buffers pre-allocated at model init time.
ZERO dynamic allocation after init. ZERO host↔device copies in forward.

Buffers (base MoE):
- tmp, s, x_packed, y_packed, weights_packed_2d, w_ptr_device
- expert_offsets_padded, num_tokens_per_expert, sorted_token_ids
- expert_ids_scratch, num_tokens_post_pad

Buffers (LoRA-on-MoE):
- y_lora_mid: [max_padded, lora_rank] — shrink output scratch
- y_lora_out: [max_padded, d_out] — expand output scratch
- lora_a_ptr_device: [E] int64 — per-expert LoRA_A pointers
- lora_b_ptr_device: [E] int64 — per-expert LoRA_B pointers
- _lora_scale_value: Python float — stored at init, no .item() in forward
"""
import torch
from typing import List, Optional


class CutlassMoEMeta:
    """Manages ALL pre-allocated buffers for CUTLASS MoE Grouped GEMM + LoRA.

    Created once at model init. Every buffer is max-sized and device-resident.
    No allocation happens after __init__. Safe for CUDAgraph capture/replay.

    Usage (base MoE):
        meta = CutlassMoEMeta(max_tokens=2048, top_k=2, num_experts=8,
                              d_in=4096, d_out=1024)
        meta.set_expert_weights(expert_weight_list)

    Usage (base MoE + LoRA):
        meta = CutlassMoEMeta(max_tokens=2048, top_k=2, num_experts=8,
                              d_in=4096, d_out=1024, lora_rank=32)
        meta.set_expert_weights(expert_weight_list)
        meta.set_lora_weights(lora_a_list, lora_b_list, scale=1.0)
    """

    def __init__(
        self,
        max_tokens: int,
        top_k: int,
        num_experts: int,
        d_in: int,
        d_out: int,
        lora_rank: int = 0,
        block_size: int = 16,
        dtype: torch.dtype = torch.float16,
        device: torch.device = torch.device('cuda'),
        tmp_extra_bytes: int = 4 * 1024 * 1024,
    ):
        self.max_tokens = max_tokens
        self.top_k = top_k
        self.num_experts = num_experts
        self.d_in = d_in
        self.d_out = d_out
        self.lora_rank = lora_rank
        self.block_size = block_size
        self.dtype = dtype
        self.device = device

        self.max_tokens_padded = (
            max_tokens * top_k + num_experts * (block_size - 1)
        )
        self.max_blocks = (
            (self.max_tokens_padded + block_size - 1) // block_size
        )

        # ================================================================
        # BASE MOE BUFFERS — same as before
        # ================================================================

        self.x_packed = torch.zeros(
            self.max_tokens_padded, d_in, dtype=dtype, device=device
        )
        self.y_packed = torch.zeros(
            self.max_tokens_padded, d_out, dtype=dtype, device=device
        )
        self.weights_packed_2d = torch.zeros(
            self.max_tokens_padded, 1, dtype=torch.float32, device=device
        )
        self.sorted_token_ids = torch.zeros(
            self.max_tokens_padded, dtype=torch.int32, device=device
        )
        self.expert_ids_scratch = torch.zeros(
            self.max_blocks, dtype=torch.int32, device=device
        )
        self.num_tokens_post_pad = torch.zeros(
            1, dtype=torch.int32, device=device
        )
        self.expert_offsets_padded = torch.zeros(
            num_experts + 1, dtype=torch.int32, device=device
        )
        self.num_tokens_per_expert = torch.zeros(
            num_experts, dtype=torch.int32, device=device
        )
        self.w_ptr_device = torch.zeros(
            num_experts, dtype=torch.int64, device=device
        )
        self.s = torch.zeros(0, dtype=torch.int32, device=device)

        per_expert_bytes = (8 * 3 + 24 * 4 + 12)
        header_bytes = per_expert_bytes * num_experts
        total_tmp = header_bytes + 128 + tmp_extra_bytes
        self.tmp = torch.zeros(total_tmp, dtype=torch.uint8, device=device)

        # ================================================================
        # LORA BUFFERS — only allocated if lora_rank > 0
        # ================================================================

        if lora_rank > 0:
            # LoRA shrink output: x_packed @ LoRA_A.T → [max_padded, lora_rank]
            self.y_lora_mid = torch.zeros(
                self.max_tokens_padded, lora_rank, dtype=dtype, device=device
            )

            # LoRA expand output: y_lora_mid @ LoRA_B.T → [max_padded, d_out]
            self.y_lora_out = torch.zeros(
                self.max_tokens_padded, d_out, dtype=dtype, device=device
            )

            # Per-expert LoRA_A weight pointers [E] int64 (device-only)
            self.lora_a_ptr_device = torch.zeros(
                num_experts, dtype=torch.int64, device=device
            )

            # Per-expert LoRA_B weight pointers [E] int64 (device-only)
            self.lora_b_ptr_device = torch.zeros(
                num_experts, dtype=torch.int64, device=device
            )
        else:
            self.y_lora_mid = None
            self.y_lora_out = None
            self.lora_a_ptr_device = None
            self.lora_b_ptr_device = None

        # LoRA scale — device-resident [1] float32 tensor.
        # The graph re-reads this value from device memory on every replay.
        # To change: meta.lora_scale_device[0] = new_value (outside capture).
        # No .item() ever needed in forward — torch.mul reads it on-device.
        self.lora_scale_device = torch.zeros(1, dtype=torch.float32, device=device)
        self._lora_scale_value: float = 0.0  # Python copy for diagnostics only

    # ================================================================
    # BASE WEIGHT SETTERS (unchanged)
    # ================================================================

    def set_expert_weights(self, expert_weights: List[torch.Tensor]) -> None:
        """Set w_ptr_device from expert weight tensors.

        WARNING: Must be called OUTSIDE CUDA Graph capture.
        This performs a CPU→GPU copy (torch.Tensor.copy_) which is
        illegal during graph capture. Call at model init or weight swap.

        Args:
            expert_weights: [E] each [d_out, d_in] contiguous, on CUDA
        """
        assert not torch.cuda.is_current_stream_capturing(), \
            "set_expert_weights() must NOT be called during CUDA Graph capture"
        assert len(expert_weights) == self.num_experts
        for i, w in enumerate(expert_weights):
            assert w.is_cuda, f"Expert {i} weight must be on CUDA"
            assert w.is_contiguous(), f"Expert {i} weight must be contiguous"
            assert w.shape == (self.d_out, self.d_in), \
                f"Expert {i} shape {w.shape} != expected ({self.d_out}, {self.d_in})"
            assert w.dtype == self.dtype, \
                f"Expert {i} dtype {w.dtype} != expected {self.dtype}"
        ptrs = torch.tensor(
            [w.data_ptr() for w in expert_weights],
            dtype=torch.int64, device='cpu'
        )
        self.w_ptr_device.copy_(ptrs)

    # ================================================================
    # LORA WEIGHT SETTERS (new)
    # ================================================================

    def set_lora_weights(
        self,
        lora_a_list: List[torch.Tensor],
        lora_b_list: List[torch.Tensor],
        scale: float = 1.0,
    ) -> None:
        """Set per-expert LoRA A and B weight pointers + scale.

        WARNING: Must be called OUTSIDE CUDA Graph capture.
        This performs CPU→GPU copies which are illegal during capture.
        Call at model init or when LoRA adapters change.

        Args:
            lora_a_list: [E] each [lora_rank, d_in] contiguous CUDA (ColumnMajor B)
            lora_b_list: [E] each [d_out, lora_rank] contiguous CUDA (ColumnMajor B)
            scale: LoRA scaling factor (stored as Python float, no .item() ever)
        """
        assert not torch.cuda.is_current_stream_capturing(), \
            "set_lora_weights() must NOT be called during CUDA Graph capture"
        assert self.lora_rank > 0, "CutlassMoEMeta was created without lora_rank"
        assert len(lora_a_list) == self.num_experts
        assert len(lora_b_list) == self.num_experts

        # Validate LoRA_A shapes and dtypes
        for i, w in enumerate(lora_a_list):
            assert w.is_cuda, f"LoRA_A[{i}] must be on CUDA"
            assert w.is_contiguous(), f"LoRA_A[{i}] must be contiguous"
            assert w.shape == (self.lora_rank, self.d_in), \
                f"LoRA_A[{i}] shape {w.shape} != expected ({self.lora_rank}, {self.d_in})"
            assert w.dtype == self.dtype, \
                f"LoRA_A[{i}] dtype {w.dtype} != expected {self.dtype}"

        # Validate LoRA_B shapes and dtypes
        for i, w in enumerate(lora_b_list):
            assert w.is_cuda, f"LoRA_B[{i}] must be on CUDA"
            assert w.is_contiguous(), f"LoRA_B[{i}] must be contiguous"
            assert w.shape == (self.d_out, self.lora_rank), \
                f"LoRA_B[{i}] shape {w.shape} != expected ({self.d_out}, {self.lora_rank})"
            assert w.dtype == self.dtype, \
                f"LoRA_B[{i}] dtype {w.dtype} != expected {self.dtype}"

        a_ptrs = torch.tensor(
            [w.data_ptr() for w in lora_a_list],
            dtype=torch.int64, device='cpu'
        )
        self.lora_a_ptr_device.copy_(a_ptrs)

        b_ptrs = torch.tensor(
            [w.data_ptr() for w in lora_b_list],
            dtype=torch.int64, device='cpu'
        )
        self.lora_b_ptr_device.copy_(b_ptrs)

        # Store scale in device tensor — graph re-reads on replay
        self.lora_scale_device[0] = float(scale)
        self._lora_scale_value = float(scale)  # Python copy for diagnostics

    @property
    def lora_scale(self) -> float:
        """LoRA scale as Python float. Graph-safe: no D→H read."""
        return self._lora_scale_value

    @property
    def has_lora(self) -> bool:
        """Whether LoRA buffers are allocated."""
        return self.lora_rank > 0 and self.y_lora_mid is not None

    # ================================================================
    # DIAGNOSTICS
    # ================================================================

    @property
    def buffer_memory_mb(self) -> float:
        """Total pre-allocated buffer memory in MB."""
        total = 0
        for attr in ['x_packed', 'y_packed', 'weights_packed_2d',
                      'sorted_token_ids', 'expert_ids_scratch',
                      'num_tokens_post_pad', 'expert_offsets_padded',
                      'num_tokens_per_expert', 'w_ptr_device', 's', 'tmp',
                      'y_lora_mid', 'y_lora_out',
                      'lora_a_ptr_device', 'lora_b_ptr_device',
                      'lora_scale_device']:
            t = getattr(self, attr, None)
            if t is not None:
                total += t.nelement() * t.element_size()
        return total / (1024 * 1024)

    def __repr__(self) -> str:
        lora_str = f", lora_rank={self.lora_rank}" if self.lora_rank > 0 else ""
        return (
            f"CutlassMoEMeta("
            f"max_tokens={self.max_tokens}, top_k={self.top_k}, "
            f"E={self.num_experts}, d_in={self.d_in}, d_out={self.d_out}"
            f"{lora_str}, "
            f"max_padded={self.max_tokens_padded}, "
            f"memory={self.buffer_memory_mb:.1f}MB)"
        )