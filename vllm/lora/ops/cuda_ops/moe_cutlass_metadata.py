# SPDX-License-Identifier: Apache-2.0
"""
CUTLASS MoE buffer pre-allocation and metadata management.

CUDA Graph safe: ALL buffers pre-allocated at model init time.
ZERO dynamic allocation after init. ZERO host↔device copies in forward.

Buffers:
- tmp: CUTLASS problem arrays + workspace
- s: legacy empty int32 arg (required by C++ API signature)
- x_packed / y_packed: expert-major packed I/O
- w_ptr_device: device-resident expert weight pointers
- expert_offsets_padded / num_tokens_per_expert: routing metadata
- sorted_token_ids: permuted indices from moe_align_block_size
- expert_ids_scratch: expert ID per block (from moe_align_block_size)
- num_tokens_post_pad: valid token count after padding [1] int32
- weights_packed: router weights in packed order
"""
import torch
from typing import List


class CutlassMoEMeta:
    """Manages ALL pre-allocated buffers for CUTLASS MoE Grouped GEMM.

    Created once at model init. Every buffer is max-sized and device-resident.
    No allocation happens after __init__. Safe for CUDAgraph capture/replay.

    Usage:
        meta = CutlassMoEMeta(
            max_tokens=2048, top_k=2, num_experts=8,
            d_in=4096, d_out=1024, block_size=16,
            dtype=torch.float16, device='cuda'
        )
        meta.set_expert_weights(expert_weight_list)

        # In forward (ZERO allocations):
        from .moe_cutlass_ops import cutlass_moe_shrink_packed
        meta.y_packed.zero_()
        cutlass_moe_shrink_packed(
            meta.y_packed, meta.x_packed,
            meta.expert_offsets_padded, meta.num_tokens_per_expert,
            meta.w_ptr_device, meta.s, meta.tmp
        )
    """

    def __init__(
        self,
        max_tokens: int,
        top_k: int,
        num_experts: int,
        d_in: int,
        d_out: int,
        block_size: int = 16,
        dtype: torch.dtype = torch.float16,
        device: torch.device = torch.device('cuda'),
        tmp_extra_bytes: int = 4 * 1024 * 1024,  # 4MB extra for CUTLASS workspace
    ):
        self.max_tokens = max_tokens
        self.top_k = top_k
        self.num_experts = num_experts
        self.d_in = d_in
        self.d_out = d_out
        self.block_size = block_size
        self.dtype = dtype
        self.device = device

        # Max padded size: each token can go to top_k experts,
        # each expert's count is padded to block_size
        self.max_tokens_padded = (
            max_tokens * top_k + num_experts * (block_size - 1)
        )
        self.max_blocks = (
            (self.max_tokens_padded + block_size - 1) // block_size
        )

        # ================================================================
        # PRE-ALLOCATE ALL BUFFERS — nothing allocated after this point
        # ================================================================

        # -- Packed I/O buffers (expert-major, zero-padded) --
        self.x_packed = torch.zeros(
            self.max_tokens_padded, d_in, dtype=dtype, device=device
        )
        self.y_packed = torch.zeros(
            self.max_tokens_padded, d_out, dtype=dtype, device=device
        )

        # -- Router weights packed as 2D [max_padded, 1] for broadcast multiply --
        # Pre-shaped to avoid unsqueeze() in forward (zero new tensor objects).
        # Fill column 0 during packing: meta.weights_packed_2d[:n, 0] = weights
        self.weights_packed_2d = torch.zeros(
            self.max_tokens_padded, 1, dtype=torch.float32, device=device
        )

        # -- Sorted token IDs (output of moe_align_block_size) --
        self.sorted_token_ids = torch.zeros(
            self.max_tokens_padded, dtype=torch.int32, device=device
        )

        # -- Expert IDs per block (output of moe_align_block_size) --
        self.expert_ids_scratch = torch.zeros(
            self.max_blocks, dtype=torch.int32, device=device
        )

        # -- Number of valid tokens after padding [1] int32 --
        self.num_tokens_post_pad = torch.zeros(
            1, dtype=torch.int32, device=device
        )

        # -- Expert routing metadata --
        self.expert_offsets_padded = torch.zeros(
            num_experts + 1, dtype=torch.int32, device=device
        )
        self.num_tokens_per_expert = torch.zeros(
            num_experts, dtype=torch.int32, device=device
        )

        # -- Device-resident weight pointers (Risk 9: no H→D copy in forward) --
        self.w_ptr_device = torch.zeros(
            num_experts, dtype=torch.int64, device=device
        )

        # -- Legacy 's' arg required by C++ dispatch signature --
        # Pre-allocated once, empty, never changes
        self.s = torch.zeros(0, dtype=torch.int32, device=device)

        # -- CUTLASS tmp buffer: problem arrays + aligned workspace --
        per_expert_bytes = (
            8 * 3 +   # 3 pointer arrays (8 bytes each)
            24 * 4 +   # 4 stride arrays (~24 bytes each)
            12          # problem shape (3 x int32)
        )
        header_bytes = per_expert_bytes * num_experts
        total_tmp = header_bytes + 128 + tmp_extra_bytes  # 128 for alignment
        self.tmp = torch.zeros(total_tmp, dtype=torch.uint8, device=device)

    def set_expert_weights(self, expert_weights: List[torch.Tensor]) -> None:
        """Set w_ptr_device from a list of expert weight tensors.

        Call at model init or when weights change (outside CUDAgraph capture).
        In-place update to w_ptr_device is graph-replay-safe (Risk 12).

        Args:
            expert_weights: List of [d_out, d_in] tensors (ColumnMajor B)
        """
        assert len(expert_weights) == self.num_experts
        ptrs = torch.tensor(
            [w.data_ptr() for w in expert_weights],
            dtype=torch.int64, device='cpu'
        )
        self.w_ptr_device.copy_(ptrs)

    def update_expert_weight(self, expert_id: int, new_weight: torch.Tensor) -> None:
        """Update a single expert's weight pointer in-place.

        CUDAgraph-safe: precompute_moe_gemm_args re-reads w_ptr_device
        from device memory on every replay.
        """
        self.w_ptr_device[expert_id] = new_weight.data_ptr()

    @property
    def buffer_memory_mb(self) -> float:
        """Total pre-allocated buffer memory in MB."""
        total = 0
        for attr in ['x_packed', 'y_packed', 'weights_packed_2d',
                      'sorted_token_ids', 'expert_ids_scratch',
                      'num_tokens_post_pad', 'expert_offsets_padded',
                      'num_tokens_per_expert', 'w_ptr_device', 's', 'tmp']:
            t = getattr(self, attr)
            total += t.nelement() * t.element_size()
        return total / (1024 * 1024)

    def __repr__(self) -> str:
        return (
            f"CutlassMoEMeta("
            f"max_tokens={self.max_tokens}, top_k={self.top_k}, "
            f"E={self.num_experts}, d_in={self.d_in}, d_out={self.d_out}, "
            f"max_padded={self.max_tokens_padded}, "
            f"memory={self.buffer_memory_mb:.1f}MB)"
        )