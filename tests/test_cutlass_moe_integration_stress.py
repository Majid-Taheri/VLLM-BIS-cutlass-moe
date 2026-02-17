"""
Integration stress test for CUTLASS MoE Grouped GEMM under real vLLM conditions.

Tests:
1. Uneven token distribution (random routing, empty experts, tiny/large counts)
2. top_k=2 (token duplication + packing)
3. Numerical correctness vs PyTorch reference
4. Zero-token expert safety (no crash)
5. CUDA Graph safety (zero allocation in forward)

Run on EC2:
    conda activate vllm_main
    cd /fsx/tahemaji/codes/VLLM-BIS
    python tests/test_cutlass_moe_integration_stress.py
"""
import torch
import sys
import math

from vllm.lora.ops.cuda_ops.moe_cutlass_metadata import CutlassMoEMeta
from vllm.lora.ops.cuda_ops.moe_cutlass_ops import (
    cutlass_moe_shrink_packed,
    HAS_CUTLASS_MOE,
)


def build_packed_data(
    x: torch.Tensor,          # [num_tokens, d_in]
    topk_ids: torch.Tensor,   # [num_tokens, top_k] int32
    topk_weights: torch.Tensor,  # [num_tokens, top_k] float32
    num_experts: int,
    block_size: int,
    meta: CutlassMoEMeta,
):
    """Pack tokens into expert-major order with block padding.

    This simulates what vLLM's moe_align_block_size + moe_pack_tensors do.
    Implemented in pure PyTorch (CPU logic OK for test — not for production).
    Writes directly into meta's pre-allocated buffers.

    Returns: total_padded (int)
    """
    num_tokens, top_k = topk_ids.shape
    d_in = x.shape[1]
    device = x.device

    # Flatten to (expert_id, token_id, weight) triples
    expert_ids_flat = topk_ids.reshape(-1)  # [num_tokens * top_k]
    token_ids_flat = torch.arange(num_tokens, device=device).unsqueeze(1).expand(-1, top_k).reshape(-1)
    weights_flat = topk_weights.reshape(-1)

    # Sort by expert
    sort_idx = torch.argsort(expert_ids_flat, stable=True)
    expert_ids_sorted = expert_ids_flat[sort_idx]
    token_ids_sorted = token_ids_flat[sort_idx]
    weights_sorted = weights_flat[sort_idx]

    # Count real tokens per expert
    counts = torch.zeros(num_experts, dtype=torch.int32, device=device)
    for e in range(num_experts):
        counts[e] = (expert_ids_sorted == e).sum().item()

    # Pad counts to block_size
    padded_counts = ((counts + block_size - 1) // block_size) * block_size

    # Build CSR offsets
    offsets = torch.zeros(num_experts + 1, dtype=torch.int32, device=device)
    offsets[1:] = torch.cumsum(padded_counts, dim=0)
    total_padded = offsets[-1].item()

    # Write into meta buffers
    meta.expert_offsets_padded[:num_experts + 1] = offsets
    meta.num_tokens_per_expert[:num_experts] = counts

    # Zero packed buffers (padding = zero)
    meta.x_packed[:total_padded].zero_()
    meta.weights_packed_2d[:total_padded].zero_()

    # Pack data per expert
    pos = 0
    for e in range(num_experts):
        mask = (expert_ids_sorted == e)
        tids = token_ids_sorted[mask]
        wts = weights_sorted[mask]
        n = len(tids)
        start = offsets[e].item()

        if n > 0:
            meta.x_packed[start:start + n] = x[tids]
            meta.weights_packed_2d[start:start + n, 0] = wts

        pos += n

    return total_padded, token_ids_sorted, weights_sorted, expert_ids_sorted


def compute_reference(
    x: torch.Tensor,          # [num_tokens, d_in]
    expert_weights: list,      # [E] each [d_out, d_in]
    topk_ids: torch.Tensor,   # [num_tokens, top_k]
    topk_weights: torch.Tensor,  # [num_tokens, top_k]
    num_experts: int,
) -> torch.Tensor:
    """Compute reference MoE output: y[t] = sum_k w_k * Expert_k(x[t])."""
    num_tokens = x.shape[0]
    d_out = expert_weights[0].shape[0]
    top_k = topk_ids.shape[1]
    y = torch.zeros(num_tokens, d_out, dtype=x.dtype, device=x.device)

    for t in range(num_tokens):
        for k in range(top_k):
            eid = topk_ids[t, k].item()
            w = topk_weights[t, k].item()
            # Y = X @ W.T (ColumnMajor B convention)
            y[t] += w * (x[t:t+1] @ expert_weights[eid].t()).squeeze(0)

    return y


def test_uneven_distribution():
    """Test 1: Random routing with uneven token distribution."""
    E = 16
    d_in = 256
    d_out = 128
    num_tokens = 512
    top_k = 2
    block_size = 16

    print(f"  Config: E={E}, d_in={d_in}, d_out={d_out}, tokens={num_tokens}, top_k={top_k}")

    meta = CutlassMoEMeta(
        max_tokens=num_tokens, top_k=top_k, num_experts=E,
        d_in=d_in, d_out=d_out, block_size=block_size,
        dtype=torch.float16, device='cuda',
    )

    # Expert weights
    expert_weights = [
        torch.randn(d_out, d_in, dtype=torch.float16, device='cuda').contiguous()
        for _ in range(E)
    ]
    meta.set_expert_weights(expert_weights)

    # Random routing: force some experts to get 0 tokens
    # by using only experts 0..E-3 (experts E-2 and E-1 get nothing)
    x = torch.randn(num_tokens, d_in, dtype=torch.float16, device='cuda')
    topk_ids = torch.randint(0, E - 2, (num_tokens, top_k), dtype=torch.int32, device='cuda')
    topk_weights = torch.softmax(torch.randn(num_tokens, top_k, device='cuda'), dim=1).float()

    # Pack
    total_padded, tok_ids, wts, exp_ids = build_packed_data(
        x, topk_ids, topk_weights, E, block_size, meta
    )

    # Print distribution
    counts = meta.num_tokens_per_expert[:E].cpu().tolist()
    offsets = meta.expert_offsets_padded[:E + 1].cpu().tolist()
    print(f"  Token distribution: {counts}")
    print(f"  CSR offsets: {offsets}")
    print(f"  Total padded: {total_padded}")
    print(f"  Experts with 0 tokens: {sum(1 for c in counts if c == 0)}")

    # Run CUTLASS GEMM
    meta.y_packed[:total_padded].zero_()
    cutlass_moe_shrink_packed(
        meta.y_packed, meta.x_packed,
        meta.expert_offsets_padded, meta.num_tokens_per_expert,
        meta.w_ptr_device, meta.s, meta.tmp,
    )
    torch.cuda.synchronize()

    # Scatter back to token-major with router weight scaling
    y_cutlass = torch.zeros(num_tokens, d_out, dtype=torch.float16, device='cuda')

    # Reconstruct scatter: for each packed row, find original token and accumulate
    pos = 0
    for e in range(E):
        n = counts[e]
        start = offsets[e]
        if n == 0:
            continue
        mask = (exp_ids == e)
        tids = tok_ids[mask]
        wts_e = wts[mask]
        for i in range(n):
            tid = tids[i].item()
            w = wts_e[i].item()
            y_cutlass[tid] += w * meta.y_packed[start + i]

    # Reference
    y_ref = compute_reference(x, expert_weights, topk_ids, topk_weights, E)

    # Compare
    abs_err = (y_cutlass.float() - y_ref.float()).abs().max().item()
    ref_max = y_ref.float().abs().max().item()
    rel_err = abs_err / (ref_max + 1e-8)
    print(f"  Output norm (CUTLASS): {y_cutlass.float().norm().item():.4f}")
    print(f"  Output norm (ref):     {y_ref.float().norm().item():.4f}")
    print(f"  Max abs error: {abs_err:.6f}")
    print(f"  Max rel error: {rel_err:.6f}")
    assert rel_err < 0.01, f"Relative error too high: {rel_err}"
    return True


def test_zero_token_experts():
    """Test 2: Explicitly test experts with 0 tokens don't crash."""
    E = 8
    d_in = 256
    d_out = 128
    num_tokens = 64
    top_k = 1
    block_size = 16

    meta = CutlassMoEMeta(
        max_tokens=num_tokens, top_k=top_k, num_experts=E,
        d_in=d_in, d_out=d_out, block_size=block_size,
        dtype=torch.float16, device='cuda',
    )

    expert_weights = [
        torch.randn(d_out, d_in, dtype=torch.float16, device='cuda').contiguous()
        for _ in range(E)
    ]
    meta.set_expert_weights(expert_weights)

    # Route ALL tokens to expert 0 only — experts 1..7 get 0 tokens
    x = torch.randn(num_tokens, d_in, dtype=torch.float16, device='cuda')
    topk_ids = torch.zeros(num_tokens, top_k, dtype=torch.int32, device='cuda')
    topk_weights = torch.ones(num_tokens, top_k, dtype=torch.float32, device='cuda')

    total_padded, _, _, _ = build_packed_data(x, topk_ids, topk_weights, E, block_size, meta)

    counts = meta.num_tokens_per_expert[:E].cpu().tolist()
    print(f"  Token distribution: {counts}")
    print(f"  Experts with 0 tokens: {sum(1 for c in counts if c == 0)}")
    assert counts[0] == num_tokens
    assert all(c == 0 for c in counts[1:])

    # Should NOT crash
    meta.y_packed[:total_padded].zero_()
    cutlass_moe_shrink_packed(
        meta.y_packed, meta.x_packed,
        meta.expert_offsets_padded, meta.num_tokens_per_expert,
        meta.w_ptr_device, meta.s, meta.tmp,
    )
    torch.cuda.synchronize()

    # Verify correctness for expert 0
    offset_0 = meta.expert_offsets_padded[0].item()
    y_cutlass_e0 = meta.y_packed[offset_0:offset_0 + num_tokens]
    y_ref_e0 = x @ expert_weights[0].t()

    rel_err = (y_cutlass_e0.float() - y_ref_e0.float()).abs().max().item() / (y_ref_e0.float().abs().max().item() + 1e-8)
    print(f"  Expert 0 rel error: {rel_err:.6f}")
    assert rel_err < 0.01
    return True


def test_tiny_expert_counts():
    """Test 3: Some experts get 1-3 tokens (edge case for TileShape alignment)."""
    E = 8
    d_in = 256
    d_out = 128
    block_size = 16

    # Manually assign: expert 0 gets 1 token, expert 1 gets 2, ..., expert 7 gets 0
    assignments = [1, 2, 3, 64, 64, 64, 32, 0]
    num_tokens = sum(assignments)

    meta = CutlassMoEMeta(
        max_tokens=num_tokens, top_k=1, num_experts=E,
        d_in=d_in, d_out=d_out, block_size=block_size,
        dtype=torch.float16, device='cuda',
    )

    expert_weights = [
        torch.randn(d_out, d_in, dtype=torch.float16, device='cuda').contiguous()
        for _ in range(E)
    ]
    meta.set_expert_weights(expert_weights)

    # Build topk_ids with exact distribution
    x = torch.randn(num_tokens, d_in, dtype=torch.float16, device='cuda')
    topk_ids_list = []
    for eid, count in enumerate(assignments):
        topk_ids_list.extend([eid] * count)
    topk_ids = torch.tensor(topk_ids_list, dtype=torch.int32, device='cuda').unsqueeze(1)
    topk_weights = torch.ones(num_tokens, 1, dtype=torch.float32, device='cuda')

    total_padded, tok_ids, wts, exp_ids = build_packed_data(
        x, topk_ids, topk_weights, E, block_size, meta
    )

    counts = meta.num_tokens_per_expert[:E].cpu().tolist()
    print(f"  Assigned: {assignments}")
    print(f"  Counted:  {counts}")
    assert counts == assignments

    meta.y_packed[:total_padded].zero_()
    cutlass_moe_shrink_packed(
        meta.y_packed, meta.x_packed,
        meta.expert_offsets_padded, meta.num_tokens_per_expert,
        meta.w_ptr_device, meta.s, meta.tmp,
    )
    torch.cuda.synchronize()

    # Check per-expert correctness
    offsets = meta.expert_offsets_padded[:E + 1].cpu().tolist()
    max_err = 0.0
    for e in range(E):
        n = counts[e]
        if n == 0:
            continue
        start = offsets[e]
        y_e = meta.y_packed[start:start + n]
        x_e = meta.x_packed[start:start + n]
        y_ref_e = x_e @ expert_weights[e].t()
        err = (y_e.float() - y_ref_e.float()).abs().max().item() / (y_ref_e.float().abs().max().item() + 1e-8)
        max_err = max(max_err, err)
        print(f"  Expert {e} (n={n}): rel_err={err:.6f}")

    assert max_err < 0.01, f"Max expert rel error: {max_err}"
    return True


def test_cuda_graph_safety():
    """Test 4: Zero CUDA allocation in forward after warmup."""
    E = 8
    d_in = 256
    d_out = 128
    num_tokens = 256
    top_k = 2
    block_size = 16

    meta = CutlassMoEMeta(
        max_tokens=num_tokens, top_k=top_k, num_experts=E,
        d_in=d_in, d_out=d_out, block_size=block_size,
        dtype=torch.float16, device='cuda',
    )

    expert_weights = [
        torch.randn(d_out, d_in, dtype=torch.float16, device='cuda').contiguous()
        for _ in range(E)
    ]
    meta.set_expert_weights(expert_weights)

    x = torch.randn(num_tokens, d_in, dtype=torch.float16, device='cuda')
    topk_ids = torch.randint(0, E, (num_tokens, top_k), dtype=torch.int32, device='cuda')
    topk_weights = torch.softmax(torch.randn(num_tokens, top_k, device='cuda'), dim=1).float()

    total_padded, _, _, _ = build_packed_data(x, topk_ids, topk_weights, E, block_size, meta)

    # Warmup
    meta.y_packed[:total_padded].zero_()
    cutlass_moe_shrink_packed(
        meta.y_packed, meta.x_packed,
        meta.expert_offsets_padded, meta.num_tokens_per_expert,
        meta.w_ptr_device, meta.s, meta.tmp,
    )
    torch.cuda.synchronize()

    # Measure
    torch.cuda.reset_peak_memory_stats()
    mem_before = torch.cuda.memory_allocated()

    meta.y_packed[:total_padded].zero_()
    cutlass_moe_shrink_packed(
        meta.y_packed, meta.x_packed,
        meta.expert_offsets_padded, meta.num_tokens_per_expert,
        meta.w_ptr_device, meta.s, meta.tmp,
    )
    torch.cuda.synchronize()

    mem_after = torch.cuda.memory_allocated()
    delta = mem_after - mem_before
    print(f"  Memory before: {mem_before / 1024:.0f} KB")
    print(f"  Memory after:  {mem_after / 1024:.0f} KB")
    print(f"  Delta: {delta} bytes")
    assert delta == 0, f"Memory increased by {delta} bytes in forward!"
    return True


if __name__ == "__main__":
    assert HAS_CUTLASS_MOE, "CUTLASS MoE ops not available"

    tests = [
        ("Uneven distribution (E=16, top_k=2, 512 tokens)", test_uneven_distribution),
        ("Zero-token experts safety", test_zero_token_experts),
        ("Tiny expert counts (1-3 tokens)", test_tiny_expert_counts),
        ("CUDA Graph safety (zero alloc)", test_cuda_graph_safety),
    ]

    print("=" * 70)
    print("CUTLASS MoE Integration Stress Test")
    print("=" * 70)

    passed = 0
    failed = 0
    for name, fn in tests:
        print(f"\n[TEST] {name}")
        try:
            fn()
            print(f"  ✅ PASSED")
            passed += 1
        except Exception as e:
            print(f"  ❌ FAILED: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    print(f"\n{'=' * 70}")
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)}")
    print(f"{'=' * 70}")
    sys.exit(1 if failed > 0 else 0)