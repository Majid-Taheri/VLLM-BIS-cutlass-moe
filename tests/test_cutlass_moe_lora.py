"""
Correctness + CUDA Graph safety test for MoE + LoRA CUTLASS path.

Tests:
1. Base + LoRA correctness: Y = X @ W^T + scale * (X @ A^T @ B^T) per expert
2. Uneven expert distribution with LoRA
3. Zero-token expert with LoRA (must not crash)
4. CUDA Graph safety: zero memory delta

Run on EC2:
    conda activate vllm_main
    cd /fsx/tahemaji/codes/VLLM-BIS
    python tests/test_cutlass_moe_lora.py
"""
import torch
import sys

from vllm.lora.ops.cuda_ops.moe_cutlass_metadata import CutlassMoEMeta
from vllm.lora.ops.cuda_ops.moe_cutlass_ops import (
    cutlass_moe_shrink_packed,
    cutlass_moe_lora_forward,
    HAS_CUTLASS_MOE,
)


def test_base_plus_lora_correctness():
    """Test 1: Y = X @ W^T + scale * (X @ A^T @ B^T), uniform distribution."""
    E = 4
    d_in = 256
    d_out = 128
    lora_rank = 32
    tpe = 32  # tokens per expert
    scale = 0.5

    meta = CutlassMoEMeta(
        max_tokens=E * tpe, top_k=1, num_experts=E,
        d_in=d_in, d_out=d_out, lora_rank=lora_rank,
        dtype=torch.float16, device='cuda',
    )

    # Base weights [d_out, d_in]
    W_base = [torch.randn(d_out, d_in, dtype=torch.float16, device='cuda').contiguous() for _ in range(E)]
    meta.set_expert_weights(W_base)

    # LoRA weights
    A = [torch.randn(lora_rank, d_in, dtype=torch.float16, device='cuda').contiguous() for _ in range(E)]
    B = [torch.randn(d_out, lora_rank, dtype=torch.float16, device='cuda').contiguous() for _ in range(E)]
    meta.set_lora_weights(A, B, scale=scale)

    # Pack input
    total = E * tpe
    meta.x_packed[:total] = torch.randn(total, d_in, dtype=torch.float16, device='cuda')

    # Set offsets
    for e in range(E + 1):
        meta.expert_offsets_padded[e] = e * tpe
    for e in range(E):
        meta.num_tokens_per_expert[e] = tpe

    # Step 1: Base GEMM
    meta.y_packed.zero_()
    cutlass_moe_shrink_packed(
        meta.y_packed, meta.x_packed,
        meta.expert_offsets_padded, meta.num_tokens_per_expert,
        meta.w_ptr_device, meta.s, meta.tmp,
    )
    torch.cuda.synchronize()

    # Step 2: LoRA accumulation
    cutlass_moe_lora_forward(
        meta.y_packed, meta.x_packed,
        meta.expert_offsets_padded, meta.num_tokens_per_expert,
        meta.lora_a_ptr_device, meta.lora_b_ptr_device,
        meta.y_lora_mid, meta.y_lora_out,
        meta.lora_scale_device,
        meta.s, meta.tmp,
    )
    torch.cuda.synchronize()

    # Reference: Y_ref = X @ W^T + scale * (X @ A^T @ B^T)
    y_ref = torch.zeros(total, d_out, dtype=torch.float16, device='cuda')
    for e in range(E):
        s_idx = e * tpe
        e_idx = s_idx + tpe
        x_e = meta.x_packed[s_idx:e_idx]
        y_base = x_e @ W_base[e].t()
        y_lora = x_e @ A[e].t() @ B[e].t()
        y_ref[s_idx:e_idx] = y_base + scale * y_lora

    # Compare
    abs_err = (meta.y_packed[:total].float() - y_ref.float()).abs().max().item()
    ref_max = y_ref.float().abs().max().item()
    rel_err = abs_err / (ref_max + 1e-8)
    print(f"  Output norm (CUTLASS): {meta.y_packed[:total].float().norm().item():.4f}")
    print(f"  Output norm (ref):     {y_ref.float().norm().item():.4f}")
    print(f"  Max rel error: {rel_err:.6f}")
    assert rel_err < 0.01, f"Relative error too high: {rel_err}"
    return True


def test_uneven_distribution_with_lora():
    """Test 2: Uneven expert distribution + LoRA."""
    E = 8
    d_in = 256
    d_out = 128
    lora_rank = 32
    block_size = 16
    scale = 0.3

    # Uneven: [3, 7, 0, 15, 64, 1, 32, 0]
    assignments = [3, 7, 0, 15, 64, 1, 32, 0]
    num_tokens = sum(assignments)

    meta = CutlassMoEMeta(
        max_tokens=num_tokens, top_k=1, num_experts=E,
        d_in=d_in, d_out=d_out, lora_rank=lora_rank,
        block_size=block_size, dtype=torch.float16, device='cuda',
    )

    W_base = [torch.randn(d_out, d_in, dtype=torch.float16, device='cuda').contiguous() for _ in range(E)]
    A = [torch.randn(lora_rank, d_in, dtype=torch.float16, device='cuda').contiguous() for _ in range(E)]
    B = [torch.randn(d_out, lora_rank, dtype=torch.float16, device='cuda').contiguous() for _ in range(E)]
    meta.set_expert_weights(W_base)
    meta.set_lora_weights(A, B, scale=scale)

    # Build packed data with block padding
    padded_counts = [((c + block_size - 1) // block_size) * block_size for c in assignments]
    offsets = [0]
    for pc in padded_counts:
        offsets.append(offsets[-1] + pc)
    total_padded = offsets[-1]

    meta.x_packed[:total_padded].zero_()
    x_per_expert = []
    for e in range(E):
        n = assignments[e]
        start = offsets[e]
        if n > 0:
            x_e = torch.randn(n, d_in, dtype=torch.float16, device='cuda')
            meta.x_packed[start:start + n] = x_e
            x_per_expert.append(x_e)
        else:
            x_per_expert.append(None)
        meta.expert_offsets_padded[e] = offsets[e]
        meta.num_tokens_per_expert[e] = assignments[e]
    meta.expert_offsets_padded[E] = offsets[E]

    counts_str = meta.num_tokens_per_expert[:E].cpu().tolist()
    print(f"  Distribution: {counts_str}")
    print(f"  Total padded: {total_padded}")

    # Base GEMM
    meta.y_packed[:total_padded].zero_()
    cutlass_moe_shrink_packed(
        meta.y_packed, meta.x_packed,
        meta.expert_offsets_padded, meta.num_tokens_per_expert,
        meta.w_ptr_device, meta.s, meta.tmp,
    )
    torch.cuda.synchronize()

    # LoRA
    cutlass_moe_lora_forward(
        meta.y_packed, meta.x_packed,
        meta.expert_offsets_padded, meta.num_tokens_per_expert,
        meta.lora_a_ptr_device, meta.lora_b_ptr_device,
        meta.y_lora_mid, meta.y_lora_out,
        meta.lora_scale_device,
        meta.s, meta.tmp,
    )
    torch.cuda.synchronize()

    # Reference per expert
    max_err = 0.0
    for e in range(E):
        n = assignments[e]
        if n == 0:
            continue
        start = offsets[e]
        y_cutlass_e = meta.y_packed[start:start + n]
        x_e = x_per_expert[e]
        y_ref_e = x_e @ W_base[e].t() + scale * (x_e @ A[e].t() @ B[e].t())
        err = (y_cutlass_e.float() - y_ref_e.float()).abs().max().item() / (y_ref_e.float().abs().max().item() + 1e-8)
        max_err = max(max_err, err)
        print(f"  Expert {e} (n={n}): rel_err={err:.6f}")

    assert max_err < 0.01, f"Max expert rel error: {max_err}"
    return True


def test_zero_token_expert_with_lora():
    """Test 3: All tokens to expert 0, experts 1-3 empty. LoRA must not crash."""
    E = 4
    d_in = 256
    d_out = 128
    lora_rank = 32
    num_tokens = 64
    scale = 1.0

    meta = CutlassMoEMeta(
        max_tokens=num_tokens, top_k=1, num_experts=E,
        d_in=d_in, d_out=d_out, lora_rank=lora_rank,
        dtype=torch.float16, device='cuda',
    )

    W_base = [torch.randn(d_out, d_in, dtype=torch.float16, device='cuda').contiguous() for _ in range(E)]
    A = [torch.randn(lora_rank, d_in, dtype=torch.float16, device='cuda').contiguous() for _ in range(E)]
    B = [torch.randn(d_out, lora_rank, dtype=torch.float16, device='cuda').contiguous() for _ in range(E)]
    meta.set_expert_weights(W_base)
    meta.set_lora_weights(A, B, scale=scale)

    # All to expert 0
    padded = ((num_tokens + 15) // 16) * 16
    total_padded = padded + 0 * 3  # experts 1-3 get 0 padded
    meta.x_packed[:padded].zero_()
    x_e0 = torch.randn(num_tokens, d_in, dtype=torch.float16, device='cuda')
    meta.x_packed[:num_tokens] = x_e0

    meta.expert_offsets_padded[0] = 0
    meta.expert_offsets_padded[1] = padded
    for e in range(2, E + 1):
        meta.expert_offsets_padded[e] = padded
    meta.num_tokens_per_expert[0] = num_tokens
    for e in range(1, E):
        meta.num_tokens_per_expert[e] = 0

    print(f"  Counts: {meta.num_tokens_per_expert[:E].cpu().tolist()}")

    # Base + LoRA
    meta.y_packed[:padded].zero_()
    cutlass_moe_shrink_packed(
        meta.y_packed, meta.x_packed,
        meta.expert_offsets_padded, meta.num_tokens_per_expert,
        meta.w_ptr_device, meta.s, meta.tmp,
    )
    cutlass_moe_lora_forward(
        meta.y_packed, meta.x_packed,
        meta.expert_offsets_padded, meta.num_tokens_per_expert,
        meta.lora_a_ptr_device, meta.lora_b_ptr_device,
        meta.y_lora_mid, meta.y_lora_out,
        meta.lora_scale_device,
        meta.s, meta.tmp,
    )
    torch.cuda.synchronize()

    # Reference for expert 0
    y_ref = x_e0 @ W_base[0].t() + scale * (x_e0 @ A[0].t() @ B[0].t())
    rel_err = (meta.y_packed[:num_tokens].float() - y_ref.float()).abs().max().item() / (y_ref.float().abs().max().item() + 1e-8)
    print(f"  Expert 0 rel error: {rel_err:.6f}")
    assert rel_err < 0.01
    return True


def test_cuda_graph_safety():
    """Test 4: Zero memory delta across repeated base+LoRA forward calls."""
    E = 4
    d_in = 256
    d_out = 128
    lora_rank = 32
    tpe = 32

    meta = CutlassMoEMeta(
        max_tokens=E * tpe, top_k=1, num_experts=E,
        d_in=d_in, d_out=d_out, lora_rank=lora_rank,
        dtype=torch.float16, device='cuda',
    )

    W = [torch.randn(d_out, d_in, dtype=torch.float16, device='cuda') for _ in range(E)]
    A = [torch.randn(lora_rank, d_in, dtype=torch.float16, device='cuda') for _ in range(E)]
    B = [torch.randn(d_out, lora_rank, dtype=torch.float16, device='cuda') for _ in range(E)]
    meta.set_expert_weights(W)
    meta.set_lora_weights(A, B, scale=0.5)

    total = E * tpe
    meta.x_packed[:total] = torch.randn(total, d_in, dtype=torch.float16, device='cuda')
    for e in range(E + 1):
        meta.expert_offsets_padded[e] = e * tpe
    for e in range(E):
        meta.num_tokens_per_expert[e] = tpe

    def run_forward():
        meta.y_packed.zero_()
        cutlass_moe_shrink_packed(
            meta.y_packed, meta.x_packed,
            meta.expert_offsets_padded, meta.num_tokens_per_expert,
            meta.w_ptr_device, meta.s, meta.tmp,
        )
        cutlass_moe_lora_forward(
            meta.y_packed, meta.x_packed,
            meta.expert_offsets_padded, meta.num_tokens_per_expert,
            meta.lora_a_ptr_device, meta.lora_b_ptr_device,
            meta.y_lora_mid, meta.y_lora_out,
            meta.lora_scale_device,
            meta.s, meta.tmp,
        )

    # Warmup
    run_forward()
    torch.cuda.synchronize()

    # Measure over multiple iterations
    torch.cuda.reset_peak_memory_stats()
    mem_alloc_before = torch.cuda.memory_allocated()
    peak_before = torch.cuda.max_memory_allocated()
    reserved_before = torch.cuda.memory_reserved()

    for _ in range(5):
        run_forward()
    torch.cuda.synchronize()

    mem_alloc_after = torch.cuda.memory_allocated()
    peak_after = torch.cuda.max_memory_allocated()
    reserved_after = torch.cuda.memory_reserved()

    alloc_delta = mem_alloc_after - mem_alloc_before
    peak_delta = peak_after - peak_before
    reserved_delta = reserved_after - reserved_before

    print(f"  memory_allocated: {mem_alloc_before / 1024:.0f} → {mem_alloc_after / 1024:.0f} KB (delta={alloc_delta})")
    print(f"  max_memory_allocated: {peak_before / 1024:.0f} → {peak_after / 1024:.0f} KB (delta={peak_delta})")
    print(f"  memory_reserved: {reserved_before / 1024:.0f} → {reserved_after / 1024:.0f} KB (delta={reserved_delta})")

    assert alloc_delta == 0, f"memory_allocated grew by {alloc_delta} bytes!"
    assert reserved_delta == 0, f"memory_reserved grew by {reserved_delta} bytes!"
    return True


def test_real_cuda_graph_capture_replay():
    """Test 5: Capture base+LoRA forward into a real CUDA Graph, replay it."""
    E = 4
    d_in = 256
    d_out = 128
    lora_rank = 32
    tpe = 32

    meta = CutlassMoEMeta(
        max_tokens=E * tpe, top_k=1, num_experts=E,
        d_in=d_in, d_out=d_out, lora_rank=lora_rank,
        dtype=torch.float16, device='cuda',
    )

    W = [torch.randn(d_out, d_in, dtype=torch.float16, device='cuda').contiguous() for _ in range(E)]
    A = [torch.randn(lora_rank, d_in, dtype=torch.float16, device='cuda').contiguous() for _ in range(E)]
    B = [torch.randn(d_out, lora_rank, dtype=torch.float16, device='cuda').contiguous() for _ in range(E)]
    meta.set_expert_weights(W)
    meta.set_lora_weights(A, B, scale=0.5)

    total = E * tpe
    meta.x_packed[:total] = torch.randn(total, d_in, dtype=torch.float16, device='cuda')
    for e in range(E + 1):
        meta.expert_offsets_padded[e] = e * tpe
    for e in range(E):
        meta.num_tokens_per_expert[e] = tpe

    def run_forward():
        meta.y_packed.zero_()
        cutlass_moe_shrink_packed(
            meta.y_packed, meta.x_packed,
            meta.expert_offsets_padded, meta.num_tokens_per_expert,
            meta.w_ptr_device, meta.s, meta.tmp,
        )
        cutlass_moe_lora_forward(
            meta.y_packed, meta.x_packed,
            meta.expert_offsets_padded, meta.num_tokens_per_expert,
            meta.lora_a_ptr_device, meta.lora_b_ptr_device,
            meta.y_lora_mid, meta.y_lora_out,
            meta.lora_scale_device,
            meta.s, meta.tmp,
        )

    # ---- Warmup (outside capture) ----
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        run_forward()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    # Save warmup result for comparison
    y_warmup = meta.y_packed[:total].clone()

    # ---- Capture ----
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=s):
        run_forward()
    torch.cuda.synchronize()
    print("  Graph captured successfully")

    # ---- Replay multiple times ----
    mem_before = torch.cuda.memory_allocated()
    for i in range(10):
        graph.replay()
    torch.cuda.synchronize()
    mem_after = torch.cuda.memory_allocated()

    print(f"  Replayed 10 times")
    print(f"  Memory delta: {mem_after - mem_before} bytes")

    # ---- Check correctness: replay should produce same result as warmup ----
    # (same input data, same weights → same output)
    y_replay = meta.y_packed[:total].clone()
    diff = (y_warmup.float() - y_replay.float()).abs().max().item()
    print(f"  Warmup vs replay max diff: {diff:.6f}")
    assert diff == 0.0 or diff < 1e-6, f"Replay produced different result: diff={diff}"

    # ---- Memory should be stable ----
    assert mem_after - mem_before == 0, \
        f"Memory grew during replay by {mem_after - mem_before} bytes"
    return True


if __name__ == "__main__":
    assert HAS_CUTLASS_MOE, "CUTLASS MoE ops not available"

    tests = [
        ("Base + LoRA correctness (uniform)", test_base_plus_lora_correctness),
        ("Uneven distribution + LoRA", test_uneven_distribution_with_lora),
        ("Zero-token expert + LoRA", test_zero_token_expert_with_lora),
        ("CUDA Graph safety (base + LoRA)", test_cuda_graph_safety),
        ("Real CUDA Graph capture + replay", test_real_cuda_graph_capture_replay),
    ]

    print("=" * 60)
    print("CUTLASS MoE + LoRA Test")
    print("=" * 60)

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

    print(f"\n{'=' * 60}")
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)}")
    print(f"{'=' * 60}")
    sys.exit(1 if failed > 0 else 0)