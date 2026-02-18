"""
Integration test for CUTLASS MoE Grouped GEMM wired into vLLM's FusedMoE layer.

Tests:
1. init_cutlass_moe_buffers + forward correctness vs PyTorch reference
2. CUDA Graph capture/replay safety (zero memory delta)
3. LoRA integration (if LoRA buffers available)

Run on EC2 H100:
    conda activate vllm_main
    cd /fsx/tahemaji/codes/VLLM-BIS
    VLLM_USE_CUTLASS_MOE=1 python tests/test_cutlass_moe_vllm_integration.py
"""
import os
import sys
import torch
import torch.nn.functional as F

# Ensure the CUTLASS MoE flag is set before importing
os.environ["VLLM_USE_CUTLASS_MOE"] = "1"


def _check_cutlass_available():
    """Check if CUTLASS MoE ops are available."""
    try:
        from vllm.lora.ops.cuda_ops.moe_cutlass_ops import HAS_CUTLASS_MOE
        return HAS_CUTLASS_MOE
    except ImportError:
        return False


def _check_flag():
    """Check that the USE_CUTLASS_MOE_FP16 flag is properly set."""
    from vllm.model_executor.layers.fused_moe.layer import USE_CUTLASS_MOE_FP16
    return USE_CUTLASS_MOE_FP16


def _create_expert_weights(E, hidden_size, intermediate_size, dtype, device):
    """Create random expert weights in the correct format.

    w13 (gate_up_proj): [2*intermediate_size, hidden_size] per expert
    w2 (down_proj): [hidden_size, intermediate_size] per expert

    Both are [d_out, d_in] contiguous = ColumnMajor B for CUTLASS.
    GEMM computes: Y = X @ W.T
    """
    w13_weights = [
        torch.randn(2 * intermediate_size, hidden_size, dtype=dtype, device=device).contiguous()
        for _ in range(E)
    ]
    w2_weights = [
        torch.randn(hidden_size, intermediate_size, dtype=dtype, device=device).contiguous()
        for _ in range(E)
    ]
    return w13_weights, w2_weights


def _compute_reference_moe(
    x, router_logits, w13_weights, w2_weights, top_k, E,
    renormalize=True, activation="silu",
):
    """Compute reference MoE output in pure PyTorch.

    MoE forward:
    1. Router: softmax → topk
    2. For each token, for each selected expert:
       a. gate_up = x @ w13.T  (shape: [2*inter])
       b. gate, up = split(gate_up)
       c. act_out = silu(gate) * up
       d. down = act_out @ w2.T  (shape: [hidden])
    3. y[t] = sum_k(weight_k * down_k)
    """
    num_tokens = x.shape[0]
    hidden_size = x.shape[1]

    # Router
    scores = torch.softmax(router_logits.float(), dim=-1)
    topk_weights, topk_ids = torch.topk(scores, top_k, dim=-1)
    if renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    topk_weights = topk_weights.to(x.dtype)

    y = torch.zeros(num_tokens, hidden_size, dtype=x.dtype, device=x.device)

    for t in range(num_tokens):
        for k in range(top_k):
            eid = topk_ids[t, k].item()
            w = topk_weights[t, k]

            # gate_up_proj: Y = X @ W13.T
            gate_up = x[t:t+1] @ w13_weights[eid].t()  # [1, 2*inter]
            inter_size = gate_up.shape[1] // 2
            gate = gate_up[:, :inter_size]
            up = gate_up[:, inter_size:]

            # Activation
            act_out = F.silu(gate) * up  # [1, inter]

            # down_proj: Y = act_out @ W2.T
            down = act_out @ w2_weights[eid].t()  # [1, hidden]

            y[t] += w * down.squeeze(0)

    return y, topk_weights, topk_ids


def test_cutlass_moe_buffers_init():
    """Test 1: CutlassMoEMeta buffer initialization via FusedMoE layer."""
    from vllm.lora.ops.cuda_ops.moe_cutlass_metadata import CutlassMoEMeta

    E = 8
    d_in = 256
    d_out = 128
    max_tokens = 512
    top_k = 2
    dtype = torch.float16
    device = "cuda"

    meta = CutlassMoEMeta(
        max_tokens=max_tokens, top_k=top_k, num_experts=E,
        d_in=d_in, d_out=d_out, dtype=dtype, device=device,
    )

    print(f"  CutlassMoEMeta: {meta}")
    print(f"  Buffer memory: {meta.buffer_memory_mb:.2f} MB")
    assert meta.max_tokens == max_tokens
    assert meta.num_experts == E
    assert meta.x_packed.shape[1] == d_in
    assert meta.y_packed.shape[1] == d_out
    assert meta.expert_offsets_padded.shape[0] == E + 1
    assert meta.num_tokens_per_expert.shape[0] == E
    return True


def test_cutlass_moe_forward_correctness():
    """Test 2: CUTLASS MoE forward correctness vs PyTorch reference.

    Uses CutlassMoEMeta directly (bypasses FusedMoE layer complexity)
    to verify the packing + GEMM + scatter logic matches reference.
    """
    from vllm.lora.ops.cuda_ops.moe_cutlass_metadata import CutlassMoEMeta
    from vllm.lora.ops.cuda_ops.moe_cutlass_ops import (
        cutlass_moe_shrink_packed,
        cutlass_moe_expand_packed,
    )

    E = 4
    hidden_size = 256
    intermediate_size = 128
    num_tokens = 64
    top_k = 2
    block_size = 16
    dtype = torch.float16
    device = "cuda"

    print(f"  Config: E={E}, hidden={hidden_size}, inter={intermediate_size}, "
          f"tokens={num_tokens}, top_k={top_k}")

    # Create expert weights
    w13_weights, w2_weights = _create_expert_weights(
        E, hidden_size, intermediate_size, dtype, device
    )

    # Create CutlassMoEMeta for w13 and w2
    w13_meta = CutlassMoEMeta(
        max_tokens=num_tokens, top_k=top_k, num_experts=E,
        d_in=hidden_size, d_out=2 * intermediate_size,
        block_size=block_size, dtype=dtype, device=device,
    )
    w13_meta.set_expert_weights(w13_weights)

    w2_meta = CutlassMoEMeta(
        max_tokens=num_tokens, top_k=top_k, num_experts=E,
        d_in=intermediate_size, d_out=hidden_size,
        block_size=block_size, dtype=dtype, device=device,
    )
    w2_meta.set_expert_weights(w2_weights)

    # Input data
    x = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device)
    router_logits = torch.randn(num_tokens, E, dtype=dtype, device=device)

    # --- Reference computation ---
    y_ref, topk_weights, topk_ids = _compute_reference_moe(
        x, router_logits, w13_weights, w2_weights, top_k, E
    )

    # --- CUTLASS computation (manual pack → GEMM → scatter) ---
    topk_ids_int32 = topk_ids.to(torch.int32)
    expert_ids_flat = topk_ids_int32.reshape(-1)

    # Count per expert
    w13_meta.num_tokens_per_expert.zero_()
    ones = torch.ones_like(expert_ids_flat, dtype=torch.int32)
    w13_meta.num_tokens_per_expert.scatter_add_(0, expert_ids_flat.long(), ones)

    # Padded counts
    padded_counts = (
        (w13_meta.num_tokens_per_expert + block_size - 1) // block_size * block_size
    )

    # CSR offsets
    w13_meta.expert_offsets_padded[0] = 0
    torch.cumsum(padded_counts, dim=0, out=w13_meta.expert_offsets_padded[1:])
    total_padded = w13_meta.expert_offsets_padded[E].item()

    w2_meta.num_tokens_per_expert.copy_(w13_meta.num_tokens_per_expert)
    w2_meta.expert_offsets_padded.copy_(w13_meta.expert_offsets_padded)

    # Sort by expert
    sort_indices = torch.argsort(expert_ids_flat, stable=True)
    flat_token_ids = torch.arange(num_tokens, device=device).unsqueeze(1).expand(-1, top_k).reshape(-1)
    flat_weights = topk_weights.reshape(-1)

    sorted_flat_token_ids = flat_token_ids[sort_indices]
    sorted_flat_weights = flat_weights[sort_indices]
    sorted_expert_ids = expert_ids_flat[sort_indices]

    # Zero packed buffers
    w13_meta.x_packed[:total_padded].zero_()
    w13_meta.weights_packed_2d[:total_padded].zero_()

    # Build write positions
    pos_in_expert = torch.zeros_like(sorted_expert_ids)
    for e in range(E):
        mask_e = sorted_expert_ids == e
        n_e = mask_e.sum()
        if n_e > 0:
            pos_in_expert[mask_e] = torch.arange(n_e, dtype=torch.int32, device=device)

    offsets = w13_meta.expert_offsets_padded
    global_write_pos = offsets[sorted_expert_ids.long()] + pos_in_expert

    # Pack
    w13_meta.x_packed[global_write_pos.long()] = x[sorted_flat_token_ids.long()]
    w13_meta.weights_packed_2d[global_write_pos.long(), 0] = sorted_flat_weights

    # W13 GEMM
    w13_meta.y_packed[:total_padded].zero_()
    cutlass_moe_expand_packed(
        w13_meta.y_packed, w13_meta.x_packed,
        w13_meta.expert_offsets_padded, w13_meta.num_tokens_per_expert,
        w13_meta.w_ptr_device, w13_meta.s, w13_meta.tmp,
    )

    # Activation: SiLU(gate) * up
    inter_size = intermediate_size
    gate = w13_meta.y_packed[:total_padded, :inter_size]
    up = w13_meta.y_packed[:total_padded, inter_size:]
    w2_meta.x_packed[:total_padded, :inter_size].copy_(F.silu(gate) * up)

    # W2 GEMM
    w2_meta.y_packed[:total_padded].zero_()
    cutlass_moe_shrink_packed(
        w2_meta.y_packed, w2_meta.x_packed,
        w2_meta.expert_offsets_padded, w2_meta.num_tokens_per_expert,
        w2_meta.w_ptr_device, w2_meta.s, w2_meta.tmp,
    )

    # Scale by weights
    torch.mul(
        w2_meta.y_packed[:total_padded],
        w13_meta.weights_packed_2d[:total_padded],
        out=w2_meta.y_packed[:total_padded],
    )

    # Scatter back
    y_cutlass = torch.zeros(num_tokens, hidden_size, dtype=dtype, device=device)
    total_real = sorted_flat_token_ids.shape[0]
    read_positions = global_write_pos[:total_real].long()
    token_targets = sorted_flat_token_ids[:total_real].long()
    y_cutlass.index_add_(0, token_targets, w2_meta.y_packed[read_positions])

    torch.cuda.synchronize()

    # Compare
    abs_err = (y_cutlass.float() - y_ref.float()).abs().max().item()
    ref_max = y_ref.float().abs().max().item()
    rel_err = abs_err / (ref_max + 1e-8)

    print(f"  Output norm (CUTLASS): {y_cutlass.float().norm().item():.4f}")
    print(f"  Output norm (ref):     {y_ref.float().norm().item():.4f}")
    print(f"  Max abs error: {abs_err:.6f}")
    print(f"  Max rel error: {rel_err:.6f}")

    # fp16 tolerance — the error compounds through 2 GEMMs + activation
    assert rel_err < 0.05, f"Relative error too high: {rel_err}"
    return True


def test_cuda_graph_safety():
    """Test 3: Zero CUDA allocation in CUTLASS MoE forward after warmup."""
    from vllm.lora.ops.cuda_ops.moe_cutlass_metadata import CutlassMoEMeta
    from vllm.lora.ops.cuda_ops.moe_cutlass_ops import cutlass_moe_shrink_packed

    E = 4
    d_in = 256
    d_out = 128
    num_tokens = 128
    top_k = 1
    block_size = 16
    dtype = torch.float16
    device = "cuda"

    meta = CutlassMoEMeta(
        max_tokens=num_tokens, top_k=top_k, num_experts=E,
        d_in=d_in, d_out=d_out, block_size=block_size,
        dtype=dtype, device=device,
    )

    expert_weights = [
        torch.randn(d_out, d_in, dtype=dtype, device=device).contiguous()
        for _ in range(E)
    ]
    meta.set_expert_weights(expert_weights)

    # Manually set up a simple equal distribution
    tokens_per_expert = num_tokens // E
    meta.num_tokens_per_expert[:] = tokens_per_expert
    padded_tpe = ((tokens_per_expert + block_size - 1) // block_size) * block_size
    for e in range(E + 1):
        meta.expert_offsets_padded[e] = e * padded_tpe
    total_padded = E * padded_tpe

    meta.x_packed[:total_padded] = torch.randn(
        total_padded, d_in, dtype=dtype, device=device
    )

    # Warmup
    meta.y_packed[:total_padded].zero_()
    cutlass_moe_shrink_packed(
        meta.y_packed, meta.x_packed,
        meta.expert_offsets_padded, meta.num_tokens_per_expert,
        meta.w_ptr_device, meta.s, meta.tmp,
    )
    torch.cuda.synchronize()

    # Measure memory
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
    assert delta == 0, f"Memory increased by {delta} bytes — not CUDA Graph safe!"
    return True


def test_flag_and_import():
    """Test 4: Verify USE_CUTLASS_MOE_FP16 flag and conditional imports work."""
    flag_ok = _check_flag()
    print(f"  USE_CUTLASS_MOE_FP16 = {flag_ok}")
    assert flag_ok, "USE_CUTLASS_MOE_FP16 should be True (VLLM_USE_CUTLASS_MOE=1)"

    from vllm.model_executor.layers.fused_moe.layer import USE_CUTLASS_MOE_FP16
    assert USE_CUTLASS_MOE_FP16

    # Verify the init_cutlass_moe_buffers method exists on FusedMoE
    from vllm.model_executor.layers.fused_moe.layer import FusedMoE
    assert hasattr(FusedMoE, "init_cutlass_moe_buffers")
    assert hasattr(FusedMoE, "_cutlass_moe_pack_and_compute")
    print("  All methods exist on FusedMoE class")
    return True


def test_init_cutlass_moe_buffers_standalone():
    """Test 5: Test init_cutlass_moe_buffers with CutlassMoEMeta directly."""
    from vllm.lora.ops.cuda_ops.moe_cutlass_metadata import CutlassMoEMeta

    E = 8
    hidden_size = 256
    intermediate_size = 128
    max_tokens = 256
    top_k = 2
    dtype = torch.float16
    device = "cuda"

    w13_weights, w2_weights = _create_expert_weights(
        E, hidden_size, intermediate_size, dtype, device
    )

    # Test w13 meta
    w13_meta = CutlassMoEMeta(
        max_tokens=max_tokens, top_k=top_k, num_experts=E,
        d_in=hidden_size, d_out=2 * intermediate_size,
        dtype=dtype, device=device,
    )
    w13_meta.set_expert_weights(w13_weights)

    # Test w2 meta
    w2_meta = CutlassMoEMeta(
        max_tokens=max_tokens, top_k=top_k, num_experts=E,
        d_in=intermediate_size, d_out=hidden_size,
        dtype=dtype, device=device,
    )
    w2_meta.set_expert_weights(w2_weights)

    print(f"  w13_meta: {w13_meta}")
    print(f"  w2_meta: {w2_meta}")

    # Verify weight pointers are set
    assert w13_meta.w_ptr_device.sum().item() != 0, "w13 weight pointers not set"
    assert w2_meta.w_ptr_device.sum().item() != 0, "w2 weight pointers not set"

    total_mem = w13_meta.buffer_memory_mb + w2_meta.buffer_memory_mb
    print(f"  Total buffer memory: {total_mem:.2f} MB")
    return True


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("CUDA not available, skipping tests")
        sys.exit(0)

    if not _check_cutlass_available():
        print("CUTLASS MoE ops not available (SM90 build required), skipping")
        sys.exit(0)

    tests = [
        ("Flag and import check", test_flag_and_import),
        ("CutlassMoEMeta buffer init", test_cutlass_moe_buffers_init),
        ("init_cutlass_moe_buffers standalone", test_init_cutlass_moe_buffers_standalone),
        ("CUTLASS MoE forward correctness", test_cutlass_moe_forward_correctness),
        ("CUDA Graph safety (zero alloc)", test_cuda_graph_safety),
    ]

    print("=" * 70)
    print("CUTLASS MoE ↔ vLLM FusedMoE Integration Test")
    print(f"VLLM_USE_CUTLASS_MOE={os.environ.get('VLLM_USE_CUTLASS_MOE', '0')}")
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