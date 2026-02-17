"""
Test the Python wrapper layer: CutlassMoEMeta + cutlass_moe_shrink_packed.

Verifies:
1. CutlassMoEMeta pre-allocates all buffers correctly
2. cutlass_moe_shrink_packed works with pre-allocated buffers
3. cutlass_moe_expand_packed works with pre-allocated buffers
4. GEMM correctness through the Python wrapper
5. No tensor allocations during forward (CUDA Graph safety)

Run on EC2:
    conda activate vllm_main
    cd /fsx/tahemaji/codes/VLLM-BIS
    python tests/test_cutlass_moe_python_wrapper.py
"""
import torch
import sys

# Import from the vllm package
from vllm.lora.ops.cuda_ops.moe_cutlass_metadata import CutlassMoEMeta
from vllm.lora.ops.cuda_ops.moe_cutlass_ops import (
    cutlass_moe_shrink_packed,
    cutlass_moe_expand_packed,
    HAS_CUTLASS_MOE,
)


def test_meta_init():
    """Test 1: CutlassMoEMeta initializes without error."""
    meta = CutlassMoEMeta(
        max_tokens=256, top_k=2, num_experts=8,
        d_in=256, d_out=128, block_size=16,
        dtype=torch.float16, device='cuda',
    )
    print(f"  {meta}")
    print(f"  Memory: {meta.buffer_memory_mb:.2f} MB")

    # Check all buffers exist and are on CUDA
    assert meta.x_packed.is_cuda
    assert meta.y_packed.is_cuda
    assert meta.weights_packed_2d.is_cuda
    assert meta.weights_packed_2d.shape == (meta.max_tokens_padded, 1)
    assert meta.sorted_token_ids.is_cuda
    assert meta.expert_ids_scratch.is_cuda
    assert meta.num_tokens_post_pad.is_cuda
    assert meta.expert_offsets_padded.is_cuda
    assert meta.num_tokens_per_expert.is_cuda
    assert meta.w_ptr_device.is_cuda
    assert meta.s.is_cuda
    assert meta.s.numel() == 0  # legacy empty arg
    assert meta.tmp.is_cuda
    return True


def test_set_expert_weights():
    """Test 2: set_expert_weights populates w_ptr_device correctly."""
    E, d_in, d_out = 4, 256, 128
    meta = CutlassMoEMeta(
        max_tokens=128, top_k=1, num_experts=E,
        d_in=d_in, d_out=d_out, dtype=torch.float16, device='cuda',
    )

    weights = [
        torch.randn(d_out, d_in, dtype=torch.float16, device='cuda')
        for _ in range(E)
    ]
    meta.set_expert_weights(weights)

    # Verify pointers match
    for i, w in enumerate(weights):
        stored_ptr = meta.w_ptr_device[i].item()
        expected_ptr = w.data_ptr()
        assert stored_ptr == expected_ptr, f"Expert {i}: {stored_ptr} != {expected_ptr}"
        print(f"  Expert {i} ptr OK: {stored_ptr}")

    return True


def test_shrink_via_wrapper():
    """Test 3: Full shrink GEMM through Python wrapper with pre-allocated buffers."""
    E = 4
    d_in = 256
    d_out = 128
    tokens_per_expert = 32

    meta = CutlassMoEMeta(
        max_tokens=E * tokens_per_expert, top_k=1, num_experts=E,
        d_in=d_in, d_out=d_out, dtype=torch.float16, device='cuda',
    )

    # Create expert weights [d_out, d_in] (ColumnMajor B convention)
    weights = [
        torch.randn(d_out, d_in, dtype=torch.float16, device='cuda').contiguous()
        for _ in range(E)
    ]
    meta.set_expert_weights(weights)

    # Pack input into meta buffers
    total = E * tokens_per_expert
    meta.x_packed[:total] = torch.randn(total, d_in, dtype=torch.float16, device='cuda')
    meta.y_packed.zero_()

    # Set expert offsets
    for e in range(E + 1):
        meta.expert_offsets_padded[e] = e * tokens_per_expert
    for e in range(E):
        meta.num_tokens_per_expert[e] = tokens_per_expert

    # Call through wrapper — ZERO allocations here
    cutlass_moe_shrink_packed(
        meta.y_packed, meta.x_packed,
        meta.expert_offsets_padded, meta.num_tokens_per_expert,
        meta.w_ptr_device, meta.s, meta.tmp,
    )
    torch.cuda.synchronize()

    # Check non-zero output
    norm = meta.y_packed[:total].float().norm().item()
    print(f"  Output norm: {norm:.4f}")
    assert norm > 0, f"Output is zero — GEMM didn't compute"

    # Reference
    y_ref = torch.zeros(total, d_out, dtype=torch.float16, device='cuda')
    for e in range(E):
        s = e * tokens_per_expert
        t = s + tokens_per_expert
        y_ref[s:t] = meta.x_packed[s:t] @ weights[e].t()

    rel_err = (meta.y_packed[:total].float() - y_ref.float()).abs().max().item() / (y_ref.float().abs().max().item() + 1e-8)
    print(f"  Max rel error: {rel_err:.6f}")
    assert rel_err < 0.01, f"Relative error too high: {rel_err}"
    return True


def test_expand_via_wrapper():
    """Test 4: Full expand GEMM through Python wrapper."""
    E = 4
    d_in = 128
    d_out = 256
    tokens_per_expert = 32

    meta = CutlassMoEMeta(
        max_tokens=E * tokens_per_expert, top_k=1, num_experts=E,
        d_in=d_in, d_out=d_out, dtype=torch.float16, device='cuda',
    )

    weights = [
        torch.randn(d_out, d_in, dtype=torch.float16, device='cuda').contiguous()
        for _ in range(E)
    ]
    meta.set_expert_weights(weights)

    total = E * tokens_per_expert
    meta.x_packed[:total] = torch.randn(total, d_in, dtype=torch.float16, device='cuda')
    meta.y_packed.zero_()

    for e in range(E + 1):
        meta.expert_offsets_padded[e] = e * tokens_per_expert
    for e in range(E):
        meta.num_tokens_per_expert[e] = tokens_per_expert

    cutlass_moe_expand_packed(
        meta.y_packed, meta.x_packed,
        meta.expert_offsets_padded, meta.num_tokens_per_expert,
        meta.w_ptr_device, meta.s, meta.tmp,
    )
    torch.cuda.synchronize()

    norm = meta.y_packed[:total].float().norm().item()
    print(f"  Output norm: {norm:.4f}")
    assert norm > 0

    y_ref = torch.zeros(total, d_out, dtype=torch.float16, device='cuda')
    for e in range(E):
        s = e * tokens_per_expert
        t = s + tokens_per_expert
        y_ref[s:t] = meta.x_packed[s:t] @ weights[e].t()

    rel_err = (meta.y_packed[:total].float() - y_ref.float()).abs().max().item() / (y_ref.float().abs().max().item() + 1e-8)
    print(f"  Max rel error: {rel_err:.6f}")
    assert rel_err < 0.01, f"Relative error too high: {rel_err}"
    return True


def test_no_allocation_in_forward():
    """Test 5: Verify zero CUDA allocations during forward call."""
    E = 4
    d_in = 256
    d_out = 128
    tpe = 32

    meta = CutlassMoEMeta(
        max_tokens=E * tpe, top_k=1, num_experts=E,
        d_in=d_in, d_out=d_out, dtype=torch.float16, device='cuda',
    )
    weights = [torch.randn(d_out, d_in, dtype=torch.float16, device='cuda') for _ in range(E)]
    meta.set_expert_weights(weights)

    total = E * tpe
    meta.x_packed[:total] = torch.randn(total, d_in, dtype=torch.float16, device='cuda')
    for e in range(E + 1):
        meta.expert_offsets_padded[e] = e * tpe
    for e in range(E):
        meta.num_tokens_per_expert[e] = tpe

    # Warmup
    meta.y_packed.zero_()
    cutlass_moe_shrink_packed(
        meta.y_packed, meta.x_packed,
        meta.expert_offsets_padded, meta.num_tokens_per_expert,
        meta.w_ptr_device, meta.s, meta.tmp,
    )
    torch.cuda.synchronize()

    # Measure allocations during second call
    torch.cuda.reset_peak_memory_stats()
    mem_before = torch.cuda.memory_allocated()

    meta.y_packed.zero_()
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
    assert delta == 0, f"Memory increased by {delta} bytes — allocation in forward!"
    return True


if __name__ == "__main__":
    assert HAS_CUTLASS_MOE, "CUTLASS MoE ops not available — build with SM90 support"

    tests = [
        ("CutlassMoEMeta init", test_meta_init),
        ("set_expert_weights", test_set_expert_weights),
        ("Shrink via wrapper", test_shrink_via_wrapper),
        ("Expand via wrapper", test_expand_via_wrapper),
        ("Zero allocation in forward", test_no_allocation_in_forward),
    ]

    print("=" * 60)
    print("CUTLASS MoE Python Wrapper Test")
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
            failed += 1

    print(f"\n{'=' * 60}")
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)}")
    print(f"{'=' * 60}")
    sys.exit(1 if failed > 0 else 0)