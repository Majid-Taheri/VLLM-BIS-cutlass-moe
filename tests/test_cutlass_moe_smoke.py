"""
Smoke test for CUTLASS MoE Grouped GEMM ops.
Run on EC2 with H100/H200 GPU in vllm_main env:

    conda activate vllm_main
    cd /fsx/tahemaji/codes/VLLM-BIS
    python tests/test_cutlass_moe_smoke.py
"""
import torch
import sys

def test_op_exists():
    """Test 1: Check ops are registered."""
    import vllm._moe_C  # noqa: F401 — triggers op registration

    shrink_ok = hasattr(torch.ops._moe_C, 'dispatch_moe_shrink_packed')
    expand_ok = hasattr(torch.ops._moe_C, 'dispatch_moe_expand_packed')

    print(f"  dispatch_moe_shrink_packed registered: {shrink_ok}")
    print(f"  dispatch_moe_expand_packed registered: {expand_ok}")
    assert shrink_ok, "dispatch_moe_shrink_packed not found in torch.ops._moe_C"
    assert expand_ok, "dispatch_moe_expand_packed not found in torch.ops._moe_C"
    return True


def test_shrink_callable():
    """Test 2: Call shrink with zero weights (should not crash)."""
    E = 8       # num experts
    M = 128     # total padded tokens
    d_in = 4096
    d_out = 1024

    y = torch.zeros(M, d_out, dtype=torch.float16, device='cuda')
    x = torch.randn(M, d_in, dtype=torch.float16, device='cuda')
    offsets = torch.zeros(E + 1, dtype=torch.int32, device='cuda')
    counts = torch.zeros(E, dtype=torch.int32, device='cuda')
    w_ptr = torch.zeros(E, dtype=torch.int64, device='cuda')
    s = torch.empty(0, dtype=torch.int32, device='cuda')
    tmp = torch.empty(1 << 20, dtype=torch.uint8, device='cuda')  # 1MB

    torch.ops._moe_C.dispatch_moe_shrink_packed(y, x, offsets, counts, w_ptr, s, tmp)
    torch.cuda.synchronize()
    return True


def test_expand_callable():
    """Test 3: Call expand with zero weights (should not crash)."""
    E = 8
    M = 128
    d_in = 1024
    d_out = 4096

    y = torch.zeros(M, d_out, dtype=torch.float16, device='cuda')
    x = torch.randn(M, d_in, dtype=torch.float16, device='cuda')
    offsets = torch.zeros(E + 1, dtype=torch.int32, device='cuda')
    counts = torch.zeros(E, dtype=torch.int32, device='cuda')
    w_ptr = torch.zeros(E, dtype=torch.int64, device='cuda')
    s = torch.empty(0, dtype=torch.int32, device='cuda')
    tmp = torch.empty(1 << 20, dtype=torch.uint8, device='cuda')

    torch.ops._moe_C.dispatch_moe_expand_packed(y, x, offsets, counts, w_ptr, s, tmp)
    torch.cuda.synchronize()
    return True


def test_real_gemm():
    """Test 4: Real GEMM with actual expert weights and non-zero data.

    CUTLASS TMA requires 128-byte aligned pointers and dimensions that are
    multiples of the alignment (8 elements for fp16 = 16 bytes, but TMA
    descriptors need 128-byte row alignment → dims must be multiples of 64
    for fp16). We use 256/128 to be safe.
    """
    E = 4       # num experts
    d_in = 256  # must be multiple of 64 for TMA alignment (fp16)
    d_out = 128
    tokens_per_expert = 32  # must be >= TileShape M (128) / cluster, so 32 is safe
    
    # Create expert weights with correct CUTLASS ColumnMajor B convention:
    # CUTLASS ColumnMajor B(N, K): K dimension is contiguous (stride 1), N has stride K.
    # So B(n, k) = memory[k + n * K] = memory[n * d_in + k] = W_pytorch[n][k]
    # → Weight must be [d_out, d_in] contiguous (same as Haipeng's LoRA convention)
    # Reference: Y = X @ W.T where W is [d_out, d_in]
    expert_weights = [
        torch.randn(d_out, d_in, dtype=torch.float16, device='cuda').contiguous()
        for _ in range(E)
    ]

    # Build w_ptr (device-resident pointers)
    w_ptr = torch.tensor(
        [w.data_ptr() for w in expert_weights],
        dtype=torch.int64, device='cuda'
    )

    # Expert-major packed input: each expert gets `tokens_per_expert` tokens
    total_padded = E * tokens_per_expert
    x_packed = torch.randn(total_padded, d_in, dtype=torch.float16, device='cuda').contiguous()
    y_packed = torch.zeros(total_padded, d_out, dtype=torch.float16, device='cuda').contiguous()

    # CSR offsets: expert e owns rows [e*tpe, (e+1)*tpe)
    offsets = torch.tensor(
        [e * tokens_per_expert for e in range(E + 1)],
        dtype=torch.int32, device='cuda'
    )

    # Real counts
    counts = torch.full((E,), tokens_per_expert, dtype=torch.int32, device='cuda')

    s = torch.empty(0, dtype=torch.int32, device='cuda')
    # Larger tmp to accommodate workspace
    tmp = torch.empty(4 << 20, dtype=torch.uint8, device='cuda')  # 4MB

    # Verify alignment
    print(f"  x_packed ptr aligned: {x_packed.data_ptr() % 128 == 0}")
    print(f"  y_packed ptr aligned: {y_packed.data_ptr() % 128 == 0}")
    for i, w in enumerate(expert_weights):
        print(f"  w[{i}] ptr aligned: {w.data_ptr() % 128 == 0}")

    # Call CUTLASS MoE shrink
    torch.ops._moe_C.dispatch_moe_shrink_packed(
        y_packed, x_packed, offsets, counts, w_ptr, s, tmp
    )
    torch.cuda.synchronize()

    # Verify output is non-zero (GEMM actually computed something)
    norm = y_packed.float().norm().item()
    print(f"  Output norm: {norm:.4f}")
    assert norm > 0.0, f"Output is all zeros — GEMM didn't compute. norm={norm}"

    # Reference: manual per-expert matmul
    # CUTLASS ColumnMajor B(N,K): B(n,k) = W[n][k], so GEMM computes
    # Y(m,n) = sum_k X(m,k) * B(n,k) = sum_k X[m][k] * W[n][k] = (X @ W^T)[m][n]
    y_ref = torch.zeros_like(y_packed)
    for e in range(E):
        start = e * tokens_per_expert
        end = start + tokens_per_expert
        # Y = X @ W.T where W is [d_out, d_in]
        y_ref[start:end] = x_packed[start:end] @ expert_weights[e].t()

    # Check relative error
    abs_err = (y_packed.float() - y_ref.float()).abs().max().item()
    rel_err = abs_err / (y_ref.float().abs().max().item() + 1e-8)
    print(f"  Max abs error: {abs_err:.6f}")
    print(f"  Max rel error: {rel_err:.6f}")

    # fp16 tolerance
    assert rel_err < 0.05, f"Relative error too high: {rel_err:.6f}"
    return True


if __name__ == "__main__":
    tests = [
        ("Op registration", test_op_exists),
        ("Shrink callable (zero weights)", test_shrink_callable),
        ("Expand callable (zero weights)", test_expand_callable),
        ("Real GEMM correctness", test_real_gemm),
    ]

    print("=" * 60)
    print("CUTLASS MoE Grouped GEMM Smoke Test")
    print("=" * 60)

    passed = 0
    failed = 0
    for name, test_fn in tests:
        print(f"\n[TEST] {name}")
        try:
            test_fn()
            print(f"  ✅ PASSED")
            passed += 1
        except Exception as e:
            print(f"  ❌ FAILED: {e}")
            failed += 1

    print(f"\n{'=' * 60}")
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)}")
    print(f"{'=' * 60}")
    sys.exit(1 if failed > 0 else 0)