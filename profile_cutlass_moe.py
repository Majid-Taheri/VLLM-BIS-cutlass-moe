"""
CUTLASS MoE profiling script for Nsight Systems.

Run with:
    pip install nvtx  # if not already installed
    VLLM_USE_CUTLASS_MOE=1 nsys profile -t cuda,nvtx -o cutlass_moe_trace python profile_cutlass_moe.py

Then open in Nsight Systems GUI:
    nsys-ui cutlass_moe_trace.nsys-rep

Look for NVTX rows:
    - cutlass_moe_expand (BLUE) = W13 gate_up_proj GEMM
    - cutlass_moe_shrink (RED)  = W2 down_proj GEMM
"""
import os
os.environ["VLLM_USE_CUTLASS_MOE"] = "1"

import torch
import torch.nn.functional as F

from vllm.lora.ops.cuda_ops.moe_cutlass_metadata import CutlassMoEMeta
from vllm.lora.ops.cuda_ops.moe_cutlass_ops import (
    cutlass_moe_shrink_packed,
    cutlass_moe_expand_packed,
    HAS_CUTLASS_MOE,
    _nvtx_available,
)

# Try to import nvtx for outer ranges
try:
    import nvtx
except ImportError:
    nvtx = None

assert HAS_CUTLASS_MOE, "CUTLASS MoE ops not available. Need SM90 build."
print(f"NVTX available: {_nvtx_available}")
print(f"nvtx module: {nvtx}")

# ============================================================================
# Configuration — adjust to match your model
# ============================================================================
E = 8                  # num experts
HIDDEN_SIZE = 4096     # model hidden size
INTER_SIZE = 1024      # intermediate size per partition
NUM_TOKENS = 512       # batch of tokens
TOP_K = 2              # top-k experts per token
BLOCK_SIZE = 16        # CUTLASS block size
DTYPE = torch.float16
DEVICE = "cuda"
WARMUP_ITERS = 5
PROFILE_ITERS = 20

print(f"\nConfig: E={E}, hidden={HIDDEN_SIZE}, inter={INTER_SIZE}, "
      f"tokens={NUM_TOKENS}, top_k={TOP_K}, dtype={DTYPE}")

# ============================================================================
# Create expert weights
# ============================================================================
# W13 (gate_up_proj): [2*INTER_SIZE, HIDDEN_SIZE] per expert
w13_weights = [
    torch.randn(2 * INTER_SIZE, HIDDEN_SIZE, dtype=DTYPE, device=DEVICE).contiguous()
    for _ in range(E)
]
# W2 (down_proj): [HIDDEN_SIZE, INTER_SIZE] per expert
w2_weights = [
    torch.randn(HIDDEN_SIZE, INTER_SIZE, dtype=DTYPE, device=DEVICE).contiguous()
    for _ in range(E)
]

# ============================================================================
# Create CutlassMoEMeta for both GEMMs
# ============================================================================
w13_meta = CutlassMoEMeta(
    max_tokens=NUM_TOKENS, top_k=TOP_K, num_experts=E,
    d_in=HIDDEN_SIZE, d_out=2 * INTER_SIZE,
    block_size=BLOCK_SIZE, dtype=DTYPE, device=DEVICE,
)
w13_meta.set_expert_weights(w13_weights)

w2_meta = CutlassMoEMeta(
    max_tokens=NUM_TOKENS, top_k=TOP_K, num_experts=E,
    d_in=INTER_SIZE, d_out=HIDDEN_SIZE,
    block_size=BLOCK_SIZE, dtype=DTYPE, device=DEVICE,
)
w2_meta.set_expert_weights(w2_weights)

print(f"W13 meta: {w13_meta}")
print(f"W2 meta:  {w2_meta}")

# ============================================================================
# Build a fixed routing (uniform distribution, deterministic for profiling)
# ============================================================================
tokens_per_expert = NUM_TOKENS * TOP_K // E
padded_tpe = ((tokens_per_expert + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE
total_padded = E * padded_tpe

for e in range(E):
    w13_meta.num_tokens_per_expert[e] = tokens_per_expert
    w13_meta.expert_offsets_padded[e] = e * padded_tpe
    w2_meta.num_tokens_per_expert[e] = tokens_per_expert
    w2_meta.expert_offsets_padded[e] = e * padded_tpe
w13_meta.expert_offsets_padded[E] = total_padded
w2_meta.expert_offsets_padded[E] = total_padded

# Fill packed input with random data
w13_meta.x_packed[:total_padded] = torch.randn(
    total_padded, HIDDEN_SIZE, dtype=DTYPE, device=DEVICE
)

print(f"Total padded tokens: {total_padded}")
print(f"Tokens per expert: {tokens_per_expert}")
print(f"Padded tokens per expert: {padded_tpe}")


def run_full_moe_forward():
    """Run one full MoE forward: W13 expand → activation → W2 shrink."""

    # ---- W13 GEMM (gate_up_proj) — BLUE in nsys ----
    w13_meta.y_packed[:total_padded].zero_()
    cutlass_moe_expand_packed(
        w13_meta.y_packed, w13_meta.x_packed,
        w13_meta.expert_offsets_padded, w13_meta.num_tokens_per_expert,
        w13_meta.w_ptr_device, w13_meta.s, w13_meta.tmp,
    )

    # ---- Activation: SiLU(gate) * up ----
    if nvtx:
        with nvtx.annotate("cutlass_moe_activation", color="green"):
            inter = INTER_SIZE
            gate = w13_meta.y_packed[:total_padded, :inter]
            up = w13_meta.y_packed[:total_padded, inter:]
            w2_meta.x_packed[:total_padded, :inter].copy_(F.silu(gate) * up)
    else:
        inter = INTER_SIZE
        gate = w13_meta.y_packed[:total_padded, :inter]
        up = w13_meta.y_packed[:total_padded, inter:]
        w2_meta.x_packed[:total_padded, :inter].copy_(F.silu(gate) * up)

    # ---- W2 GEMM (down_proj) — RED in nsys ----
    w2_meta.y_packed[:total_padded].zero_()
    cutlass_moe_shrink_packed(
        w2_meta.y_packed, w2_meta.x_packed,
        w2_meta.expert_offsets_padded, w2_meta.num_tokens_per_expert,
        w2_meta.w_ptr_device, w2_meta.s, w2_meta.tmp,
    )


# ============================================================================
# Warmup
# ============================================================================
print(f"\nWarming up ({WARMUP_ITERS} iterations)...")
for _ in range(WARMUP_ITERS):
    run_full_moe_forward()
torch.cuda.synchronize()
print("Warmup done.")

# ============================================================================
# Profile
# ============================================================================
print(f"Profiling ({PROFILE_ITERS} iterations)...")

# Optional: use torch profiler for additional detail
torch.cuda.synchronize()

for i in range(PROFILE_ITERS):
    if nvtx:
        with nvtx.annotate(f"cutlass_moe_iter_{i}", color="yellow"):
            run_full_moe_forward()
    else:
        run_full_moe_forward()

torch.cuda.synchronize()

# ============================================================================
# Quick correctness check
# ============================================================================
norm = w2_meta.y_packed[:total_padded].float().norm().item()
print(f"\nOutput norm: {norm:.4f}")
assert norm > 0, "Output is all zeros — GEMM didn't compute"
print("Profiling complete. Open the .nsys-rep file in Nsight Systems GUI.")
print("\nTo profile:")
print("  VLLM_USE_CUTLASS_MOE=1 nsys profile -t cuda,nvtx "
      "-o cutlass_moe_trace python profile_cutlass_moe.py")