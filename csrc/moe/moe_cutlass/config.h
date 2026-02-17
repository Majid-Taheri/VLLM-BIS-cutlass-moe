// SPDX-License-Identifier: Apache-2.0
// CUTLASS SM90 Grouped GEMM tile configurations for MoE
#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"

using namespace cute;

// MoE Shrink (down-projection): x @ W_down
// x is [M_per_expert, intermediate_size], W is [intermediate_size, hidden_size]
// Typically large K (intermediate_size), small N (hidden_size or rank)
struct MoeShrinkKernelConfig {
    using KernelSchedule = cutlass::gemm::KernelPtrArrayTmaWarpSpecializedPingpong;
    using EpilogueSchedule = cutlass::epilogue::PtrArrayTmaWarpSpecializedPingpong;
    using TileShape = Shape<_128, _64, _64>;
    using ClusterShape = Shape<_2, _1, _1>;
};

// MoE Expand (up-projection): x @ W_up
// x is [M_per_expert, hidden_size], W is [hidden_size, intermediate_size]
// Typically large N (intermediate_size)
// NOTE: Uses Cooperative schedule (not Pingpong) for better expand performance.
struct MoeExpandKernelConfig {
    using KernelSchedule = cutlass::gemm::KernelPtrArrayTmaWarpSpecializedCooperative;
    using EpilogueSchedule = cutlass::epilogue::PtrArrayTmaWarpSpecializedCooperative;
    using TileShape = Shape<_128, _64, _64>;
    using ClusterShape = Shape<_2, _1, _1>;
};