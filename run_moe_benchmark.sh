#!/bin/bash
# =============================================================================
# CUTLASS MoE A/B Benchmark Script
#
# Runs vllm bench serve with different concurrency levels and test configs.
# Run twice: once with CUTLASS off, once with CUTLASS on.
#
# Usage:
#   # Baseline (CUTLASS off):
#   bash run_moe_benchmark.sh baseline
#
#   # CUTLASS on:
#   bash run_moe_benchmark.sh cutlass
#
# Results saved to: benchmark_results/<tag>_<test>_conc<N>.txt
# Summary:          benchmark_results/<tag>_summary.txt
# =============================================================================

set -euo pipefail

TAG="${1:-baseline}"  # "baseline" or "cutlass"
MODEL="${BENCHMARK_MODEL:-Qwen/Qwen1.5-MoE-A2.7B}"
BASE_URL="http://localhost:8001"
ENDPOINT="/v1/chat/completions"
DATASET="ShareGPT_V3_unfiltered_cleaned_split.json"
RESULTS_DIR="benchmark_results"
SUMMARY_FILE="${RESULTS_DIR}/${TAG}_summary.txt"

mkdir -p "$RESULTS_DIR"

# Clear summary
echo "=============================================" > "$SUMMARY_FILE"
echo "CUTLASS MoE Benchmark: ${TAG}" >> "$SUMMARY_FILE"
echo "Date: $(date)" >> "$SUMMARY_FILE"
echo "Model: ${MODEL}" >> "$SUMMARY_FILE"
echo "=============================================" >> "$SUMMARY_FILE"
echo "" >> "$SUMMARY_FILE"

CONCURRENCY_LEVELS=(1 2 4 8)

run_bench() {
    local test_name="$1"
    local num_prompts="$2"
    local input_len="$3"
    local output_len="$4"
    local concurrency="$5"

    local logfile="${RESULTS_DIR}/${TAG}_${test_name}_conc${concurrency}.txt"

    echo "================================================================"
    echo "[${TAG}] ${test_name} | concurrency=${concurrency} | input=${input_len} output=${output_len} prompts=${num_prompts}"
    echo "================================================================"

    vllm bench serve \
        --backend openai-chat \
        --base-url "$BASE_URL" \
        --endpoint /v1/chat/completions \
        --model "$MODEL" \
        --dataset-name random \
        --random-input-len "$input_len" \
        --random-output-len "$output_len" \
        --num-prompts "$num_prompts" \
        --request-rate inf \
        --max-concurrency "$concurrency" \
        --temperature 0 \
        --ignore-eos \
        --trust-remote-code \
        2>&1 | tee "$logfile"

    # Extract key metrics and append to summary
    echo "" >> "$SUMMARY_FILE"
    echo "--- ${test_name} | concurrency=${concurrency} ---" >> "$SUMMARY_FILE"
    grep -E "Output token throughput|Median TTFT|Mean TPOT|Mean ITL|P99 ITL|Request throughput" "$logfile" >> "$SUMMARY_FILE" 2>/dev/null || true
    echo "" >> "$SUMMARY_FILE"

    # Small pause between tests
    sleep 2
}

echo ""
echo "Starting benchmarks with tag: ${TAG}"
echo "Results will be saved to: ${RESULTS_DIR}/"
echo ""

# ============================================================================
# Test 1: Standard batch (8 prompts, seq_len=1024)
# ============================================================================
for conc in "${CONCURRENCY_LEVELS[@]}"; do
    run_bench "test1_batch8_seq1024" 8 1024 256 "$conc"
done

# ============================================================================
# Test 2: Throughput mode (32 prompts, seq_len=512)
# ============================================================================
for conc in "${CONCURRENCY_LEVELS[@]}"; do
    run_bench "test2_batch32_seq512" 32 512 256 "$conc"
done

# ============================================================================
# Test 3: Stress test (8 prompts, seq_len=2048)
# ============================================================================
for conc in "${CONCURRENCY_LEVELS[@]}"; do
    run_bench "test3_batch8_seq2048" 8 2048 256 "$conc"
done

echo ""
echo "============================================="
echo "All benchmarks complete for tag: ${TAG}"
echo "Summary: ${SUMMARY_FILE}"
echo "============================================="
echo ""
cat "$SUMMARY_FILE"