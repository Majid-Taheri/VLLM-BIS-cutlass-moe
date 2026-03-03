#!/bin/bash
# =============================================================================
# CUTLASS MoE LoRA A/B Benchmark Script
#
# Compares CUTLASS MoE LoRA vs Triton LoRA (baseline) performance.
# Starts the vLLM server, runs benchmarks, stops the server.
#
# Usage:
#   # Run baseline (Triton LoRA):
#   bash run_moe_benchmark.sh baseline
#
#   # Run CUTLASS MoE LoRA:
#   bash run_moe_benchmark.sh cutlass
#
#   # Run both sequentially:
#   bash run_moe_benchmark.sh both
#
# Results saved to: benchmark_results/<tag>_<test>_conc<N>.txt
# Summary:          benchmark_results/<tag>_summary.txt
# =============================================================================

set -euo pipefail

TAG="${1:-baseline}"  # "baseline", "cutlass", or "both"

# ============================================================================
# Configuration — adjust these to match your setup
# ============================================================================
MODEL="${MODEL:-openai/gpt-oss-20b}"
LORA_PATH="${LORA_PATH:-/fsx/tahemaji/models/gpt-oss-20b/tat-qa/gpt-oss-20b/moe-all-eager-0-rank-16/lora_adapter/}"
LORA_NAME="lora1"
PORT=8001
BASE_URL="http://localhost:${PORT}"
TP="${TP:-1}"

# Server common args
SERVER_COMMON_ARGS=(
    --enable-lora
    --max-loras 8
    --lora-modules "${LORA_NAME}=${LORA_PATH}"
    --max-lora-rank 32
    --max-num-seqs 128
    --gpu-memory-utilization 0.95
    --no-enable-prefix-caching
    -tp "${TP}"
    --port "${PORT}"
)

RESULTS_DIR="benchmark_results"
CONCURRENCY_LEVELS=(1 4 8 16 32 64 128)
NUM_PROMPTS_DECODE=128
NUM_PROMPTS_PREFILL=64

# Wait time for server startup (seconds)
SERVER_STARTUP_WAIT=600
# Wait between tests
INTER_TEST_WAIT=3

# ============================================================================
# Helper functions
# ============================================================================

start_server() {
    local tag="$1"
    echo ""
    echo "============================================="
    echo "Starting vLLM server for: ${tag}"
    echo "============================================="

    # Tuned Triton LoRA configs for fair comparison
    local tuned_config="${VLLM_TUNED_CONFIG_FOLDER:-/fsx/tahemaji/models/configs}"

    local env_prefix="VLLM_TUNED_CONFIG_FOLDER=${tuned_config}"
    if [[ "$tag" == "cutlass" ]]; then
        env_prefix="${env_prefix} VLLM_USE_CUTLASS_MOE_LORA=1"
    else
        env_prefix="${env_prefix} VLLM_USE_CUTLASS_MOE_LORA=0"
    fi

    # Kill any existing server on the port
    kill_server 2>/dev/null || true
    sleep 2

    # Clear torch compile cache to ensure fresh compilation
    rm -rf /home/ubuntu/.cache/vllm/torch_compile_cache/ 2>/dev/null || true

    echo "Command: ${env_prefix} vllm serve ${MODEL} ${SERVER_COMMON_ARGS[*]}"
    eval "${env_prefix} vllm serve ${MODEL} ${SERVER_COMMON_ARGS[*]}" &
    SERVER_PID=$!
    echo "Server PID: ${SERVER_PID}"

    # Wait for server to be ready
    echo "Waiting for server to start (up to ${SERVER_STARTUP_WAIT}s)..."
    local waited=0
    while [ $waited -lt $SERVER_STARTUP_WAIT ]; do
        if curl -s "${BASE_URL}/health" > /dev/null 2>&1; then
            echo "Server is ready! (waited ${waited}s)"
            # Extra wait for full warmup
            sleep 5
            return 0
        fi
        sleep 5
        waited=$((waited + 5))
        echo "  ... waiting (${waited}s)"
    done

    echo "ERROR: Server did not start within ${SERVER_STARTUP_WAIT}s"
    kill_server
    return 1
}

kill_server() {
    if [ -n "${SERVER_PID:-}" ]; then
        echo "Stopping server PID: ${SERVER_PID}"
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
        SERVER_PID=""
    fi
    # Also kill any vllm processes on the port
    pkill -f "vllm serve.*--port ${PORT}" 2>/dev/null || true
    sleep 2
}

run_bench() {
    local tag="$1"
    local test_name="$2"
    local num_prompts="$3"
    local input_len="$4"
    local output_len="$5"
    local concurrency="$6"

    local logfile="${RESULTS_DIR}/${tag}_${test_name}_conc${concurrency}.txt"

    echo ""
    echo "================================================================"
    echo "[${tag}] ${test_name} | conc=${concurrency} | in=${input_len} out=${output_len} n=${num_prompts}"
    echo "================================================================"

    # Use the completions endpoint (not chat) to avoid gpt-oss harmony_parser errors.
    # --ignore-eos ensures we generate exactly output_len tokens for fair comparison.
    vllm bench serve \
        --backend openai \
        --base-url "$BASE_URL" \
        --endpoint /v1/completions \
        --model "${LORA_NAME}" \
        --tokenizer "${MODEL}" \
        --dataset-name random \
        --random-input-len "$input_len" \
        --random-output-len "$output_len" \
        --num-prompts "$num_prompts" \
        --request-rate inf \
        --max-concurrency "$concurrency" \
        --ignore-eos \
        2>&1 | tee "$logfile"

    # Extract key metrics and append to summary
    local summary_file="${RESULTS_DIR}/${tag}_summary.txt"
    echo "" >> "$summary_file"
    echo "--- ${test_name} | conc=${concurrency} ---" >> "$summary_file"
    grep -E "Successful requests|Benchmark duration|Request throughput|Output token throughput|Total Token throughput|Mean TTFT|Median TTFT|P99 TTFT|Mean TPOT|Median TPOT|P99 TPOT|Mean ITL|Median ITL|P99 ITL" "$logfile" >> "$summary_file" 2>/dev/null || true
    echo "" >> "$summary_file"

    sleep "$INTER_TEST_WAIT"
}

run_all_benchmarks() {
    local tag="$1"

    local summary_file="${RESULTS_DIR}/${tag}_summary.txt"
    echo "=============================================" > "$summary_file"
    echo "MoE LoRA Benchmark: ${tag}" >> "$summary_file"
    echo "Date: $(date)" >> "$summary_file"
    echo "Model: ${MODEL}" >> "$summary_file"
    echo "LoRA: ${LORA_NAME} (${LORA_PATH})" >> "$summary_file"
    echo "CUTLASS: $([ "$tag" == "cutlass" ] && echo "ON" || echo "OFF")" >> "$summary_file"
    echo "=============================================" >> "$summary_file"

    # ------------------------------------------------------------------
    # Test 1: Decode-heavy (short input, longer output)
    #   Measures decode throughput — where CUDA graphs matter most
    # ------------------------------------------------------------------
    for conc in "${CONCURRENCY_LEVELS[@]}"; do
        run_bench "$tag" "decode_heavy_in128_out256" "$NUM_PROMPTS_DECODE" 128 256 "$conc"
    done

    # ------------------------------------------------------------------
    # Test 2: Balanced (medium input and output)
    # ------------------------------------------------------------------
    for conc in "${CONCURRENCY_LEVELS[@]}"; do
        run_bench "$tag" "balanced_in512_out256" "$NUM_PROMPTS_PREFILL" 512 256 "$conc"
    done

    # ------------------------------------------------------------------
    # Test 3: Prefill-heavy (long input, short output)
    # ------------------------------------------------------------------
    for conc in "${CONCURRENCY_LEVELS[@]}"; do
        run_bench "$tag" "prefill_heavy_in1024_out64" "$NUM_PROMPTS_PREFILL" 1024 64 "$conc"
    done

    # ------------------------------------------------------------------
    # Test 4: Single-request latency (batch=1)
    #   Pure latency measurement — shows CUDA graph overhead
    # ------------------------------------------------------------------
    run_bench "$tag" "single_req_in128_out128" 1 128 128 1
    run_bench "$tag" "single_req_in512_out128" 1 512 128 1

    echo ""
    echo "============================================="
    echo "All benchmarks complete for: ${tag}"
    echo "Summary: ${summary_file}"
    echo "============================================="
    echo ""
    cat "$summary_file"
}

# ============================================================================
# Main
# ============================================================================

mkdir -p "$RESULTS_DIR"
SERVER_PID=""

# Trap to ensure server is killed on script exit
trap kill_server EXIT

if [[ "$TAG" == "both" ]]; then
    echo "Running BOTH baseline and CUTLASS benchmarks..."
    echo ""

    # --- Baseline (Triton LoRA) ---
    start_server "baseline"
    run_all_benchmarks "baseline"
    kill_server
    sleep 5

    # --- CUTLASS MoE LoRA ---
    start_server "cutlass"
    run_all_benchmarks "cutlass"
    kill_server

    # --- Print comparison ---
    echo ""
    echo "============================================="
    echo "          COMPARISON SUMMARY"
    echo "============================================="
    echo ""
    echo "--- BASELINE (Triton LoRA) ---"
    cat "${RESULTS_DIR}/baseline_summary.txt"
    echo ""
    echo "--- CUTLASS MoE LoRA ---"
    cat "${RESULTS_DIR}/cutlass_summary.txt"

elif [[ "$TAG" == "baseline" ]] || [[ "$TAG" == "cutlass" ]]; then
    start_server "$TAG"
    run_all_benchmarks "$TAG"
    kill_server
else
    echo "Usage: $0 {baseline|cutlass|both}"
    exit 1
fi

echo ""
echo "Done! Results in: ${RESULTS_DIR}/"
echo "To compare: diff ${RESULTS_DIR}/baseline_summary.txt ${RESULTS_DIR}/cutlass_summary.txt"