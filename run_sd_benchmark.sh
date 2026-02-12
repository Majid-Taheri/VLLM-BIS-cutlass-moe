#!/bin/bash
# -----------------------------
# Configuration Section
# -----------------------------

PORT=8000

LORA=(true)

### Qwen3-32B Model
# MODEL_NAME=Qwen/Qwen3-32B
MODEL_NAME=/home/ubuntu/models/Qwen3-32B
SPECULATIVE_MODEL_PATH=/home/ubuntu/models/eagles/qwen3-32b-fp8-eagle2
TOKENIZER_NAME=$MODEL_NAME
LORAPATH=/home/ubuntu/models/loras/Qwen3-32B-Lora/lora_adapter
export VLLM_TUNED_CONFIG_FOLDER=/home/ubuntu/vllm/vllm/lora/ops/triton_ops/qwen3-32B-lora-8
LLMPERF_API="openai"

NUM_SPECULATIVE_TOKENS=(5) #(5 3 1) #(3 2 1) # (6 5 4 3 2 1 0)
TENSOR_PARALLEL_SIZES=(4)
CONCURRENCY_VALUES=(16 8 4 1)

# Conda Path
CONDA_INIT_SCRIPT="/home/ubuntu/anaconda3/etc/profile.d/conda.sh"


RESULTS_BASE_DIR="/home/ubuntu/workplace/LlmPerf/src/LlmPerf/results/${MODEL_NAME}"

# LlmPerf Configs
LLMPERF_ENV="llmperf"
LLMPERF_BENCHMARKING_CODE_PATH="/home/ubuntu/workplace/LlmPerf/src/LlmPerf/token_benchmark_ray.py"
DATASET_BASE_PATH="/home/ubuntu/dataset/"
DATASETS=('gsm8k_sample_1000')
#   'HumanEval_python_sample_1000' 'gsm8k_sample_1000' 'mtbench_80_json' 
MEAN_OUTPUT_TOKENS=(600)
STDDEV_OUTPUT_TOKENS=150
TIMEOUT=3600 #21600
MAX_NUM_COMPLETED_REQUESTS=100  #1000
# SAMPLING_PARAMS='{"temperature": 0, "seed": 11111, "lora": "lora"}'
SONNET_INPUT_TOKENS_VALUES=(1600)
SONNET_INPUT_TOKENS_STD=150
LM_HEAD_QUANTIZATION=("fp16")
# -----------------------------
# Function Definitions
# -----------------------------


start_vllm_server() {
    num_speculative_tokens=$1
    tensor_parallel_size=$2
    test_lora=$3
    WORK_DIR="$RESULTS_BASE_DIR/tp_${tensor_parallel_size}/speculative_tokens_$num_speculative_tokens"
    LOG_FILE="$WORK_DIR/vllm_server.log"
    mkdir -p $WORK_DIR
    
    # -------- LOGGING --------
    echo "[INFO] ====================================================="
    echo "Starting vLLM OpenAI API server with the following configuration:"
    echo "Num Speculative Tokens: $num_speculative_tokens"
    echo "Tensor Parallel Size  : $tensor_parallel_size"
    echo "Test LoRA             : $test_lora"
    echo "Model Name            : $MODEL_NAME"
    echo "vLLM Log File Path    : $LOG_FILE"

    ## vllm server command
    # export VLLM_FUSED_MOE_CHUNK_SIZE=131072
    vllm_args=(
        --max-num-seqs 16 \
        --no-enable-prefix-caching \
        --port $PORT \
        --tensor-parallel-size $tensor_parallel_size \
        --enable-chunked-prefill \
        # --compilation-config '{"compile_sizes": [1,2,4,8,16,32,64], "cudagraph_specialize_lora": false}' \
        # --fully-sharded-lora \
        # --enforce-eager \
        # --specialize_active_lora \
        # --cudagraph_specialize_lora False \
        )

    if [ "$MODEL_NAME" = "openai/gpt-oss-120b" ] || [ "$MODEL_NAME" = "openai/gpt-oss-20b" ]; then
        vllm_args+=( 
            --tool-call-parser openai \
            --reasoning-parser openai_gptoss \
            --enable-auto-tool-choice \
        )
    fi

    if [ "$MODEL_NAME" = "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8" ] || [ "$MODEL_NAME" = "Qwen/Qwen3-32B" ] \
     || [ "$MODEL_NAME" = "Qwen/Qwen3-Coder-30B-A3B-Instruct" ] || [ "$MODEL_NAME" = "/home/ubuntu/model/fp8_qwen/Qwen3-Coder-30B-A3B-Instruct-FP8-Dynamic-Skip-Attn-Gate" ] \
     || [ "$MODEL_NAME" = "/home/ubuntu/model/fp8_qwen/Qwen3-32B-FP8-Dynamic-Skip-Attn" ]; then
        vllm_args+=( 
            --enable-auto-tool-choice \
            --tool-call-parser hermes \
            --reasoning-parser qwen3 \
        )
    fi

    if [ "$num_speculative_tokens" -gt 0 ]; then
        vllm_args+=(
            --speculative-config "{\"method\": \"eagle\", \"model\": \"$SPECULATIVE_MODEL_PATH\", \"num_speculative_tokens\": $num_speculative_tokens}" \
        )
    fi

    if [ "$test_lora" = true ] ; then

        vllm_args+=(
            --max-lora-rank 32 \
            --enable-lora --max-loras 8 \
            --lora-modules \
            lora1=$LORAPATH \
            lora2=$LORAPATH \
            lora3=$LORAPATH \
            lora4=$LORAPATH \
            lora5=$LORAPATH \
            lora6=$LORAPATH \
            lora7=$LORAPATH \
            lora8=$LORAPATH \
        )


        # if [ "$tensor_parallel_size" -gt 1 ] ; then
        #     vllm_args+=(
        #         --enable-lora --max-loras 16 \
        #         --max-lora-rank 32 \
        #         --lora-modules \
        #         lora1=$LORAPATH \
        #         lora2=$LORAPATH \
        #         lora3=$LORAPATH \
        #         lora4=$LORAPATH \
        #         lora5=$LORAPATH \
        #         lora6=$LORAPATH \
        #         lora7=$LORAPATH \
        #         lora8=$LORAPATH \
        #         lora9=$LORAPATH \
        #         lora10=$LORAPATH \
        #         lora11=$LORAPATH \
        #         lora12=$LORAPATH \
        #         lora13=$LORAPATH \
        #         lora14=$LORAPATH \
        #         lora15=$LORAPATH \
        #         lora16=$LORAPATH \
        #     )
        # fi
    fi

    vllm serve $MODEL_NAME "${vllm_args[@]}" &> "$LOG_FILE" &
    VLLM_PID=$!
    echo "[INFO] vLLM server PID: $VLLM_PID"
    
    # Wait until the server is ready
    wait_for_server "http://localhost:${PORT}"

}

kill_vllm() {
    echo "[INFO] Killing all vLLM servers..."
    kill $VLLM_PID
    wait 15
    echo "====================================================="
}

wait_for_server() {
  url=$1
  echo "[INFO] Waiting for server at $url..."
  # Wait for the server to respond with a 200 status code
  while true; do
    response=$(curl --write-out "%{http_code}" --silent --output /dev/null $url/v1/models)
    if [[ "$response" -eq 200 ]]; then
        echo "[INFO] vLLM server is ready."
        break
    else
        echo "[INFO] Not ready yet (status code: $response). Retrying in 10s..."
        sleep 10
    fi
  done
}

run_benchmarking_sonnet(){
    export MODEL_ENDPOINT="http://localhost:${PORT}/v1"
    export OPENAI_API_KEY='1234'

    num_speculative_tokens=$1
    sonnet_input_tokens=$2
    tensor_parallel_size=$3
    test_lora=$4
    echo "---------------------------------------------"
    echo "Starting benchmark script..."

    echo "Activating conda environment: $LLMPERF_ENV"
    source $CONDA_INIT_SCRIPT
    conda activate $LLMPERF_ENV
    
    echo "Running benchmark with Sonnet input values: $sonnet_input_tokens"
    SAMPLING_PARAMS='{"temperature": 0, "seed": 11111}'
    if [ "$test_lora" = true ] ; then
        LORANAME="lora"
        # if [ "$tensor_parallel_size" -eq 1 ] ; then
        #     MAXLORA=8
        # fi
        # if [ "$tensor_parallel_size" -eq 2 ] ; then
        #     MAXLORA=16
        # fi
        # if [ "$tensor_parallel_size" -eq 4 ] ; then
        #     MAXLORA=16
        # fi
        MAXLORA=8
        RESULTS_DATASET_DIR="$RESULTS_BASE_DIR/speculative_tokens_$num_speculative_tokens/sonnet_$sonnet_input_tokens/lora_test"
    else
        RESULTS_DATASET_DIR="$RESULTS_BASE_DIR/speculative_tokens_$num_speculative_tokens/sonnet_$sonnet_input_tokens/base"
    fi

    for concurrency in "${CONCURRENCY_VALUES[@]}"; do
        echo "Running benchmark with $concurrency concurrent requests..."
        start_time=$(date +%s)
        RESULT_SUBDIR="$RESULTS_DATASET_DIR/tp_${tensor_parallel_size}/concurrency_$concurrency"
        LOG_FILE="$RESULT_SUBDIR/run_log.log"
        mkdir -p "$RESULT_SUBDIR"
        if [ "$test_lora" = true ] ; then
            python "$LLMPERF_BENCHMARKING_CODE_PATH" \
                --model "$MODEL_NAME" \
                --mean-input-tokens "$sonnet_input_tokens" \
                --stddev-input-tokens "$SONNET_INPUT_TOKENS_STD" \
                --mean-output-tokens "$MEAN_OUTPUT_TOKENS" \
                --stddev-output-tokens "$STDDEV_OUTPUT_TOKENS" \
                --num-concurrent-requests "$concurrency" \
                --timeout "$TIMEOUT" \
                --max-num-completed-requests "$MAX_NUM_COMPLETED_REQUESTS" \
                --results-dir "$RESULT_SUBDIR" \
                --additional-sampling-params "$SAMPLING_PARAMS" \
                --llm-api "$LLMPERF_API" \
                --tokenizer "$TOKENIZER_NAME" \
                --count-output-tokens-with-tokenizer \
                --lora-name-prefix $LORANAME \
                --max-loras $MAXLORA\
                &> "$LOG_FILE"
                
        else
            python "$LLMPERF_BENCHMARKING_CODE_PATH" \
                --model "$MODEL_NAME" \
                --mean-input-tokens "$sonnet_input_tokens" \
                --stddev-input-tokens "$SONNET_INPUT_TOKENS_STD" \
                --mean-output-tokens "$MEAN_OUTPUT_TOKENS" \
                --stddev-output-tokens "$STDDEV_OUTPUT_TOKENS" \
                --num-concurrent-requests "$concurrency" \
                --timeout "$TIMEOUT" \
                --max-num-completed-requests "$MAX_NUM_COMPLETED_REQUESTS" \
                --results-dir "$RESULT_SUBDIR" \
                --additional-sampling-params "$SAMPLING_PARAMS" \
                --llm-api "$LLMPERF_API"\
                --tokenizer "$TOKENIZER_NAME" \
                --count-output-tokens-with-tokenizer \
                &> "$LOG_FILE"
        fi

        end_time=$(date +%s)
        total_time=$((end_time - start_time))
        total_minutes=$((total_time / 60))
        remaining_seconds=$((total_time % 60))   
        echo "Finished: Speculative Tokens=$num_speculative_tokens | Dataset=$dataset | Concurrency=$concurrency"
        echo "Results stored in: $RESULT_SUBDIR"
        echo " Total time taken: ${total_minutes} minutes and ${remaining_seconds} seconds" 
        echo "---------------------------------------------"
    done
    
    curl http://localhost:${PORT}/metrics > "$RESULTS_DATASET_DIR/metrics.log"

    conda deactivate
    sleep 5
}

run_benchmarking_dataset(){
    export OPENAI_API_BASE="http://localhost:${PORT}/v1"
    export OPENAI_API_KEY='1234'

    num_speculative_tokens=$1
    dataset=$2
    tensor_parallel_size=$3
    test_lora=$4
    echo "---------------------------------------------"
    echo "Starting benchmark script..."

    echo "Activating conda environment: $LLMPERF_ENV"
    source $CONDA_INIT_SCRIPT
    conda activate $LLMPERF_ENV

    echo "Running benchmark with Dataset: $dataset"
    SAMPLING_PARAMS='{"temperature": 0, "seed": 11111}'
        if [ "$test_lora" = true ] ; then
        LORANAME="lora"
        if [ "$tensor_parallel_size" -eq 1 ] ; then
            MAXLORA=8
        fi
        if [ "$tensor_parallel_size" -eq 2 ] ; then
            MAXLORA=16
        fi
        if [ "$tensor_parallel_size" -eq 4 ] ; then
            MAXLORA=16
        fi
        RESULTS_DATASET_DIR="$RESULTS_BASE_DIR/speculative_tokens_$num_speculative_tokens/$dataset/lora"
    else
        RESULTS_DATASET_DIR="$RESULTS_BASE_DIR/speculative_tokens_$num_speculative_tokens/$dataset/base"
    fi

    dataset_path="$DATASET_BASE_PATH/$dataset.json"

    for concurrency in "${CONCURRENCY_VALUES[@]}"; do
        echo "Running benchmark with $concurrency concurrent requests..."
        start_time=$(date +%s)
        RESULT_SUBDIR="$RESULTS_DATASET_DIR/tp_${tensor_parallel_size}/concurrency_$concurrency"
        LOG_FILE="$RESULT_SUBDIR/run_log.log"
        mkdir -p "$RESULT_SUBDIR"
        if [ "$test_lora" = true ] ; then
            python "$LLMPERF_BENCHMARKING_CODE_PATH" \
                --model "$MODEL_NAME" \
                --mean-output-tokens "$MEAN_OUTPUT_TOKENS" \
                --stddev-output-tokens "$STDDEV_OUTPUT_TOKENS" \
                --num-concurrent-requests "$concurrency" \
                --timeout "$TIMEOUT" \
                --max-num-completed-requests "$MAX_NUM_COMPLETED_REQUESTS" \
                --dataset "$dataset_path" \
                --results-dir "$RESULT_SUBDIR" \
                --additional-sampling-params "$SAMPLING_PARAMS" \
                --llm-api "$LLMPERF_API" \
                --count-output-tokens-with-tokenizer \
                --tokenizer "$TOKENIZER_NAME" \
                --max-loras $MAXLORA \
                &> "$LOG_FILE"
                
        else
            python "$LLMPERF_BENCHMARKING_CODE_PATH" \
                --model "$MODEL_NAME" \
                --mean-output-tokens "$MEAN_OUTPUT_TOKENS" \
                --stddev-output-tokens "$STDDEV_OUTPUT_TOKENS" \
                --num-concurrent-requests "$concurrency" \
                --timeout "$TIMEOUT" \
                --max-num-completed-requests "$MAX_NUM_COMPLETED_REQUESTS" \
                --dataset "$dataset_path" \
                --results-dir "$RESULT_SUBDIR" \
                --additional-sampling-params "$SAMPLING_PARAMS" \
                --llm-api "$LLMPERF_API" \
                --count-output-tokens-with-tokenizer \
                --tokenizer "$TOKENIZER_NAME" \
                &> "$LOG_FILE"
        fi

        end_time=$(date +%s)
        total_time=$((end_time - start_time))
        total_minutes=$((total_time / 60))
        remaining_seconds=$((total_time % 60))   
        echo "Finished: Speculative Tokens=$num_speculative_tokens | Dataset=$dataset | Concurrency=$concurrency"
        echo "Results stored in: $RESULT_SUBDIR"
        echo " Total time taken: ${total_minutes} minutes and ${remaining_seconds} seconds" 
        echo "---------------------------------------------"
    done
    
    curl http://localhost:${PORT}/metrics > "$RESULTS_DATASET_DIR/metrics.log"

    conda deactivate
    sleep 5
}

echo "[INFO] ====================================================="
echo "[INFO] LLMPerf Benchmark Configuration"
echo "  - Benchmark Script          : $LLMPERF_BENCHMARKING_CODE_PATH"
echo "  - Datasets                  : ${DATASETS[*]}"
echo "  - Sonnet input tokens       : ${SONNET_INPUT_TOKENS_VALUES[*]}"
echo "  - Concurrency Levels        : ${CONCURRENCY_VALUES[*]}"
echo "  - Tensor parallel sizes     : ${TENSOR_PARALLEL_SIZES[*]}"
echo "  - Mean Output Tokens        : $MEAN_OUTPUT_TOKENS"
echo "  - Stddev Output Tokens      : $STDDEV_OUTPUT_TOKENS"
echo "  - Timeout (s)               : $TIMEOUT"
echo "  - Max Completed Requests    : $MAX_NUM_COMPLETED_REQUESTS"
echo "  - Dataset Base Path         : $DATASET_BASE_PATH"
echo "  - Results Base Directory    : $RESULTS_BASE_DIR"
echo "  - Sampling Params           : $SAMPLING_PARAMS"
echo "[INFO] ====================================================="

# SONNET BENCHMARKS
for tensor_parallel_size in "${TENSOR_PARALLEL_SIZES[@]}"; do
    for num_speculative_tokens in "${NUM_SPECULATIVE_TOKENS[@]}"; do
        for lora in "${LORA[@]}"; do
            start_vllm_server "$num_speculative_tokens" "$tensor_parallel_size" "$lora"
            for sonnet_input_tokens in "${SONNET_INPUT_TOKENS_VALUES[@]}"; do
                 run_benchmarking_sonnet "$num_speculative_tokens" "$sonnet_input_tokens" "$tensor_parallel_size" "$lora"
            done
            kill_vllm
        done
    done
done

# # DATASET BENCHMARKS
# for dataset in "${DATASETS[@]}"; do
#     for tensor_parallel_size in "${TENSOR_PARALLEL_SIZES[@]}"; do
#         for num_speculative_tokens in "${NUM_SPECULATIVE_TOKENS[@]}"; do
#             for lora in "${LORA[@]}"; do
#                 start_vllm_server "$num_speculative_tokens" "$tensor_parallel_size" "$lora"
#                 run_benchmarking_dataset "$num_speculative_tokens" "$dataset" "$tensor_parallel_size" "$lora"
#                 kill_vllm
#             done
#         done
#     done
# done

echo "All benchmarks completed."


