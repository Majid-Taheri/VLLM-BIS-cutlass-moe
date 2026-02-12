BS=4
PROMPT_LEN=1600
TENSORBORD_DIR=/home/ubuntu/vllm/lora_profile_test
MODEL_PATH=/home/ubuntu/models
export VLLM_DISABLE_BARRIERS=1

for MODEL in Qwen3-32B
do
    echo "Running prefill profiling for model: $MODEL"
    python profile_prefill.py \
    --model $MODEL_PATH/$MODEL --tensor-parallel-size 4 \
    --max-num-batched-tokens 16384 --max-model-len 16384 \
    --max-lora-rank 32 \
    --tensorboard $TENSORBORD_DIR --batch-size $BS \
    --prompt-len $PROMPT_LEN --vocab-size 129280 \
    --enable-lora --enable-eagle \
    run_num_steps -n 5 \
    # --enforce-eager \



    echo "Running decode profiling for model: $MODEL"
    python profile_decode.py \
    --model $MODEL_PATH/$MODEL --tensor-parallel-size 4 \
    --max-num-batched-tokens 16384 --max-model-len 16384 \
    --max-lora-rank 32 \
    --tensorboard $TENSORBORD_DIR --batch-size $BS \
    --prompt-len $PROMPT_LEN --vocab-size 129280 \
    --enable-lora --enable-eagle \
    run_num_steps -n 5 \
    # --enforce-eager \

done