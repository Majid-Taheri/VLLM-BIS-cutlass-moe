export LORA_PATH=/home/ubuntu/models/rft/tuned-qwen3-32b
export SPECULATIVE_MODEL_PATH=/home/ubuntu/models/eagles/70b-eagle3
vllm serve /home/ubuntu/models/Qwen3-32B \
    --trust-remote-code \
    -tp 2 \
    --port 8080 \
    --enable-lora \
    --max-loras 16 \
    --lora-modules  \
        adapter0=$LORA_PATH \
        adapter1=$LORA_PATH \
        adapter2=$LORA_PATH \
        adapter3=$LORA_PATH \
        adapter4=$LORA_PATH \
        adapter5=$LORA_PATH \
        adapter6=$LORA_PATH \
        adapter7=$LORA_PATH \
        adapter8=$LORA_PATH \
        adapter9=$LORA_PATH \
        adapter10=$LORA_PATH \
        adapter11=$LORA_PATH \
        adapter12=$LORA_PATH \
        adapter13=$LORA_PATH \
        adapter14=$LORA_PATH \
        adapter15=$LORA_PATH \
    --max-lora-rank 32 \
    --no-enable-prefix-caching \
    --enforce-eager \
    # --speculative-config "{\"method\": \"eagle3\", \"model\": \"$SPECULATIVE_MODEL_PATH\", \"num_speculative_tokens\": 5}" \
    # --compilation_config '{"compile_sizes": [1,2,4,8,16,32,64], "cudagraph_specialize_lora": "True"}' \
