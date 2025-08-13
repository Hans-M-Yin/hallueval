#!/bin/bash
MODEL_PATH="./Qwen2.5-VL-72B-Instruct"
PORT=18901
SERVED_NAME="Qwen2.5-VL-72B-Instruct"
PYTHON_SCRIPT="experiment2/run_experiment2.py"
LOG_FILE="vllm_automat_$SERVED_NAME.log"
TENSOR_PARALLEL_SIZE=8
MAX_MODEL_LEN=32768
SERVER_IP="222.29.51.246"
start_vllm() {
    echo "[$(date)] starting vLLM server..." | tee -a $LOG_FILE
    vllm serve $MODEL_PATH \
        --port $PORT \
        --gpu-memory-utilization 0.8 \
        --max-model-len $MAX_MODEL_LEN \
        --tensor-parallel-size $TENSOR_PARALLEL_SIZE \
        --served-model-name $SERVED_NAME \
        --trust-remote-code \
        --disable-log-requests \
        --limit-mm-per-prompt "image=2" &> vllm.log &
    
    echo $! > vllm.pid
    echo "[$(date)] vLLM server started(PID: $(cat vllm.pid))." | tee -a $LOG_FILE
}
wait_for_service() {
    timeout=900
    while [ $timeout -gt 0 ]; do
        if lsof -i :$PORT &> /dev/null; then
            echo "[$(date)] vLLM port at $PORT." | tee -a $LOG_FILE
            return 0
        fi
        sleep 1
        ((timeout--))
    done
    return 1
}
run_python_client() {
    echo "[$(date)] Running ${PYTHON_SCRIPT}..." | tee -a $LOG_FILE
    python $PYTHON_SCRIPT --counterfactual True --model_name $SERVED_NAME --api_url "http://$SERVER_IP:$PORT/v1"
    python $PYTHON_SCRIPT --counterfactual False --model_name $SERVED_NAME --api_url "http://$SERVER_IP:$PORT/v1"
    local status=$?
    if [ $status -ne 0 ]; then
        echo "Error $status" | tee -a $LOG_FILE
    else
        echo "[$(date)] $PYTHON_SCRIPT Finished running." | tee -a $LOG_FILE
    fi
    return $status
}
stop_vllm() {
    echo "[$(date)] Shutting down vLLM." | tee -a $LOG_FILE
    kill -15 $(cat vllm.pid) 2>/dev/null
    sleep 2
    pkill -P $(cat vllm.pid) 2>/dev/null
    pkill -f "ray" 2>/dev/null
    rm -f vllm.pid
}
{
    start_vllm && \
    wait_for_service && \
    run_python_client
}
stop_vllm