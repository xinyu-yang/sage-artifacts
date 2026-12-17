#!/bin/bash

# Runs Mixtral 8x7B model

######################## Environment variables for performance tuning #########################
export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
# export NCCL_DEBUG=${NCCL_DEBUG:-INFO}
#export NCCL_TIMEOUT=${NCCL_TIMEOUT:-1800}

######################## Checkpoint and log paths #########################
CHECKPOINT_PATH=${1:-"checkpoints/mixtral_8x7b_fp16"}
TENSORBOARD_LOGS_PATH=${2:-"tensorboard_logs/mixtral_8x7b_fp16"}
TOKENIZER_MODEL=${3:-"MOCK"}  # Path to tokenizer model, or "MOCK"
DATA_PATH=${4:-"MOCK"}        # Data prefix, or "MOCK"

# Create directories if they don't exist
mkdir -p "$(dirname "$CHECKPOINT_PATH")"
mkdir -p "$(dirname "$TENSORBOARD_LOGS_PATH")"

# Data cache path (useful for both mock and real data)
DATA_CACHE_PATH="${PWD}/benchmark_cache_mixtral_8x7b_fp16"
mkdir -p "$DATA_CACHE_PATH"

######################## Arguments (env var controlled) #########################
GPUS_PER_NODE=${NPROC_PER_NODE:-8}  # Use NPROC_PER_NODE from environment or default to 8
NUM_NODES=${NNODES:-1}              # Use NNODES from environment or default to 1
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-6000}
NODE_RANK=${NODE_RANK:-0}
TP_SIZE=${TP_SIZE:-1}
CP_SIZE=${CP_SIZE:-1}
PP_SIZE=${PP_SIZE:-4}
EP_SIZE=${EP_SIZE:-8}
NUM_EXPERTS=${NUM_EXPERTS:-8}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-256}
TRAIN_ITERS=${TRAIN_ITERS:-500000}
NUM_LAYERS=${NUM_LAYERS:-32}
HIDDEN_SIZE=${HIDDEN_SIZE:-4096}
FFN_HIDDEN_SIZE=${FFN_HIDDEN_SIZE:-14336}
DURATION=${DURATION:-1000}

WORLD_SIZE=$(($GPUS_PER_NODE*$NUM_NODES))

# log distributed training configuration
echo "=== Distributed Training Configuration ==="
echo "GPUS_PER_NODE: $GPUS_PER_NODE"
echo "NUM_NODES: $NUM_NODES"
echo "MASTER_ADDR: $MASTER_ADDR"
echo "MASTER_PORT: $MASTER_PORT"
echo "NODE_RANK: $NODE_RANK"
echo "WORLD_SIZE: $WORLD_SIZE"
echo "============================================="

echo "TP_SIZE: $TP_SIZE"
echo "CP_SIZE: $CP_SIZE"
echo "PP_SIZE: $PP_SIZE"
echo "EP_SIZE: $EP_SIZE"
echo "NUM_EXPERTS: $NUM_EXPERTS"
echo "MICRO_BATCH_SIZE: $MICRO_BATCH_SIZE"
echo "GLOBAL_BATCH_SIZE: $GLOBAL_BATCH_SIZE"
echo "TRAIN_ITERS: $TRAIN_ITERS"
echo "NUM_LAYERS: $NUM_LAYERS"
echo "HIDDEN_SIZE: $HIDDEN_SIZE"
echo "DURATION: $DURATION"

DISTRIBUTED_ARGS=(
    --nproc_per_node $GPUS_PER_NODE
    --nnodes $NUM_NODES
    --node_rank $NODE_RANK
    --master_addr $MASTER_ADDR
    --master_port $MASTER_PORT
)

MODEL_ARGS=(
    --use-mcore-models
    --disable-bias-linear
    --seq-length 4096
    --max-position-embeddings 32768
    --num-layers $NUM_LAYERS
    --hidden-size $HIDDEN_SIZE
    --ffn-hidden-size $FFN_HIDDEN_SIZE
    --num-attention-heads 32
    --init-method-std 0.01
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --normalization RMSNorm
    --position-embedding-type rope
    --swiglu
    --untie-embeddings-and-output-weights
    --group-query-attention
    --num-query-groups 8
    --no-masked-softmax-fusion
    --no-position-embedding
    --rotary-base 1000000
    --recompute-activations # activation checkpointing
)

MOE_ARGS=(
    --num-experts $NUM_EXPERTS
    --moe-router-topk 2
    --moe-router-load-balancing-type aux_loss
    --moe-aux-loss-coeff 1e-2
    --moe-grouped-gemm
    --moe-token-dispatcher-type alltoall
    --overlap-param-gather
    --overlap-grad-reduce
)

# Data arguments (conditional for mock vs real data)
DATA_ARGS=()
if [[ "$TOKENIZER_MODEL" == "MOCK" ]] || [[ "$DATA_PATH" == "MOCK" ]] || [[ -z "$TOKENIZER_MODEL" ]]; then
    DATA_ARGS+=(
        --mock-data
        --tokenizer-type NullTokenizer
        --vocab-size 128256
        --data-cache-path ${DATA_CACHE_PATH}
        --tiktoken-pattern v2
        --split '99,1,0'
        --no-create-attention-mask-in-dataloader
        --no-mmap-bin-files
        --num-workers 1
    )
else
    # Settings for real data
    DATA_ARGS+=(
        --tokenizer-type Llama2Tokenizer
        --tokenizer-model ${TOKENIZER_MODEL}
        --data-path $DATA_PATH
        --data-cache-path ${DATA_CACHE_PATH}
        --split 99990,8,2
        --no-create-attention-mask-in-dataloader
        --no-mmap-bin-files
        --num-workers 1
    )
fi

TRAINING_ARGS=(
    --micro-batch-size $MICRO_BATCH_SIZE
    --global-batch-size $GLOBAL_BATCH_SIZE
    --lr 1e-4
    --train-iters $TRAIN_ITERS
    --lr-decay-iters 320000
    --lr-decay-style cosine
    --min-lr 1.0e-5
    --weight-decay 0.1
    --lr-warmup-iters 500
    --clip-grad 1.0
    --bf16
    --exit-duration-in-mins $DURATION  # After this time, the training will exit
)

MODEL_PARALLEL_ARGS=(
    --tensor-model-parallel-size $TP_SIZE
    --context-parallel-size $CP_SIZE
    --pipeline-model-parallel-size $PP_SIZE
    --expert-model-parallel-size $EP_SIZE
    --use-distributed-optimizer
    --sequence-parallel
)

EVAL_AND_LOGGING_ARGS=(
    --log-interval 1
    --save-interval 10000
    --eval-interval 1000
    --eval-iters 10
    --log-throughput
    # --save $CHECKPOINT_PATH
    # --load $CHECKPOINT_PATH
    --tensorboard-dir $TENSORBOARD_LOGS_PATH
    --no-load-optim
    --no-load-rng
)

if [ -n "${WANDB_API_KEY}" ]; then
    EVAL_AND_LOGGING_ARGS+=(
        --wandb-project ${WANDB_PROJECT:-"Mixtral"}
        --wandb-exp-name ${WANDB_NAME:-"Mixtral_8x7B"}
    )
fi

torchrun ${DISTRIBUTED_ARGS[@]} pretrain_gpt.py \
    ${MODEL_ARGS[@]} \
    ${MOE_ARGS[@]} \
    ${DATA_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${MODEL_PARALLEL_ARGS[@]} \
    ${EVAL_AND_LOGGING_ARGS[@]}