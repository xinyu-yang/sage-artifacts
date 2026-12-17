#!/bin/bash

# LLaMA-3 8B Training with Staged Initialization for Fast Migration Profiling
# This script enables three-stage initialization to measure migration overhead.
#
# Key Metrics:
#   Stage 1 (CPU): ~10-15% - Argument parsing, tokenizer, checkpoint to CPU
#   Stage 2 (NCCL+JIT): ~85% - NCCL groups, JIT warmup (NO model memory)
#   Stage 3 (Model): ~5-10% - Model allocation, optimizer (MIGRATION OVERHEAD)

######################## Environment variables for performance tuning #########################
export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}

######################## Arguments #########################
CHECKPOINT_PATH=${1:-"checkpoints/llama3_staged_init"}
TENSORBOARD_LOGS_PATH=${2:-"tensorboard_logs/llama3_staged_init"}
TOKENIZER_ARG=${3:-"MOCK"} # Path to tokenizer model, or "MOCK"
DATA_ARG=${4:-"MOCK"}     # Data prefix, or "MOCK"


######################## Distributed training setup #########################
GPUS_PER_NODE=${NPROC_PER_NODE:-8}
NUM_NODES=${NNODES:-1}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-29500}
NODE_RANK=${NODE_RANK:-0}
WORLD_SIZE=$(($GPUS_PER_NODE*$NUM_NODES))

# Create directories if they don't exist
mkdir -p "$(dirname "$CHECKPOINT_PATH")"
mkdir -p "$(dirname "$TENSORBOARD_LOGS_PATH")"

# Log distributed training configuration
echo "=== Staged Initialization Profiling ==="
echo "GPUS_PER_NODE: $GPUS_PER_NODE"
echo "NUM_NODES: $NUM_NODES"
echo "MASTER_ADDR: $MASTER_ADDR"
echo "MASTER_PORT: $MASTER_PORT"
echo "NODE_RANK: $NODE_RANK"
echo "WORLD_SIZE: $WORLD_SIZE"
echo "============================================="

# Path to the pretrain_gpt.py script
PRETRAIN_SCRIPT_PATH="pretrain_gpt.py"

# Model and training parameters (configurable via env vars)
TP_SIZE=${TP_SIZE:-8}
CP_SIZE=${CP_SIZE:-1}
PP_SIZE=${PP_SIZE:-1}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-128}
NUM_LAYERS=${NUM_LAYERS:-32}
HIDDEN_SIZE=${HIDDEN_SIZE:-4096}
FFN_HIDDEN_SIZE=${FFN_HIDDEN_SIZE:-14336}
SEQ_LENGTH=${SEQ_LENGTH:-8192}

TRAIN_SAMPLES=${TRAIN_SAMPLES:-12800}
DURATION=${DURATION:-1000}


echo "TP_SIZE: $TP_SIZE"
echo "CP_SIZE: $CP_SIZE"
echo "PP_SIZE: $PP_SIZE"
echo "MICRO_BATCH_SIZE: $MICRO_BATCH_SIZE"
echo "GLOBAL_BATCH_SIZE: $GLOBAL_BATCH_SIZE"
echo "NUM_LAYERS: $NUM_LAYERS"
echo "HIDDEN_SIZE: $HIDDEN_SIZE"
echo "FFN_HIDDEN_SIZE: $FFN_HIDDEN_SIZE"
echo "SEQ_LENGTH: $SEQ_LENGTH"
echo "TRAIN_SAMPLES: $TRAIN_SAMPLES"
echo "DURATION: $DURATION"


# Fixed model and training parameters
DTYPE="fp16"
MAX_POSITION_EMBEDDINGS=8192

# Data cache path
DATA_CACHE_PATH="${PWD}/benchmark_cache_llama3_staged_init"
mkdir -p "$DATA_CACHE_PATH"

DISTRIBUTED_ARGS=(
    --nproc_per_node $GPUS_PER_NODE
    --nnodes $NUM_NODES
    --node_rank $NODE_RANK
    --master_addr $MASTER_ADDR
    --master_port $MASTER_PORT
)

MODEL_ARGS=(
    --use-mcore-models
    --num-layers $NUM_LAYERS
    --hidden-size $HIDDEN_SIZE
    --ffn-hidden-size $FFN_HIDDEN_SIZE
    --num-attention-heads 32
    --group-query-attention
    --num-query-groups 8
    --kv-channels 128
    --seq-length $SEQ_LENGTH
    --max-position-embeddings $MAX_POSITION_EMBEDDINGS
    --position-embedding-type rope
    --rotary-base 1000000
    --rotary-percent 1.0
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --swiglu
    --init-method-std 0.0134
    --attention-backend fused
    --apply-layernorm-1p
    --untie-embeddings-and-output-weights
    --disable-bias-linear
)

TRAINING_ARGS=(
    --micro-batch-size $MICRO_BATCH_SIZE
    --global-batch-size $GLOBAL_BATCH_SIZE
    --train-samples $TRAIN_SAMPLES
    --lr 0.00015
    --min-lr 0.00001
    --decoupled-lr 5.0e-4
    --decoupled-min-lr 4.5e-5
    --lr-decay-style cosine
    --clip-grad 1.0
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.95
    --bf16
    --grad-reduce-in-bf16
    --cross-entropy-loss-fusion
    --calculate-per-token-loss
    --manual-gc
    --empty-unused-memory-level 1
    --exit-duration-in-mins $DURATION
)

# Model parallelism arguments
MODEL_PARALLEL_ARGS=(
    --tensor-model-parallel-size $TP_SIZE
    --context-parallel-size $CP_SIZE
    --pipeline-model-parallel-size $PP_SIZE
    --sequence-parallel
)

# DDP arguments
DDP_ARGS=(
    --use-distributed-optimizer
    --overlap-grad-reduce
    --overlap-param-gather
)
TRAINING_ARGS+=("${DDP_ARGS[@]}")


# Data arguments (mock data for profiling)
DATA_ARGS_LIST=(
    "--mock-data"
    "--tokenizer-type NullTokenizer"
    "--vocab-size 128256"
    "--data-cache-path ${DATA_CACHE_PATH}"
    "--tiktoken-pattern v2"
    "--split '99,1,0'"
    "--no-create-attention-mask-in-dataloader"
    "--no-mmap-bin-files"
    "--num-workers 1"
)

EVAL_AND_LOGGING_ARGS=(
    --log-interval 1
    --eval-iters 1
    --eval-interval 100
    --save-interval 1000
    --log-throughput
    --ckpt-format torch_dist
    --distributed-timeout-minutes 60
    --tensorboard-dir "$TENSORBOARD_LOGS_PATH"
)

# ============================================
# STAGED INITIALIZATION - Key arguments
# ============================================
STAGED_INIT_ARGS=(
    --staged-init              # Enable three-stage initialization
    --staged-init-profile      # Print detailed timing report
)

echo ""
echo "=== STAGED INITIALIZATION ENABLED ==="
echo "This will split initialization into:"
echo "  Stage 1: CPU preparation (overlappable with previous job)"
echo "  Stage 2: NCCL + JIT warmup (NO model memory)"
echo "  Stage 3: Model memory allocation (ACTUAL migration overhead)"
echo "============================================="
echo ""

# Ensure pretrain_gpt.py is found
if [ ! -f "$PRETRAIN_SCRIPT_PATH" ]; then
    echo "Error: pretrain_gpt.py not found at $PRETRAIN_SCRIPT_PATH"
    echo "Please ensure you are running this script from the root of the Megatron-LM repository."
    exit 1
fi

# Run the training command with staged initialization
torchrun ${DISTRIBUTED_ARGS[@]} \
    "$PRETRAIN_SCRIPT_PATH" \
    ${MODEL_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${MODEL_PARALLEL_ARGS[@]} \
    ${DATA_ARGS_LIST[@]} \
    ${EVAL_AND_LOGGING_ARGS[@]} \
    ${STAGED_INIT_ARGS[@]}

set +x
