#!/bin/bash

# Runs the "175B" parameter model

######################## Environment variables for performance tuning #########################
export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
# export NCCL_DEBUG=${NCCL_DEBUG:-INFO}
#export NCCL_TIMEOUT=${NCCL_TIMEOUT:-1800}


######################## Checkpoint and log paths #########################
CHECKPOINT_PATH=${1:-"checkpoints/gpt3_175b_fp16"}
TENSORBOARD_LOGS_PATH=${2:-"tensorboard_logs/gpt3_175b_fp16"}
# VOCAB_FILE=$3 #<Specify path to file>/gpt2-vocab.json
# MERGE_FILE=$4 #<Specify path to file>/gpt2-merges.txt
# DATA_PATH=$5 #<Specify path and file prefix>_text_document
DATA_CACHE_PATH="${PWD}/benchmark_cache_gpt3_175b_fp16"

mkdir -p "$(dirname "$CHECKPOINT_PATH")"
mkdir -p "$(dirname "$TENSORBOARD_LOGS_PATH")"
mkdir -p "$DATA_CACHE_PATH"

######################## Arguments (env var controlled) #########################
GPUS_PER_NODE=${NPROC_PER_NODE:-8}  # Use NPROC_PER_NODE from environment or default to 8
NUM_NODES=${NNODES:-1}              # Use NNODES from environment or default to 1
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-6000}
NODE_RANK=${NODE_RANK:-0}
TP_SIZE=${TP_SIZE:-8}
CP_SIZE=${CP_SIZE:-1}
PP_SIZE=${PP_SIZE:-16}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-1536}
NUM_LAYERS=${NUM_LAYERS:-96}
HIDDEN_SIZE=${HIDDEN_SIZE:-12288}
SEQ_LENGTH=${SEQ_LENGTH:-2048}
TRAIN_SAMPLES=${TRAIN_SAMPLES:-500000}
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
echo "MICRO_BATCH_SIZE: $MICRO_BATCH_SIZE"
echo "GLOBAL_BATCH_SIZE: $GLOBAL_BATCH_SIZE"
echo "NUM_LAYERS: $NUM_LAYERS"
echo "HIDDEN_SIZE: $HIDDEN_SIZE"
echo "SEQ_LENGTH: $SEQ_LENGTH"
echo "TRAIN_SAMPLES: $TRAIN_SAMPLES"
echo "DURATION: $DURATION"


DISTRIBUTED_ARGS=(
    --nproc_per_node $GPUS_PER_NODE 
    --nnodes $NUM_NODES
    --node_rank $NODE_RANK
    --master_addr $MASTER_ADDR
    --master_port $MASTER_PORT
)

GPT_MODEL_ARGS=(
    --num-layers $NUM_LAYERS 
    --hidden-size $HIDDEN_SIZE 
    --num-attention-heads 64
    --seq-length $SEQ_LENGTH 
    --max-position-embeddings $SEQ_LENGTH 
    --attention-backend auto # Can use (flash/fused/unfused/local)
    # --recompute-activations # activation checkpointing
)

TRAINING_ARGS=(
    --micro-batch-size $MICRO_BATCH_SIZE 
    --global-batch-size $GLOBAL_BATCH_SIZE 
    # --rampup-batch-size 16 16 5859375
    --train-iters $TRAIN_SAMPLES 
    --weight-decay 0.1 
    --adam-beta1 0.9 
    --adam-beta2 0.95 
    --init-method-std 0.006 
    --clip-grad 1.0 
    --fp16
    --lr 6.0e-5 
    --lr-decay-style cosine 
    --min-lr 6.0e-6
    --lr-warmup-fraction .001 
    --lr-decay-iters 430000
    --exit-duration-in-mins $DURATION  # After this time, the training will exit
)

MODEL_PARALLEL_ARGS=(
	--tensor-model-parallel-size $TP_SIZE 
	--pipeline-model-parallel-size $PP_SIZE
    --sequence-parallel  # Always enable sequence parallelism with TP_SIZE=2
    --use-distributed-optimizer
)

DATA_ARGS=(
    # --data-path $DATA_PATH 
    # --vocab-file $VOCAB_FILE 
    # --merge-file $MERGE_FILE 
    # --split 949,50,1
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

EVAL_AND_LOGGING_ARGS=(
    --log-interval 1
    --save-interval 10000 
    --eval-interval 1000 
    --log-throughput
    # --save $CHECKPOINT_PATH 
    # --load $CHECKPOINT_PATH 
    --eval-iters 1
    --tensorboard-dir $TENSORBOARD_LOGS_PATH 
)

torchrun ${DISTRIBUTED_ARGS[@]} pretrain_gpt.py \
    ${GPT_MODEL_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${MODEL_PARALLEL_ARGS[@]} \
    ${DATA_ARGS[@]} \
    ${EVAL_AND_LOGGING_ARGS[@]}