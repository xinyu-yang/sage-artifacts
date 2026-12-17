# Megatron-LM Three-Stage Initialization for Fast Migration

## 1. Executive Summary

**Problem**: Megatron-LM initialization takes significant time, blocking job migration.

**Key Finding**: NCCL group initialization (~48%) and JIT warmup (~40%) do NOT require model parameters. They can run before model memory allocation.

**Solution**: Three-stage initialization that reduces migration overhead from ~90% to ~5-10%.

```
┌─────────────────────────────────────────────────────────────────────────┐
│  Stage 1: CPU Prep (~10-15%)     │  Overlappable with previous job     │
│  Stage 2: NCCL + JIT (~85%)      │  No model memory needed             │
│  Stage 3: Model Memory (~5-10%)  │  Actual migration overhead          │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Empirical Analysis

### 2.1 Log Analysis Results

**Source**: `llama-dp` experiment (8 GPUs, TP=4, PP=1, DP=2, LLaMA-8B)

| Component | Time | % of Total |
|-----------|------|------------|
| **Total Megatron Init** | 6.783s | 100% |
| NCCL Communicator Init (24 groups) | 3.28s | **48.4%** |
| JIT Warmup + Kernel Compilation | 2.8s | **41.6%** |
| Dataset/Fused Kernels | 0.68s | 10% |

### 2.2 Validation Against Research Papers

| Metric | TrainMover (NSDI'25) | Our Logs | Match |
|--------|---------------------|----------|-------|
| NCCL Init % | 47.92% | 48.4% | ✓ |
| Cold Warmup % | 40.15% | 41.6% | ✓ |

### 2.3 NCCL Groups in Megatron-LM

From `megatron/core/parallel_state.py:431-1215`, 23+ process groups are created:

| Groups | Purpose | Example |
|--------|---------|---------|
| DP groups | Data parallel gradient sync | DATA_PARALLEL_GROUP |
| TP groups | Tensor parallel all-reduce | TENSOR_MODEL_PARALLEL_GROUP |
| PP groups | Pipeline send/recv | PIPELINE_MODEL_PARALLEL_GROUP |
| CP groups | Context parallel | CONTEXT_PARALLEL_GROUP |
| EP groups | Expert parallel (MoE) | EXPERT_MODEL_PARALLEL_GROUP |
| Combined | TP+DP, TP+CP, etc. | TENSOR_AND_DATA_PARALLEL_GROUP |

Each `create_group()` triggers NCCL communicator initialization with global synchronization.

---

## 3. Key Insight: Dependency Analysis

### 3.1 What Does NOT Require Model Parameters

```
NCCL Group Init (mpu.initialize_model_parallel)
  ├── Requires: args, torch.distributed
  ├── Does NOT require: model parameters ✓
  └── Only needs: topology (ranks, world_size, parallelism config)

JIT Warmup (_warmup_jit_function at initialize.py:439)
  ├── Requires: args, NCCL groups, GPU
  ├── Does NOT require: model parameters ✓
  └── Uses: dummy tensors via torch.rand()
      Example: bias = torch.rand(ffn_hidden_size // tp_size, device="cuda")
```

### 3.2 What DOES Require Model Parameters

```
Model GPU Allocation (training.py:972)
  └── model_module.cuda(torch.cuda.current_device())

DDP/FSDP Wrapper (training.py:1033-1039)
  └── Creates gradient buckets based on model size

Optimizer Creation (distrib_optimizer.py)
  └── Allocates momentum + variance tensors (2x model size for Adam)
```

### 3.3 Deferred Allocation Support

Megatron-LM already supports deferred GPU allocation:

```python
# Option 1: Meta device (training.py:938-940)
if args.init_model_with_meta_device:
    with torch.device('meta'):
        model = build_model()  # No GPU memory!

# Option 2: CPU initialization for FSDP2 (training.py:970)
if args.use_torch_fsdp2 and args.use_cpu_initialization:
    # Skip model.cuda()
```

---

## 4. Three-Stage Architecture

### 4.1 Stage Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    STAGE 1: CPU-ONLY PREPARATION                        │
│                    (~10-15% of total, fully overlappable)               │
├─────────────────────────────────────────────────────────────────────────┤
│  1. Argument parsing and validation                                     │
│  2. Tokenizer loading                                                   │
│  3. Checkpoint loading to CPU/pinned memory                             │
│  4. Dataset index building                                              │
│  5. DataLoader creation                                                 │
│  6. Optimizer config preparation (no tensors)                           │
└─────────────────────────────────────────────────────────────────────────┘
                                    ↓
┌─────────────────────────────────────────────────────────────────────────┐
│                    STAGE 2: NCCL + JIT WARMUP                           │
│                    (~85% of total, NO model memory)                     │
├─────────────────────────────────────────────────────────────────────────┤
│  1. torch.distributed.init_process_group                                │
│  2. mpu.initialize_model_parallel (23+ NCCL groups)                     │
│  3. Random seed setup                                                   │
│  4. Fused kernel compilation                                            │
│  5. JIT warmup with dummy tensors                                       │
│  6. Model structure on meta device (optional)                           │
└─────────────────────────────────────────────────────────────────────────┘
                                    ↓
┌─────────────────────────────────────────────────────────────────────────┐
│                    STAGE 3: MODEL MEMORY ALLOCATION                     │
│                    (~5-10% of total, MIGRATION OVERHEAD)                │
├─────────────────────────────────────────────────────────────────────────┤
│  1. Materialize model on GPU (model.cuda() or from meta device)         │
│  2. FP16/BF16 conversion (Float16Module wrap)                           │
│  3. DDP/FSDP wrapper initialization                                     │
│  4. Optimizer state tensor allocation                                   │
│  5. Load checkpoint state from CPU to GPU                               │
│  6. Parameter broadcasting (if data_parallel_random_init)               │
└─────────────────────────────────────────────────────────────────────────┘
```

### 4.2 Migration Scenarios

**Scenario A: Pre-scheduled Migration**
```
Time ──────────────────────────────────────────────────────────────────►
Job A:    [═══════ Training ═══════][Save]
Job B:         [Stage1][══ Stage2 ══][S3][ Training ... ]
                  ↑          ↑         ↑
              Overlap    No model    Only 5-10%
              with A     memory      blocked
```

**Scenario B: Checkpoint-based Restart**
```
Time ──────────────────────────────────────────────────────────────────►
          [═══ Load checkpoint from storage ═══]
                    [Stage1][══ Stage2 ══][S3][ Training ]
                       ↑          ↑         ↑
                   Overlap     Can start   Migration
                   loading     early       overhead
```

---

## 5. Implementation Plan

### 5.1 Files to Modify

| File | Changes |
|------|---------|
| `megatron/training/training.py` | Add staged init entry point |
| `megatron/training/initialize.py` | Split `initialize_megatron()` |
| `megatron/core/parallel_state.py` | No changes (already modular) |
| `megatron/training/checkpointing.py` | Add `cpu_only` parameter |
| `megatron/training/arguments.py` | Add new CLI arguments |

### 5.2 New Files to Create

| File | Purpose |
|------|---------|
| `megatron/training/staged_init.py` | Main staged initialization logic |

### 5.3 Detailed Implementation

#### 5.3.1 Core Data Structures

```python
# megatron/training/staged_init.py

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import time
import torch

@dataclass
class StagedInitTiming:
    """Timing data for each stage."""
    stage1: Dict[str, float] = field(default_factory=dict)
    stage2: Dict[str, float] = field(default_factory=dict)
    stage3: Dict[str, float] = field(default_factory=dict)

    def total(self, stage: int) -> float:
        stages = {1: self.stage1, 2: self.stage2, 3: self.stage3}
        return sum(stages[stage].values())

    def report(self, rank: int = 0):
        if torch.distributed.is_initialized() and torch.distributed.get_rank() != rank:
            return
        print("\n" + "=" * 60)
        print("STAGED INITIALIZATION TIMING REPORT")
        print("=" * 60)
        for i, (name, stage) in enumerate([(self.stage1, "Stage 1 (CPU)"),
                                            (self.stage2, "Stage 2 (NCCL+JIT)"),
                                            (self.stage3, "Stage 3 (Model Memory)")], 1):
            print(f"\n{name}:")
            for k, v in stage.items():
                print(f"  {k:40s}: {v:8.3f}s")
            print(f"  {'TOTAL':40s}: {self.total(i):8.3f}s")
        print("=" * 60)


@dataclass
class StagedInitState:
    """State passed between stages."""
    # Stage 1 outputs
    args: Any = None
    checkpoint_state: Optional[Dict] = None
    train_iterator: Any = None
    valid_iterator: Any = None
    test_iterator: Any = None

    # Stage 2 outputs
    model_on_meta: Optional[List] = None

    # Stage 3 outputs
    model: Optional[List] = None
    optimizer: Any = None
    opt_param_scheduler: Any = None

    # Timing
    timing: StagedInitTiming = field(default_factory=StagedInitTiming)
```

#### 5.3.2 Stage 1: CPU-Only Preparation

```python
def stage1_cpu_preparation(
    extra_args_provider=None,
    args_defaults={},
    train_valid_test_dataset_provider=None,
) -> StagedInitState:
    """
    Stage 1: CPU-only operations that can overlap with previous job.

    NO distributed initialization here - that requires GPU.
    """
    state = StagedInitState()

    # 1. Parse arguments (no distributed yet)
    start = time.perf_counter()
    from megatron.training.arguments import parse_args
    state.args = parse_args(extra_args_provider, ignore_unknown_args=False)
    for key, value in args_defaults.items():
        if getattr(state.args, key, None) is None:
            setattr(state.args, key, value)
    state.timing.stage1['argument_parsing'] = time.perf_counter() - start

    # 2. Load tokenizer
    start = time.perf_counter()
    from megatron.training.tokenizer import build_tokenizer
    _ = build_tokenizer(state.args)
    state.timing.stage1['tokenizer_loading'] = time.perf_counter() - start

    # 3. Load checkpoint to CPU (if exists)
    start = time.perf_counter()
    if state.args.load:
        state.checkpoint_state = _load_checkpoint_to_cpu(state.args.load)
    state.timing.stage1['checkpoint_load_cpu'] = time.perf_counter() - start

    # 4. Build datasets (CPU operation)
    start = time.perf_counter()
    if train_valid_test_dataset_provider:
        # Note: Full data iterator setup needs distributed,
        # but dataset building is CPU-only
        pass  # Defer to after Stage 2
    state.timing.stage1['dataset_preparation'] = time.perf_counter() - start

    return state


def _load_checkpoint_to_cpu(load_dir: str) -> Dict:
    """Load checkpoint to CPU memory without applying to model."""
    import os
    from megatron.training.checkpointing import (
        get_checkpoint_name,
        _load_base_checkpoint
    )

    # Find latest checkpoint
    checkpoint_name = get_checkpoint_name(load_dir)

    # Load with map_location='cpu'
    state_dict = torch.load(checkpoint_name, map_location='cpu')

    return state_dict
```

#### 5.3.3 Stage 2: NCCL + JIT Warmup (No Model Memory)

```python
def stage2_nccl_and_jit(
    state: StagedInitState,
    model_provider_func=None,
    model_type=None,
) -> StagedInitState:
    """
    Stage 2: NCCL initialization and JIT warmup.

    Uses GPU but does NOT allocate model parameter memory.
    """
    args = state.args

    # 1. Initialize torch.distributed
    start = time.perf_counter()
    _initialize_distributed_backend(args)
    torch.cuda.synchronize()
    state.timing.stage2['torch_distributed_init'] = time.perf_counter() - start

    # 2. Initialize model parallel groups (NCCL - the big one!)
    start = time.perf_counter()
    from megatron.core import mpu
    mpu.initialize_model_parallel(
        tensor_model_parallel_size=args.tensor_model_parallel_size,
        pipeline_model_parallel_size=args.pipeline_model_parallel_size,
        virtual_pipeline_model_parallel_size=args.virtual_pipeline_model_parallel_size,
        context_parallel_size=args.context_parallel_size,
        expert_model_parallel_size=args.expert_model_parallel_size,
        # ... other parallelism configs
    )
    torch.cuda.synchronize()
    state.timing.stage2['model_parallel_init'] = time.perf_counter() - start

    # 3. Set random seeds (needs distributed)
    start = time.perf_counter()
    _set_random_seed(args.seed, args.data_parallel_random_init)
    state.timing.stage2['random_seed_setup'] = time.perf_counter() - start

    # 4. Compile dependencies
    start = time.perf_counter()
    _compile_dependencies()
    torch.cuda.synchronize()
    state.timing.stage2['compile_dependencies'] = time.perf_counter() - start

    # 5. JIT warmup with dummy tensors (NOT model params!)
    start = time.perf_counter()
    _warmup_jit_function()
    torch.cuda.synchronize()
    state.timing.stage2['jit_warmup'] = time.perf_counter() - start

    # 6. Optionally build model on meta device (no GPU memory)
    if model_provider_func and args.staged_init_meta_device:
        start = time.perf_counter()
        with torch.device('meta'):
            state.model_on_meta = _build_model_structure(
                model_provider_func, model_type, args
            )
        state.timing.stage2['model_meta_device'] = time.perf_counter() - start

    # 7. Build data iterators (needs distributed context)
    start = time.perf_counter()
    if state.train_iterator is None:  # Not built in Stage 1
        from megatron.training.training import build_train_valid_test_data_iterators
        state.train_iterator, state.valid_iterator, state.test_iterator = \
            build_train_valid_test_data_iterators(None)  # Uses mock or args
    torch.cuda.synchronize()
    state.timing.stage2['data_iterators'] = time.perf_counter() - start

    return state


def _initialize_distributed_backend(args):
    """Initialize torch.distributed without model parallel groups."""
    import torch.distributed as dist

    device_count = torch.cuda.device_count()
    if args.local_rank is not None:
        torch.cuda.set_device(args.local_rank % device_count)

    if not dist.is_initialized():
        dist.init_process_group(
            backend=args.distributed_backend,
            world_size=args.world_size,
            rank=args.rank,
        )


def _build_model_structure(model_provider_func, model_type, args):
    """Build model structure without GPU memory allocation."""
    from megatron.core import mpu

    if mpu.get_pipeline_model_parallel_world_size() > 1 and \
       args.virtual_pipeline_model_parallel_size is not None:
        model = []
        for i in range(args.virtual_pipeline_model_parallel_size):
            mpu.set_virtual_pipeline_model_parallel_rank(i)
            this_model = model_provider_func(
                pre_process=mpu.is_pipeline_first_stage(),
                post_process=mpu.is_pipeline_last_stage()
            )
            this_model.model_type = model_type
            model.append(this_model)
    else:
        model = model_provider_func(
            pre_process=mpu.is_pipeline_first_stage(),
            post_process=mpu.is_pipeline_last_stage()
        )
        model.model_type = model_type

    return [model] if not isinstance(model, list) else model
```

#### 5.3.4 Stage 3: Model Memory Allocation

```python
def stage3_model_memory(
    state: StagedInitState,
    model_provider_func=None,
    model_type=None,
) -> StagedInitState:
    """
    Stage 3: Allocate GPU memory for model and optimizer.

    This is the actual migration overhead - keep it minimal!
    """
    args = state.args

    # 1. Build or materialize model on GPU
    start = time.perf_counter()
    if state.model_on_meta is not None:
        # Materialize from meta device
        state.model = _materialize_from_meta(state.model_on_meta, args)
    else:
        # Build directly on GPU
        state.model = _build_model_on_gpu(model_provider_func, model_type, args)
    torch.cuda.synchronize()
    state.timing.stage3['model_gpu_allocation'] = time.perf_counter() - start

    # 2. FP16/BF16 conversion
    start = time.perf_counter()
    if args.fp16 or args.bf16:
        from megatron.core.transformer.module import Float16Module
        from megatron.training.training import get_model_config
        config = get_model_config(state.model[0])
        state.model = [Float16Module(config, m) for m in state.model]
    torch.cuda.synchronize()
    state.timing.stage3['fp16_conversion'] = time.perf_counter() - start

    # 3. DDP/FSDP wrapper
    start = time.perf_counter()
    state.model = _wrap_with_ddp(state.model, args)
    torch.cuda.synchronize()
    state.timing.stage3['ddp_wrapper'] = time.perf_counter() - start

    # 4. Create optimizer
    start = time.perf_counter()
    state.optimizer = _create_optimizer(state.model, args)
    torch.cuda.synchronize()
    state.timing.stage3['optimizer_creation'] = time.perf_counter() - start

    # 5. Create LR scheduler
    start = time.perf_counter()
    state.opt_param_scheduler = _create_scheduler(state.optimizer, args)
    state.timing.stage3['scheduler_creation'] = time.perf_counter() - start

    # 6. Load checkpoint to GPU
    start = time.perf_counter()
    if state.checkpoint_state is not None:
        _load_checkpoint_to_gpu(
            state.model,
            state.optimizer,
            state.opt_param_scheduler,
            state.checkpoint_state
        )
    torch.cuda.synchronize()
    state.timing.stage3['checkpoint_to_gpu'] = time.perf_counter() - start

    return state


def _materialize_from_meta(model_on_meta: List, args) -> List:
    """Materialize model from meta device to GPU."""
    model = []
    for m in model_on_meta:
        # Create new model with same structure but real tensors
        m_gpu = m.to_empty(device=f'cuda:{torch.cuda.current_device()}')
        # Initialize parameters
        m_gpu.apply(lambda module: module.reset_parameters()
                    if hasattr(module, 'reset_parameters') else None)
        model.append(m_gpu)
    return model


def _build_model_on_gpu(model_provider_func, model_type, args) -> List:
    """Build model directly on GPU."""
    from megatron.training.training import get_model
    return get_model(model_provider_func, model_type, wrap_with_ddp=False)


def _wrap_with_ddp(model: List, args) -> List:
    """Wrap model with DDP/FSDP."""
    from megatron.core.distributed import DistributedDataParallel as DDP
    from megatron.core.distributed import DistributedDataParallelConfig
    from megatron.training.training import get_model_config
    from megatron.core import mpu
    import dataclasses

    config = get_model_config(model[0])

    kwargs = {}
    for f in dataclasses.fields(DistributedDataParallelConfig):
        if hasattr(args, f.name):
            kwargs[f.name] = getattr(args, f.name)

    ddp_config = DistributedDataParallelConfig(**kwargs)

    model = [
        DDP(config=config, ddp_config=ddp_config, module=m,
            disable_bucketing=(i > 0))
        for i, m in enumerate(model)
    ]

    if args.data_parallel_random_init:
        for m in model:
            m.broadcast_params()

    return model


def _create_optimizer(model: List, args):
    """Create optimizer with GPU state tensors."""
    from megatron.core.optimizer import get_megatron_optimizer, OptimizerConfig

    config = OptimizerConfig(
        optimizer=args.optimizer,
        lr=args.lr,
        weight_decay=args.weight_decay,
        adam_beta1=args.adam_beta1,
        adam_beta2=args.adam_beta2,
        adam_eps=args.adam_eps,
        use_distributed_optimizer=args.use_distributed_optimizer,
        bf16=args.bf16,
        fp16=args.fp16,
    )

    return get_megatron_optimizer(config, model)


def _create_scheduler(optimizer, args):
    """Create learning rate scheduler."""
    from megatron.training.training import get_optimizer_param_scheduler
    return get_optimizer_param_scheduler(optimizer)


def _load_checkpoint_to_gpu(model, optimizer, scheduler, state_dict):
    """Load checkpoint state from CPU to GPU."""
    # Load model state
    for i, m in enumerate(model):
        key = f'model{i}' if i > 0 else 'model'
        if key in state_dict:
            m.load_state_dict(state_dict[key])

    # Load optimizer state
    if 'optimizer' in state_dict and optimizer is not None:
        optimizer.load_state_dict(state_dict['optimizer'])

    # Load scheduler state
    if 'opt_param_scheduler' in state_dict and scheduler is not None:
        scheduler.load_state_dict(state_dict['opt_param_scheduler'])
```

#### 5.3.5 Main Entry Point

```python
def staged_pretrain(
    train_valid_test_dataset_provider,
    model_provider,
    model_type,
    forward_step_func,
    extra_args_provider=None,
    args_defaults={},
):
    """
    Main entry point for three-stage initialization.

    Usage:
        staged_pretrain(
            train_valid_test_dataset_provider,
            model_provider,
            ModelType.encoder_or_decoder,
            forward_step,
            args_defaults={'tokenizer_type': 'GPT2BPETokenizer'}
        )
    """
    # Stage 1: CPU preparation (overlappable)
    state = stage1_cpu_preparation(
        extra_args_provider=extra_args_provider,
        args_defaults=args_defaults,
        train_valid_test_dataset_provider=train_valid_test_dataset_provider,
    )

    # Stage 2: NCCL + JIT (no model memory)
    state = stage2_nccl_and_jit(
        state,
        model_provider_func=model_provider,
        model_type=model_type,
    )

    # Stage 3: Model memory (migration overhead)
    state = stage3_model_memory(
        state,
        model_provider_func=model_provider,
        model_type=model_type,
    )

    # Print timing report
    state.timing.report(rank=0)

    # Continue with training loop
    from megatron.training.training import train
    train(
        forward_step_func,
        state.model,
        state.optimizer,
        state.opt_param_scheduler,
        state.train_iterator,
        state.valid_iterator,
        state.test_iterator,
        None,  # process_non_loss_data_func
        None,  # config
        None,  # checkpointing_context
        None,  # non_loss_data_func
    )
```

### 5.4 CLI Arguments

```python
# Add to megatron/training/arguments.py

group.add_argument('--staged-init', action='store_true',
                   help='Use three-stage initialization for fast migration')
group.add_argument('--staged-init-meta-device', action='store_true',
                   help='Build model on meta device in Stage 2')
group.add_argument('--staged-init-profile', action='store_true',
                   help='Print detailed timing report')
```

### 5.5 Integration Example

```python
# In pretrain_gpt.py

if __name__ == "__main__":
    args = get_args()

    if args.staged_init:
        from megatron.training.staged_init import staged_pretrain
        staged_pretrain(
            train_valid_test_dataset_provider,
            model_provider,
            ModelType.encoder_or_decoder,
            forward_step,
            args_defaults={'tokenizer_type': 'GPT2BPETokenizer'}
        )
    else:
        pretrain(
            train_valid_test_dataset_provider,
            model_provider,
            ModelType.encoder_or_decoder,
            forward_step,
            args_defaults={'tokenizer_type': 'GPT2BPETokenizer'}
        )
```

---

## 6. Expected Results

### 6.1 Timing Comparison

| Stage | Standard Init | Three-Stage Init | Notes |
|-------|--------------|------------------|-------|
| CPU prep | 0s (blocked) | ~0.5s (overlapped) | Tokenizer, args |
| NCCL groups | ~3.3s (blocked) | ~3.3s (no model mem) | Can run early |
| JIT warmup | ~2.8s (blocked) | ~2.8s (no model mem) | Can run early |
| Model+Optimizer | ~0.4s (blocked) | ~0.4s (**blocked**) | Migration overhead |
| **Total blocked** | **~6.8s** | **~0.4s** | **~94% reduction** |

### 6.2 Memory Timeline

```
Standard Init:
  GPU Memory: [====== Model ======][= Optim =][DDP]  ← All at once

Three-Stage Init:
  Stage 2:    [NCCL buffers (small)][JIT temp (freed)]
  Stage 3:    ................................. [Model][Optim][DDP]
                                                  ↑
                                          Only here we allocate
```

---

## 7. Testing Plan

1. **Correctness**: Compare model outputs (standard vs staged)
2. **Timing**: Profile each stage with NCCL_DEBUG=INFO
3. **Memory**: Verify Stage 2 doesn't allocate model memory
4. **Scale**: Test with TP=8, PP=4, DP=16 configurations

---

## 8. References

- **TrainMover** (NSDI'25): https://arxiv.org/abs/2412.12636
- **MegaScale** (NSDI'24): https://arxiv.org/abs/2402.15627
- Megatron-LM: `megatron/core/parallel_state.py`, `megatron/training/training.py`
