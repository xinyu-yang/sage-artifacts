# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

"""Three-Stage Initialization for Fast Migration.

This module implements a three-stage initialization approach to reduce job migration
overhead in Megatron-LM from ~90% to ~5-10% of total initialization time.

Key Insight:
    NCCL group initialization (~48%) and JIT warmup (~40%) do NOT require model
    parameters. They can run before model memory allocation.

Stages:
    Stage 1 (CPU-only): ~10-15% - Argument parsing, tokenizer, checkpoint to CPU
    Stage 2 (NCCL+JIT): ~85% - NCCL groups, JIT warmup, NO model memory
    Stage 3 (Model):    ~5-10% - Model allocation, optimizer, checkpoint to GPU

References:
    - TrainMover (NSDI'25): https://arxiv.org/abs/2412.12636
    - MegaScale (NSDI'24): https://arxiv.org/abs/2402.15627
"""

import dataclasses
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.distributed

from megatron.core import mpu, tensor_parallel
from megatron.core.distributed import DistributedDataParallel as DDP
from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.enums import ModelType
from megatron.core.fp8_utils import correct_amax_history_if_needed
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.rerun_state_machine import (
    RerunDiagnostic,
    RerunErrorInjector,
    RerunMode,
    initialize_rerun_state_machine,
)
from megatron.core.transformer.module import Float16Module
from megatron.core.utils import get_model_config

logger = logging.getLogger(__name__)


# =============================================================================
# Logging Utilities
# =============================================================================


def _get_timestamp() -> str:
    """Get current timestamp string."""
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def _log_step_start(step_name: str, rank: int = 0) -> None:
    """Log the start of an initialization step."""
    if torch.distributed.is_initialized():
        if torch.distributed.get_rank() != rank:
            return
    print(f"[{_get_timestamp()}] > Starting: {step_name}", flush=True)


def _log_step_end(step_name: str, elapsed: float, rank: int = 0) -> None:
    """Log the completion of an initialization step with timing."""
    if torch.distributed.is_initialized():
        if torch.distributed.get_rank() != rank:
            return
    print(f"[{_get_timestamp()}] > Completed: {step_name} ({elapsed:.3f}s)", flush=True)


def _log_gpu_memory(prefix: str = "", rank: int = 0) -> None:
    """Log current GPU memory usage."""
    if not torch.cuda.is_available():
        return
    if torch.distributed.is_initialized() and torch.distributed.get_rank() != rank:
        return

    allocated = torch.cuda.memory_allocated() / 1024**3
    reserved = torch.cuda.memory_reserved() / 1024**3
    print(f"[{_get_timestamp()}] {prefix}GPU Memory: allocated={allocated:.2f}GB, reserved={reserved:.2f}GB", flush=True)


def _log_stage_header(stage_num: int, stage_name: str, rank: int = 0) -> None:
    """Log stage header with timestamp."""
    if torch.distributed.is_initialized():
        if torch.distributed.get_rank() != rank:
            return
    print(f"\n[{_get_timestamp()}] " + "=" * 60, flush=True)
    print(f"[{_get_timestamp()}] STAGE {stage_num}: {stage_name}", flush=True)
    print(f"[{_get_timestamp()}] " + "=" * 60, flush=True)


def _log_stage_complete(stage_num: int, stage_name: str, elapsed: float, rank: int = 0) -> None:
    """Log stage completion with timing."""
    if torch.distributed.is_initialized():
        if torch.distributed.get_rank() != rank:
            return
    print(f"[{_get_timestamp()}] " + "-" * 60, flush=True)
    print(f"[{_get_timestamp()}] STAGE {stage_num} COMPLETE: {stage_name} - Total: {elapsed:.3f}s", flush=True)
    print(f"[{_get_timestamp()}] " + "-" * 60 + "\n", flush=True)


# =============================================================================
# Data Structures
# =============================================================================


@dataclass
class StagedInitTiming:
    """Timing data for each initialization stage."""

    stage1: Dict[str, float] = field(default_factory=dict)
    stage2: Dict[str, float] = field(default_factory=dict)
    stage3: Dict[str, float] = field(default_factory=dict)

    def total(self, stage: int) -> float:
        """Get total time for a stage."""
        stages = {1: self.stage1, 2: self.stage2, 3: self.stage3}
        return sum(stages[stage].values())

    def grand_total(self) -> float:
        """Get total time across all stages."""
        return self.total(1) + self.total(2) + self.total(3)

    def report(self, rank: int = 0) -> None:
        """Print detailed timing report on specified rank."""
        if torch.distributed.is_initialized() and torch.distributed.get_rank() != rank:
            return

        print("\n" + "=" * 70)
        print("STAGED INITIALIZATION TIMING REPORT")
        print("=" * 70)

        stage_data = [
            (1, "Stage 1 (CPU Preparation)", self.stage1),
            (2, "Stage 2 (NCCL + JIT Warmup)", self.stage2),
            (3, "Stage 3 (Model Memory)", self.stage3),
        ]

        for stage_num, name, timings in stage_data:
            print(f"\n{name}:")
            for k, v in timings.items():
                print(f"  {k:45s}: {v:8.3f}s")
            print(f"  {'SUBTOTAL':45s}: {self.total(stage_num):8.3f}s")

        print("\n" + "-" * 70)
        print(f"{'GRAND TOTAL':47s}: {self.grand_total():8.3f}s")

        # Show percentage breakdown
        total = self.grand_total()
        if total > 0:
            print("\nPercentage Breakdown:")
            for stage_num, name, _ in stage_data:
                pct = 100.0 * self.total(stage_num) / total
                print(f"  {name:45s}: {pct:5.1f}%")
        print("=" * 70 + "\n")


@dataclass
class StagedInitState:
    """State passed between initialization stages."""

    # Stage 1 outputs
    args: Any = None
    checkpoint_state: Optional[Dict] = None

    # Stage 2 outputs (model structure without GPU memory)
    model_on_meta: Optional[List] = None

    # Stage 3 outputs
    model: Optional[List] = None
    optimizer: Any = None
    opt_param_scheduler: Any = None

    # Data iterators (built after Stage 2)
    train_data_iterator: Any = None
    valid_data_iterator: Any = None
    test_data_iterator: Any = None

    # Context for checkpointing
    checkpointing_context: Optional[Dict] = None

    # Timing information
    timing: StagedInitTiming = field(default_factory=StagedInitTiming)

    # Callbacks
    get_embedding_ranks: Optional[Callable] = None
    get_position_embedding_ranks: Optional[Callable] = None


# =============================================================================
# Stage 1: CPU-Only Preparation
# =============================================================================


def stage1_cpu_preparation(
    extra_args_provider: Optional[Callable] = None,
    args_defaults: Optional[Dict] = None,
) -> StagedInitState:
    """
    Stage 1: CPU-only operations that can overlap with previous job.

    This stage does NOT require distributed initialization or GPU.

    Operations:
        1. Parse command-line arguments
        2. Validate arguments
        3. Load checkpoint metadata to CPU (if checkpoint exists)

    Args:
        extra_args_provider: Function to add custom arguments to parser.
        args_defaults: Dictionary of default argument values.

    Returns:
        StagedInitState with parsed arguments and optional checkpoint state.
    """
    if args_defaults is None:
        args_defaults = {}

    state = StagedInitState()
    stage_start = time.perf_counter()

    # 1. Parse arguments
    _log_step_start("Argument parsing")
    start = time.perf_counter()
    from megatron.training.arguments import parse_args, validate_args

    args = parse_args(extra_args_provider, ignore_unknown_args=False)

    # Apply defaults
    for key, value in args_defaults.items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)

    elapsed = time.perf_counter() - start
    state.timing.stage1["argument_parsing"] = elapsed
    _log_step_end("Argument parsing", elapsed)

    # 2. Handle checkpoint args loading (CPU operation)
    _log_step_start("Checkpoint args loading")
    start = time.perf_counter()
    if args.use_checkpoint_args or args_defaults.get("use_checkpoint_args", False):
        if args.load is not None:
            from megatron.training.checkpointing import load_args_from_checkpoint

            load_args_from_checkpoint(args)
    elapsed = time.perf_counter() - start
    state.timing.stage1["checkpoint_args_load"] = elapsed
    _log_step_end("Checkpoint args loading", elapsed)

    # 3. Validate arguments
    _log_step_start("Argument validation")
    start = time.perf_counter()
    if args.yaml_cfg is not None:
        from megatron.training.yaml_arguments import validate_yaml

        args = validate_yaml(args, args_defaults)
    else:
        validate_args(args, args_defaults)
    elapsed = time.perf_counter() - start
    state.timing.stage1["argument_validation"] = elapsed
    _log_step_end("Argument validation", elapsed)

    # 4. Optionally pre-load checkpoint to CPU (for faster Stage 3)
    if args.load and getattr(args, "staged_init_preload_checkpoint", False):
        _log_step_start("Checkpoint preload to CPU")
        start = time.perf_counter()
        state.checkpoint_state = _preload_checkpoint_to_cpu(args)
        elapsed = time.perf_counter() - start
        state.timing.stage1["checkpoint_preload_cpu"] = elapsed
        _log_step_end("Checkpoint preload to CPU", elapsed)

    state.args = args

    # Print stage 1 completion
    _log_stage_complete(1, "CPU Preparation", time.perf_counter() - stage_start)

    return state


def _preload_checkpoint_to_cpu(args) -> Optional[Dict]:
    """Pre-load checkpoint to CPU memory for faster GPU loading later.

    Note: This is a simplified version. Full checkpoint loading is complex
    and depends on checkpoint format (torch, torch_dist, torch_dcp).
    """
    from megatron.training.checkpointing import get_checkpoint_name

    try:
        # Get checkpoint path
        checkpoint_name = get_checkpoint_name(args.load)
        if checkpoint_name is None or not os.path.exists(checkpoint_name):
            return None

        # Load to CPU
        print(f"> Pre-loading checkpoint to CPU: {checkpoint_name}")
        state_dict = torch.load(checkpoint_name, map_location="cpu", weights_only=False)
        return state_dict
    except Exception as e:
        logger.warning(f"Failed to pre-load checkpoint to CPU: {e}")
        return None


# =============================================================================
# Stage 2: NCCL + JIT Warmup (No Model Memory)
# =============================================================================


def stage2_nccl_and_jit(
    state: StagedInitState,
    model_provider_func: Optional[Callable] = None,
    model_type: ModelType = ModelType.encoder_or_decoder,
    get_embedding_ranks: Optional[Callable] = None,
    get_position_embedding_ranks: Optional[Callable] = None,
) -> StagedInitState:
    """
    Stage 2: NCCL initialization and JIT warmup.

    Uses GPU for NCCL and JIT but does NOT allocate model parameter memory.
    This is the bulk of initialization time (~85%) but doesn't block migration.

    Operations:
        1. Initialize torch.distributed
        2. Initialize model parallel groups (NCCL - ~48% of total init)
        3. Set random seeds
        4. Compile fused kernels
        5. JIT warmup with dummy tensors (~40% of total init)
        6. Optionally build model structure on meta device

    Args:
        state: State from Stage 1.
        model_provider_func: Function to build model.
        model_type: Type of model (encoder, decoder, or both).
        get_embedding_ranks: Custom function for embedding ranks.
        get_position_embedding_ranks: Custom function for position embedding ranks.

    Returns:
        Updated StagedInitState.
    """
    args = state.args
    state.get_embedding_ranks = get_embedding_ranks
    state.get_position_embedding_ranks = get_position_embedding_ranks
    stage_start = time.perf_counter()

    # Ensure CUDA is available
    assert torch.cuda.is_available(), "Stage 2 requires CUDA"

    # 1. Set global variables (tokenizer, timers, etc.)
    _log_step_start("Set global variables (tokenizer, timers)")
    start = time.perf_counter()
    from megatron.training.global_vars import set_global_variables

    set_global_variables(args, build_tokenizer=True)
    elapsed = time.perf_counter() - start
    state.timing.stage2["set_global_variables"] = elapsed
    _log_step_end("Set global variables", elapsed)

    # 2. Setup logging
    start = time.perf_counter()
    from megatron.training.initialize import setup_logging

    setup_logging()
    state.timing.stage2["setup_logging"] = time.perf_counter() - start

    # 3. Initialize rerun state machine
    start = time.perf_counter()
    _initialize_rerun_state(args)
    state.timing.stage2["rerun_state_init"] = time.perf_counter() - start

    # 4. Initialize torch.distributed
    _log_step_start("torch.distributed initialization")
    start = time.perf_counter()
    _initialize_torch_distributed(args)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    state.timing.stage2["torch_distributed_init"] = elapsed
    _log_step_end("torch.distributed initialization", elapsed)

    # 5. Initialize model parallel groups (NCCL - the big one!)
    _log_step_start("NCCL model parallel groups (23+ communicators)")
    start = time.perf_counter()
    _initialize_model_parallel(args, get_embedding_ranks, get_position_embedding_ranks)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    state.timing.stage2["model_parallel_init"] = elapsed
    _log_step_end("NCCL model parallel groups", elapsed)
    _log_gpu_memory("After NCCL init: ")

    # 6. Set random seeds
    start = time.perf_counter()
    _set_random_seeds(args)
    state.timing.stage2["random_seed_setup"] = time.perf_counter() - start

    # 7. Setup MoE aux loss scale
    start = time.perf_counter()
    if args.num_experts is not None:
        from megatron.core.transformer.moe.router import MoEAuxLossAutoScaler

        MoEAuxLossAutoScaler.set_loss_scale(torch.ones(1, device=torch.cuda.current_device()))
    state.timing.stage2["moe_setup"] = time.perf_counter() - start

    # 8. Initialize autoresume
    start = time.perf_counter()
    from megatron.training.initialize import _init_autoresume

    _init_autoresume()
    state.timing.stage2["autoresume_init"] = time.perf_counter() - start

    # 9. Compile dependencies (fused kernels)
    _log_step_start("Compile fused kernels")
    start = time.perf_counter()
    from megatron.training.initialize import _compile_dependencies

    _compile_dependencies()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    state.timing.stage2["compile_dependencies"] = elapsed
    _log_step_end("Compile fused kernels", elapsed)

    # 10. Initialize TP communicators (if needed)
    start = time.perf_counter()
    if args.tp_comm_overlap:
        _log_step_start("TP communicators initialization")
        from megatron.training.initialize import _initialize_tp_communicators

        _initialize_tp_communicators()
        _log_step_end("TP communicators initialization", time.perf_counter() - start)
    state.timing.stage2["tp_communicators"] = time.perf_counter() - start

    # 11. JIT warmup with dummy tensors (NOT model params!)
    _log_step_start("JIT warmup (dummy tensors, no model memory)")
    start = time.perf_counter()
    from megatron.training.initialize import set_jit_fusion_options

    set_jit_fusion_options()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    state.timing.stage2["jit_warmup"] = elapsed
    _log_step_end("JIT warmup", elapsed)
    _log_gpu_memory("After JIT warmup: ")

    # 12. Optionally build model on meta device (no GPU memory)
    if model_provider_func and getattr(args, "staged_init_meta_device", False):
        _log_step_start("Build model on meta device (no GPU memory)")
        start = time.perf_counter()
        with torch.device("meta"):
            state.model_on_meta = _build_model_structure(
                model_provider_func, model_type, args
            )
        elapsed = time.perf_counter() - start
        state.timing.stage2["model_meta_device"] = elapsed
        _log_step_end("Build model on meta device", elapsed)

    # 13. Setup checkpointing context
    start = time.perf_counter()
    state.checkpointing_context = _setup_checkpointing_context(args)
    state.timing.stage2["checkpointing_context"] = time.perf_counter() - start

    # Print stage 2 completion
    _log_stage_complete(2, "NCCL + JIT Warmup", time.perf_counter() - stage_start)

    return state


def _initialize_rerun_state(args) -> None:
    """Initialize rerun state machine for RNG tracking."""

    def state_save_func():
        return {"rng_tracker_states": tensor_parallel.get_cuda_rng_tracker().get_states()}

    def state_restore_func(state_dict):
        if state_dict["rng_tracker_states"]:
            tensor_parallel.get_cuda_rng_tracker().set_states(state_dict["rng_tracker_states"])

    initialize_rerun_state_machine(
        state_save_func=state_save_func,
        state_restore_func=state_restore_func,
        mode=RerunMode(args.rerun_mode),
        error_injector=RerunErrorInjector(
            error_injection_rate=args.error_injection_rate,
            error_injection_type=RerunDiagnostic(args.error_injection_type),
        ),
        result_rejected_tracker_filename=args.result_rejected_tracker_filename,
    )


def _initialize_torch_distributed(args) -> None:
    """Initialize torch.distributed without model parallel groups."""
    device_count = torch.cuda.device_count()

    if torch.distributed.is_initialized():
        if args.rank == 0:
            print(
                "torch distributed is already initialized, skipping initialization ...",
                flush=True,
            )
        args.rank = torch.distributed.get_rank()
        args.world_size = torch.distributed.get_world_size()
    else:
        if args.rank == 0:
            print("> initializing torch distributed ...", flush=True)

        # Set CUDA device
        if device_count > 0:
            torch.cuda.set_device(args.local_rank)

        # Set to non-default stream for cudagraph capturing
        if getattr(args, "external_cuda_graph", False):
            torch.cuda.set_stream(torch.cuda.Stream())

        # Initialize process group
        torch.distributed.init_process_group(
            backend=args.distributed_backend,
            world_size=args.world_size,
            rank=args.rank,
            timeout=timedelta(minutes=args.distributed_timeout_minutes),
        )


def _initialize_model_parallel(
    args, get_embedding_ranks=None, get_position_embedding_ranks=None
) -> None:
    """Initialize model parallel groups (NCCL communicators)."""
    device_count = torch.cuda.device_count()

    if device_count > 0:
        if mpu.model_parallel_is_initialized():
            print("model parallel is already initialized")
        else:
            mpu.initialize_model_parallel(
                args.tensor_model_parallel_size,
                args.pipeline_model_parallel_size,
                args.virtual_pipeline_model_parallel_size,
                args.pipeline_model_parallel_split_rank,
                pipeline_model_parallel_comm_backend=getattr(
                    args, "pipeline_model_parallel_comm_backend", None
                ),
                context_parallel_size=args.context_parallel_size,
                hierarchical_context_parallel_sizes=getattr(
                    args, "hierarchical_context_parallel_sizes", None
                ),
                expert_model_parallel_size=args.expert_model_parallel_size,
                num_distributed_optimizer_instances=getattr(
                    args, "num_distributed_optimizer_instances", 1
                ),
                expert_tensor_parallel_size=getattr(args, "expert_tensor_parallel_size", None),
                distributed_timeout_minutes=args.distributed_timeout_minutes,
                nccl_communicator_config_path=getattr(
                    args, "nccl_communicator_config_path", None
                ),
                order="tp-cp-ep-dp-pp"
                if not getattr(args, "use_tp_pp_dp_mapping", False)
                else "tp-cp-ep-pp-dp",
                encoder_tensor_model_parallel_size=getattr(
                    args, "encoder_tensor_model_parallel_size", 0
                ),
                encoder_pipeline_model_parallel_size=getattr(
                    args, "encoder_pipeline_model_parallel_size", 0
                ),
                get_embedding_ranks=get_embedding_ranks,
                get_position_embedding_ranks=get_position_embedding_ranks,
                create_gloo_process_groups=getattr(args, "enable_gloo_process_groups", False),
            )

            if args.rank == 0:
                print(
                    f"> initialized tensor model parallel with size "
                    f"{mpu.get_tensor_model_parallel_world_size()}"
                )
                print(
                    f"> initialized pipeline model parallel with size "
                    f"{mpu.get_pipeline_model_parallel_world_size()}"
                )


def _set_random_seeds(args) -> None:
    """Set random seeds for reproducibility."""
    if args.rank == 0:
        print(f"> setting random seeds to {args.seed} ...")

    from megatron.training.initialize import _set_random_seed

    _set_random_seed(
        args.seed,
        args.data_parallel_random_init,
        getattr(args, "te_rng_tracker", False),
        getattr(args, "inference_rng_tracker", False),
        use_cudagraphable_rng=getattr(args, "enable_cuda_graph", False),
    )


def _build_model_structure(
    model_provider_func: Callable, model_type: ModelType, args
) -> List:
    """Build model structure without GPU memory allocation (meta device)."""
    if (
        mpu.get_pipeline_model_parallel_world_size() > 1
        and args.virtual_pipeline_model_parallel_size is not None
    ):
        model = []
        for i in range(args.virtual_pipeline_model_parallel_size):
            mpu.set_virtual_pipeline_model_parallel_rank(i)
            pre_process = mpu.is_pipeline_first_stage()
            post_process = mpu.is_pipeline_last_stage()
            this_model = model_provider_func(
                pre_process=pre_process, post_process=post_process
            )
            this_model.model_type = model_type
            model.append(this_model)
    else:
        pre_process = mpu.is_pipeline_first_stage()
        post_process = mpu.is_pipeline_last_stage()
        model = model_provider_func(pre_process=pre_process, post_process=post_process)
        model.model_type = model_type

    if not isinstance(model, list):
        model = [model]

    return model


def _setup_checkpointing_context(args) -> Dict:
    """Setup checkpointing context for local checkpoint manager."""
    if getattr(args, "non_persistent_ckpt_type", None) == "local":
        try:
            from nvidia_resiliency_ext.checkpointing.local.ckpt_managers.local_manager import (
                LocalCheckpointManager,
            )
            from nvidia_resiliency_ext.checkpointing.local.replication.strategies import (
                CliqueReplicationStrategy,
            )
        except ModuleNotFoundError:
            raise RuntimeError(
                "The 'nvidia_resiliency_ext' module is required for local "
                "checkpointing but was not found."
            )

        repl_strategy = None
        if getattr(args, "replication", False):
            repl_strategy = CliqueReplicationStrategy.from_replication_params(
                args.replication_jump, args.replication_factor
            )

        return {
            "local_checkpoint_manager": LocalCheckpointManager(
                args.non_persistent_local_ckpt_dir, repl_strategy=repl_strategy
            )
        }

    return {}


# =============================================================================
# Stage 3: Model Memory Allocation
# =============================================================================


def stage3_model_memory(
    state: StagedInitState,
    model_provider_func: Callable,
    model_type: ModelType = ModelType.encoder_or_decoder,
) -> StagedInitState:
    """
    Stage 3: Allocate GPU memory for model and optimizer.

    This is the actual migration overhead - keep it minimal!

    Operations:
        1. Build or materialize model on GPU
        2. FP16/BF16 conversion
        3. DDP/FSDP wrapper initialization
        4. Optimizer state tensor allocation
        5. Learning rate scheduler creation
        6. Load checkpoint state to GPU

    Args:
        state: State from Stage 2.
        model_provider_func: Function to build model.
        model_type: Type of model.

    Returns:
        Updated StagedInitState with model, optimizer, and scheduler.
    """
    args = state.args
    from megatron.training.global_vars import get_timers

    timers = get_timers()
    stage_start = time.perf_counter()

    _log_gpu_memory("Before Stage 3: ")

    # 1. Build model on GPU
    _log_step_start("Build/materialize model on GPU")
    start = time.perf_counter()
    if state.model_on_meta is not None:
        # Materialize from meta device
        state.model = _materialize_from_meta(state.model_on_meta, args)
    else:
        # Build directly on GPU using standard path
        from megatron.training.training import get_model

        state.model = get_model(model_provider_func, model_type, wrap_with_ddp=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    state.timing.stage3["model_build"] = elapsed
    _log_step_end("Build/materialize model on GPU", elapsed)
    _log_gpu_memory("After model build: ")

    # 2. Create optimizer
    _log_step_start("Create optimizer (allocates momentum/variance)")
    start = time.perf_counter()
    state.optimizer = _create_optimizer(state.model, args, timers)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    state.timing.stage3["optimizer_creation"] = elapsed
    _log_step_end("Create optimizer", elapsed)
    _log_gpu_memory("After optimizer creation: ")

    # 3. Create learning rate scheduler
    _log_step_start("Create learning rate scheduler")
    start = time.perf_counter()
    from megatron.training.training import get_optimizer_param_scheduler

    state.opt_param_scheduler = get_optimizer_param_scheduler(state.optimizer)
    elapsed = time.perf_counter() - start
    state.timing.stage3["scheduler_creation"] = elapsed
    _log_step_end("Create learning rate scheduler", elapsed)

    # 4. Load checkpoint (if exists)
    if args.load is not None or getattr(args, "pretrained_checkpoint", None) is not None:
        _log_step_start("Load checkpoint to GPU")
        start = time.perf_counter()
        _load_checkpoint(state)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        state.timing.stage3["checkpoint_load"] = elapsed
        _log_step_end("Load checkpoint to GPU", elapsed)
    else:
        args.iteration = 0
        args.num_floating_point_operations_so_far = 0

    _log_gpu_memory("After Stage 3 complete: ")

    # Print stage 3 completion
    _log_stage_complete(3, "Model Memory Allocation", time.perf_counter() - stage_start)

    return state


def _materialize_from_meta(model_on_meta: List, args) -> List:
    """Materialize model from meta device to GPU.

    This is a simplified version. For production use, consider using
    torch.nn.utils.parametrize or custom materialization logic.
    """
    model = []
    device = torch.cuda.current_device()

    for m in model_on_meta:
        # Create new model with same structure but real tensors
        m_gpu = m.to_empty(device=f"cuda:{device}")

        # Initialize parameters
        def _init_weights(module):
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()

        m_gpu.apply(_init_weights)
        model.append(m_gpu)

    # Set tensor model parallel attributes
    for model_module in model:
        for param in model_module.parameters():
            tensor_parallel.set_defaults_if_not_set_tensor_model_parallel_attributes(param)

    # FP16/BF16 conversion
    if args.fp16 or args.bf16:
        config = get_model_config(model[0])
        model = [Float16Module(config, model_module) for model_module in model]
        correct_amax_history_if_needed(model)

    # DDP wrapper
    model = _wrap_with_ddp(model, args)

    return model


def _wrap_with_ddp(model: List, args) -> List:
    """Wrap model with DDP/FSDP."""
    # Choose wrapper type
    if getattr(args, "use_torch_fsdp2", False):
        try:
            from megatron.core.distributed import TorchFullyShardedDataParallel as torch_FSDP

            DP = torch_FSDP
        except ImportError:
            raise RuntimeError("Torch FSDP2 requires torch>=2.4.0")
    elif getattr(args, "use_custom_fsdp", False):
        from megatron.core.distributed.custom_fsdp import (
            FullyShardedDataParallel as custom_FSDP,
        )

        DP = custom_FSDP
    else:
        DP = DDP

    config = get_model_config(model[0])

    # Build DDP config from args
    kwargs = {}
    for f in dataclasses.fields(DistributedDataParallelConfig):
        if hasattr(args, f.name):
            kwargs[f.name] = getattr(args, f.name)
    kwargs["grad_reduce_in_fp32"] = getattr(args, "accumulate_allreduce_grads_in_fp32", False)
    kwargs["check_for_nan_in_grad"] = getattr(args, "check_for_nan_in_loss_and_grad", False)
    kwargs["check_for_large_grads"] = getattr(args, "check_for_large_grads", False)

    # Handle bucket size
    num_parameters = sum(
        sum(p.nelement() for p in model_module.parameters()) for model_module in model
    )
    if getattr(args, "ddp_num_buckets", None) is not None:
        kwargs["bucket_size"] = num_parameters // args.ddp_num_buckets
    else:
        kwargs["bucket_size"] = getattr(args, "ddp_bucket_size", None)

    kwargs["pad_buckets_for_high_nccl_busbw"] = getattr(
        args, "ddp_pad_buckets_for_high_nccl_busbw", False
    )
    kwargs["average_in_collective"] = getattr(args, "ddp_average_in_collective", False)

    ddp_config = DistributedDataParallelConfig(**kwargs)

    # Set default bucket size if needed
    if not getattr(args, "use_torch_fsdp2", False):
        if ddp_config.bucket_size is None:
            ddp_config.bucket_size = max(
                40000000, 1000000 * mpu.get_data_parallel_world_size(with_context_parallel=True)
            )
        if not ddp_config.overlap_grad_reduce:
            ddp_config.bucket_size = None

    # Wrap each model chunk
    model = [
        DP(
            config=config,
            ddp_config=ddp_config,
            module=model_chunk,
            disable_bucketing=(model_chunk_idx > 0)
            or getattr(args, "overlap_param_gather_with_optimizer_step", False),
        )
        for model_chunk_idx, model_chunk in enumerate(model)
    ]

    # Broadcast params across DP ranks if needed
    if args.data_parallel_random_init:
        for model_module in model:
            model_module.broadcast_params()

    return model


def _create_optimizer(model: List, args, timers) -> Any:
    """Create optimizer with GPU state tensors."""
    kwargs = {}
    for f in dataclasses.fields(OptimizerConfig):
        if hasattr(args, f.name):
            kwargs[f.name] = getattr(args, f.name)

    config = OptimizerConfig(**kwargs)
    config.timers = timers

    return get_megatron_optimizer(
        config,
        model,
        no_weight_decay_cond=None,
        scale_lr_cond=None,
        lr_mult=1.0,
        use_gloo_process_groups=getattr(args, "enable_gloo_process_groups", False),
    )


def _load_checkpoint(state: StagedInitState) -> None:
    """Load checkpoint to model, optimizer, and scheduler."""
    args = state.args
    from megatron.training.checkpointing import load_checkpoint
    from megatron.training.global_vars import get_one_logger

    one_logger = get_one_logger()

    # Try to use FSDP2 specific loading if needed
    try:
        from megatron.core.distributed import TorchFullyShardedDataParallel as torch_FSDP

        HAVE_FSDP2 = True
    except ImportError:
        HAVE_FSDP2 = False

    skip_load = (
        HAVE_FSDP2
        and getattr(args, "use_torch_fsdp2", False)
        and getattr(args, "ckpt_format", None) == "torch_dist"
    )

    args.iteration, args.num_floating_point_operations_so_far = load_checkpoint(
        state.model,
        state.optimizer,
        state.opt_param_scheduler,
        checkpointing_context=state.checkpointing_context,
        skip_load_to_model_and_opt=skip_load,
    )


# =============================================================================
# Data Iterator Setup
# =============================================================================


def build_data_iterators(
    state: StagedInitState,
    train_valid_test_dataset_provider: Optional[Callable] = None,
) -> StagedInitState:
    """Build train/valid/test data iterators.

    This should be called after Stage 2 (needs distributed context).

    Args:
        state: Current initialization state.
        train_valid_test_dataset_provider: Function to provide datasets.

    Returns:
        Updated state with data iterators.
    """
    args = state.args
    from megatron.training.training import build_train_valid_test_data_iterators

    start = time.perf_counter()

    if args.virtual_pipeline_model_parallel_size is not None:
        state.train_data_iterator = []
        state.valid_data_iterator = []
        state.test_data_iterator = []

        for i in range(len(state.model) if state.model else args.virtual_pipeline_model_parallel_size):
            mpu.set_virtual_pipeline_model_parallel_rank(i)
            iterators = build_train_valid_test_data_iterators(train_valid_test_dataset_provider)
            state.train_data_iterator.append(iterators[0])
            state.valid_data_iterator.append(iterators[1])
            state.test_data_iterator.append(iterators[2])
    else:
        (
            state.train_data_iterator,
            state.valid_data_iterator,
            state.test_data_iterator,
        ) = build_train_valid_test_data_iterators(train_valid_test_dataset_provider)

    state.timing.stage2["data_iterators"] = time.perf_counter() - start

    return state


# =============================================================================
# Main Entry Point
# =============================================================================


def staged_pretrain(
    train_valid_test_dataset_provider: Callable,
    model_provider: Callable,
    model_type: ModelType,
    forward_step_func: Callable,
    process_non_loss_data_func: Optional[Callable] = None,
    extra_args_provider: Optional[Callable] = None,
    args_defaults: Optional[Dict] = None,
    get_embedding_ranks: Optional[Callable] = None,
    get_position_embedding_ranks: Optional[Callable] = None,
    non_loss_data_func: Optional[Callable] = None,
) -> None:
    """
    Main entry point for three-stage initialization.

    This function replaces `pretrain()` when using staged initialization.
    It provides the same interface but splits initialization into three
    distinct stages for migration optimization.

    Example:
        staged_pretrain(
            train_valid_test_dataset_provider,
            model_provider,
            ModelType.encoder_or_decoder,
            forward_step,
            args_defaults={'tokenizer_type': 'GPT2BPETokenizer'}
        )

    Args:
        train_valid_test_dataset_provider: Function to provide datasets.
        model_provider: Function to build model.
        model_type: Type of model (encoder, decoder, or both).
        forward_step_func: Function for forward pass.
        process_non_loss_data_func: Optional post-processing function.
        extra_args_provider: Function to add custom arguments.
        args_defaults: Dictionary of default argument values.
        get_embedding_ranks: Custom function for embedding ranks.
        get_position_embedding_ranks: Custom function for position embedding ranks.
        non_loss_data_func: Optional function for non-loss data evaluation.
    """
    if args_defaults is None:
        args_defaults = {}

    total_start = time.perf_counter()

    # =========================================================================
    # Stage 1: CPU Preparation
    # =========================================================================
    print("\n" + "=" * 70)
    print("STAGE 1: CPU PREPARATION")
    print("=" * 70)

    state = stage1_cpu_preparation(
        extra_args_provider=extra_args_provider,
        args_defaults=args_defaults,
    )

    # =========================================================================
    # Stage 2: NCCL + JIT Warmup
    # =========================================================================
    print("\n" + "=" * 70)
    print("STAGE 2: NCCL + JIT WARMUP")
    print("=" * 70)

    state = stage2_nccl_and_jit(
        state,
        model_provider_func=model_provider,
        model_type=model_type,
        get_embedding_ranks=get_embedding_ranks,
        get_position_embedding_ranks=get_position_embedding_ranks,
    )

    # Initialize iteration counter before building data iterators
    # (will be overwritten in Stage 3 if loading from checkpoint)
    args = state.args
    if not hasattr(args, 'iteration'):
        args.iteration = 0
    if not hasattr(args, 'num_floating_point_operations_so_far'):
        args.num_floating_point_operations_so_far = 0

    # Calculate train_iters from train_samples if needed
    from megatron.training.training import update_train_iters
    update_train_iters(args)

    # Build data iterators (after distributed is initialized)
    state = build_data_iterators(state, train_valid_test_dataset_provider)

    # =========================================================================
    # Stage 3: Model Memory Allocation
    # =========================================================================
    print("\n" + "=" * 70)
    print("STAGE 3: MODEL MEMORY ALLOCATION")
    print("=" * 70)

    state = stage3_model_memory(
        state,
        model_provider_func=model_provider,
        model_type=model_type,
    )

    # =========================================================================
    # Print Timing Report
    # =========================================================================
    state.timing.report(rank=0)

    total_time = time.perf_counter() - total_start
    if torch.distributed.get_rank() == 0:
        print(f"\n> Total staged initialization time: {total_time:.3f}s")
        print(
            f"> Migration overhead (Stage 3 only): {state.timing.total(3):.3f}s "
            f"({100.0 * state.timing.total(3) / total_time:.1f}%)"
        )

    # =========================================================================
    # Continue with Training Loop
    # =========================================================================
    args = state.args
    from megatron.training.global_vars import get_timers
    from megatron.training.training import train
    from megatron.training.utils import print_rank_0

    timers = get_timers()
    config = get_model_config(state.model[0])

    print_rank_0("done with setup ...")
    print_rank_0("training ...")

    if not args.skip_train:
        if args.do_train and args.train_iters > 0:
            iteration, num_floating_point_operations_so_far = train(
                forward_step_func,
                state.model,
                state.optimizer,
                state.opt_param_scheduler,
                state.train_data_iterator,
                state.valid_data_iterator,
                process_non_loss_data_func,
                config,
                state.checkpointing_context,
                non_loss_data_func,
            )
        else:
            iteration = args.iteration
    else:
        print_rank_0("skipping training (--skip-train is on) ...")
        iteration = args.iteration

    # Validation and test
    from megatron.training.training import evaluate_and_print_results

    if args.do_valid:
        prefix = f"iteration {iteration} on validation set"
        evaluate_and_print_results(
            prefix,
            forward_step_func,
            state.valid_data_iterator,
            state.model,
            iteration,
            process_non_loss_data_func,
            config,
            verbose=True,
            write_to_tensorboard=not args.skip_train,
            non_loss_data_func=non_loss_data_func,
        )

    if args.do_test:
        prefix = f"iteration {iteration} on test set"
        evaluate_and_print_results(
            prefix,
            forward_step_func,
            state.test_data_iterator,
            state.model,
            iteration,
            process_non_loss_data_func,
            config,
            verbose=True,
            write_to_tensorboard=not args.skip_train,
            non_loss_data_func=non_loss_data_func,
        )

    # Cleanup
    from megatron.training.global_vars import get_wandb_writer
    from megatron.training.async_utils import maybe_finalize_async_save

    wandb_writer = get_wandb_writer()
    if wandb_writer:
        wandb_writer.finish()

    maybe_finalize_async_save(blocking=True, terminate=True)


# =============================================================================
# Utility Functions for External Use
# =============================================================================


def get_staged_init_state() -> Optional[StagedInitState]:
    """Get the current staged initialization state (if available).

    This can be useful for debugging or monitoring.
    """
    # This would need to be stored in a global variable if needed
    return None


def print_gpu_memory_summary(prefix: str = "") -> None:
    """Print current GPU memory usage."""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        max_allocated = torch.cuda.max_memory_allocated() / 1024**3

        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        if rank == 0:
            print(f"{prefix}GPU Memory: allocated={allocated:.2f}GB, "
                  f"reserved={reserved:.2f}GB, max_allocated={max_allocated:.2f}GB")
