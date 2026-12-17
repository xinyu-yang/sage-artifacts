#!/usr/bin/env python3
"""
Test script for vLLM staged initialization.

This script verifies the staged initialization feature that enables
overlapped migration of vLLM serving instances. It runs inside a Docker
container launched by run.py.

Usage (via run.py):
    python run.py --app-id staged-init-test --gpus 0
"""

import time
import torch
import sys
import os
import logging
import json

# Force V0 engine (our modifications are for V0 LLMEngine)
os.environ["VLLM_USE_V1"] = "0"

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def preload_model_weights_to_cpu(model_name: str):
    """Pre-load model weights to CPU memory (simulates NFS→CPU transfer during Stage 1).

    This loads weights from NFS into page cache, simulating the overlapped
    NFS→CPU transfer that happens during migration while old job is running.
    """
    logger.info(f"Pre-loading model weights to CPU memory: {model_name}")

    from safetensors import safe_open
    from pathlib import Path
    from huggingface_hub import snapshot_download
    import gc

    t0 = time.perf_counter()

    # Get the model path (download if needed)
    model_path = Path(model_name)
    if not model_path.exists():
        # It's a HuggingFace model ID, get the cached path
        model_path = Path(snapshot_download(model_name))

    # Load all safetensor files to CPU (this reads from NFS into host memory/page cache)
    total_bytes = 0
    safetensor_files = list(model_path.glob("*.safetensors"))

    if not safetensor_files:
        # Fallback: try model.safetensors.index.json for sharded models
        index_file = model_path / "model.safetensors.index.json"
        if index_file.exists():
            import json
            with open(index_file) as f:
                index = json.load(f)
            weight_files = set(index["weight_map"].values())
            safetensor_files = [model_path / f for f in weight_files]

    logger.info(f"Found {len(safetensor_files)} safetensor files to pre-load")

    for sf_path in safetensor_files:
        if sf_path.exists():
            with safe_open(sf_path, framework="pt", device="cpu") as f:
                for key in f.keys():
                    tensor = f.get_tensor(key)
                    total_bytes += tensor.numel() * tensor.element_size()
                    del tensor
            logger.info(f"  Loaded {sf_path.name}")

    t1 = time.perf_counter()

    logger.info(f"Pre-loaded {total_bytes / 1e9:.2f} GB to CPU in {t1-t0:.2f}s")

    gc.collect()

    return t1 - t0


def test_stage1_only():
    """Test that Stage 1 initialization works correctly."""
    logger.info("=" * 60)
    logger.info("Test 1: Stage 1 Only Initialization")
    logger.info("=" * 60)

    from vllm.engine.llm_engine import LLMEngine
    from vllm.engine.arg_utils import EngineArgs

    # Use a small model for testing
    model_name = os.environ.get("MODEL_NAME", "facebook/opt-125m")
    logger.info(f"Using model: {model_name}")

    # Create config - limit max_model_len for large models to fit in GPU memory
    max_model_len = None
    if "llama" in model_name.lower() or "8b" in model_name.lower():
        max_model_len = 4096
        logger.info(f"Setting max_model_len={max_model_len} for large model")

    engine_args = EngineArgs(model=model_name, enforce_eager=True,
                             max_model_len=max_model_len)
    vllm_config = engine_args.create_engine_config()
    executor_class = LLMEngine._get_executor_cls(vllm_config)

    # Stage 1 only
    logger.info("Running Stage 1...")
    t0 = time.perf_counter()
    engine = LLMEngine(
        vllm_config=vllm_config,
        executor_class=executor_class,
        log_stats=False,
        init_stage=1
    )
    t1 = time.perf_counter()
    stage1_time = t1 - t0
    logger.info(f"Stage 1 completed in {stage1_time:.2f}s")

    # Verify Stage 1 state
    assert engine._stage1_complete, "Stage 1 should be complete"
    assert not engine._fully_initialized, "Should NOT be fully initialized"
    logger.info("Stage 1 state verified: _stage1_complete=True, _fully_initialized=False")

    # Verify minimal GPU memory
    mem_after_stage1 = 0
    if torch.cuda.is_available():
        mem_allocated = torch.cuda.memory_allocated()
        mem_reserved = torch.cuda.memory_reserved()
        mem_after_stage1 = mem_allocated
        logger.info(f"GPU memory allocated: {mem_allocated / 1e6:.1f} MB")
        logger.info(f"GPU memory reserved: {mem_reserved / 1e6:.1f} MB")
        # Stage 1 should use minimal GPU memory (< 500MB typically)
        if mem_allocated > 500 * 1024 * 1024:
            logger.warning(f"GPU memory ({mem_allocated / 1e6:.1f} MB) exceeds 500MB")
        else:
            logger.info("GPU memory usage is within expected range (<500MB)")

    # Complete initialization
    logger.info("Completing initialization (Stage 3)...")
    t2 = time.perf_counter()
    engine.complete_initialization()
    t3 = time.perf_counter()
    stage3_time = t3 - t2
    logger.info(f"Stage 3 completed in {stage3_time:.2f}s")

    # Verify fully initialized
    assert engine._fully_initialized, "Should be fully initialized after complete_initialization()"
    logger.info("Full initialization state verified: _fully_initialized=True")

    mem_after_full = 0
    if torch.cuda.is_available():
        mem_after_full = torch.cuda.memory_allocated()
        logger.info(f"GPU memory after full init: {mem_after_full / 1e9:.2f} GB")

    total_time = t3 - t0
    logger.info(f"Total time: {total_time:.2f}s")
    logger.info(f"Stage 1 percentage: {stage1_time / total_time * 100:.1f}%")

    # Cleanup
    del engine
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    logger.info("Test 1 PASSED!")
    return {
        "test": "stage1_only",
        "passed": True,
        "stage1_time": stage1_time,
        "stage3_time": stage3_time,
        "total_time": total_time,
        "stage1_percentage": stage1_time / total_time * 100,
        "mem_after_stage1_mb": mem_after_stage1 / 1e6,
        "mem_after_full_gb": mem_after_full / 1e9,
    }


def test_with_preloaded_weights():
    """Test staged init with pre-loaded weights (simulates real migration scenario)."""
    logger.info("")
    logger.info("=" * 60)
    logger.info("Test 2: Staged Init with Pre-loaded Weights (Migration Scenario)")
    logger.info("=" * 60)

    from vllm.engine.llm_engine import LLMEngine
    from vllm.engine.arg_utils import EngineArgs

    model_name = os.environ.get("MODEL_NAME", "facebook/opt-125m")
    logger.info(f"Using model: {model_name}")

    # Limit max_model_len for large models
    max_model_len = None
    if "llama" in model_name.lower() or "8b" in model_name.lower():
        max_model_len = 4096
        logger.info(f"Setting max_model_len={max_model_len} for large model")

    # Phase 1: Pre-load weights to CPU (this can overlap with old job)
    logger.info("")
    logger.info("=== Phase 1: Pre-load weights to CPU (overlapped with old job) ===")
    preload_time = preload_model_weights_to_cpu(model_name)

    # Phase 2: Stage 1 - NCCL setup (can also overlap with old job)
    logger.info("")
    logger.info("=== Phase 2: Stage 1 - NCCL/Device Setup ===")
    engine_args = EngineArgs(model=model_name, enforce_eager=True,
                             max_model_len=max_model_len)
    vllm_config = engine_args.create_engine_config()
    executor_class = LLMEngine._get_executor_cls(vllm_config)

    t0 = time.perf_counter()
    engine = LLMEngine(
        vllm_config=vllm_config,
        executor_class=executor_class,
        log_stats=False,
        init_stage=1
    )
    t1 = time.perf_counter()
    stage1_time = t1 - t0
    logger.info(f"Stage 1 (NCCL setup) completed in {stage1_time:.2f}s")

    # Check GPU memory after Stage 1
    mem_after_stage1 = 0
    if torch.cuda.is_available():
        mem_after_stage1 = torch.cuda.memory_allocated()
        logger.info(f"GPU memory after Stage 1: {mem_after_stage1 / 1e6:.1f} MB")

    # Phase 3: Stage 3 - Load from CPU to GPU (this is the BLOCKING part)
    logger.info("")
    logger.info("=== Phase 3: Stage 3 - CPU→GPU Transfer (BLOCKING) ===")
    t2 = time.perf_counter()
    engine.complete_initialization()
    t3 = time.perf_counter()
    stage3_time = t3 - t2
    logger.info(f"Stage 3 (CPU→GPU + KV cache) completed in {stage3_time:.2f}s")

    mem_after_full = 0
    if torch.cuda.is_available():
        mem_after_full = torch.cuda.memory_allocated()
        logger.info(f"GPU memory after full init: {mem_after_full / 1e9:.2f} GB")

    # Summary
    logger.info("")
    logger.info("=== Migration Timing Summary ===")
    overlapped_time = preload_time + stage1_time
    blocking_time = stage3_time
    total_time = overlapped_time + blocking_time
    logger.info(f"Overlapped time (NFS→CPU + NCCL): {overlapped_time:.2f}s")
    logger.info(f"Blocking time (CPU→GPU + KV cache): {blocking_time:.2f}s")
    logger.info(f"Total init time: {total_time:.2f}s")
    logger.info(f"Blocking percentage: {blocking_time/total_time*100:.1f}%")
    logger.info(f"Overlapped percentage: {overlapped_time/total_time*100:.1f}%")

    # Cleanup
    del engine
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    logger.info("")
    logger.info("Test 2 PASSED!")
    return {
        "test": "preloaded_weights",
        "passed": True,
        "preload_time": preload_time,
        "stage1_time": stage1_time,
        "stage3_time": stage3_time,
        "overlapped_time": overlapped_time,
        "blocking_time": blocking_time,
        "total_time": total_time,
        "blocking_percentage": blocking_time / total_time * 100,
        "overlapped_percentage": overlapped_time / total_time * 100,
        "mem_after_stage1_mb": mem_after_stage1 / 1e6,
        "mem_after_full_gb": mem_after_full / 1e9,
    }


def test_full_initialization():
    """Test that full initialization (without staging) still works."""
    logger.info("")
    logger.info("=" * 60)
    logger.info("Test 3: Full Initialization (No Staging)")
    logger.info("=" * 60)

    from vllm.engine.llm_engine import LLMEngine
    from vllm.engine.arg_utils import EngineArgs

    model_name = os.environ.get("MODEL_NAME", "facebook/opt-125m")
    logger.info(f"Using model: {model_name}")

    # Limit max_model_len for large models
    max_model_len = None
    if "llama" in model_name.lower() or "8b" in model_name.lower():
        max_model_len = 4096

    engine_args = EngineArgs(model=model_name, enforce_eager=True,
                             max_model_len=max_model_len)
    vllm_config = engine_args.create_engine_config()
    executor_class = LLMEngine._get_executor_cls(vllm_config)

    # Full initialization (no init_stage parameter)
    logger.info("Running full initialization...")
    t0 = time.perf_counter()
    engine = LLMEngine(
        vllm_config=vllm_config,
        executor_class=executor_class,
        log_stats=False
    )
    t1 = time.perf_counter()
    full_time = t1 - t0
    logger.info(f"Full initialization completed in {full_time:.2f}s")

    # Verify state
    assert engine._stage1_complete, "Stage 1 should be complete"
    assert engine._fully_initialized, "Should be fully initialized"
    logger.info("State verified: _stage1_complete=True, _fully_initialized=True")

    # Cleanup
    del engine
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    logger.info("Test 3 PASSED!")
    return {
        "test": "full_initialization",
        "passed": True,
        "full_time": full_time,
    }


def test_complete_initialization_idempotent():
    """Test that complete_initialization() is idempotent."""
    logger.info("")
    logger.info("=" * 60)
    logger.info("Test 4: complete_initialization() Idempotency")
    logger.info("=" * 60)

    from vllm.engine.llm_engine import LLMEngine
    from vllm.engine.arg_utils import EngineArgs

    model_name = os.environ.get("MODEL_NAME", "facebook/opt-125m")

    # Limit max_model_len for large models
    max_model_len = None
    if "llama" in model_name.lower() or "8b" in model_name.lower():
        max_model_len = 4096

    engine_args = EngineArgs(model=model_name, enforce_eager=True,
                             max_model_len=max_model_len)
    vllm_config = engine_args.create_engine_config()
    executor_class = LLMEngine._get_executor_cls(vllm_config)

    # Stage 1 only
    engine = LLMEngine(
        vllm_config=vllm_config,
        executor_class=executor_class,
        log_stats=False,
        init_stage=1
    )

    # Complete initialization
    engine.complete_initialization()
    assert engine._fully_initialized

    # Call again - should be a no-op
    logger.info("Calling complete_initialization() again (should be no-op)...")
    engine.complete_initialization()
    assert engine._fully_initialized
    logger.info("Idempotency verified!")

    # Cleanup
    del engine
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    logger.info("Test 4 PASSED!")
    return {
        "test": "idempotent",
        "passed": True,
    }


def main():
    logger.info("=" * 60)
    logger.info("vLLM Staged Initialization Test Suite")
    logger.info("=" * 60)

    results = []
    all_passed = True

    # Test 1: Stage 1 Only
    try:
        result = test_stage1_only()
        results.append(result)
    except Exception as e:
        logger.error(f"Test 1 FAILED: {e}")
        import traceback
        traceback.print_exc()
        results.append({"test": "stage1_only", "passed": False, "error": str(e)})
        all_passed = False

    # Test 2: Staged Init with Pre-loaded Weights (Migration Scenario)
    try:
        result = test_with_preloaded_weights()
        results.append(result)
    except Exception as e:
        logger.error(f"Test 2 FAILED: {e}")
        import traceback
        traceback.print_exc()
        results.append({"test": "preloaded_weights", "passed": False, "error": str(e)})
        all_passed = False

    # Test 3: Full Initialization
    try:
        result = test_full_initialization()
        results.append(result)
    except Exception as e:
        logger.error(f"Test 3 FAILED: {e}")
        import traceback
        traceback.print_exc()
        results.append({"test": "full_initialization", "passed": False, "error": str(e)})
        all_passed = False

    # Test 4: Idempotency
    try:
        result = test_complete_initialization_idempotent()
        results.append(result)
    except Exception as e:
        logger.error(f"Test 4 FAILED: {e}")
        import traceback
        traceback.print_exc()
        results.append({"test": "idempotent", "passed": False, "error": str(e)})
        all_passed = False

    logger.info("")
    logger.info("=" * 60)
    if all_passed:
        logger.info("ALL TESTS PASSED!")
    else:
        logger.info("SOME TESTS FAILED!")
    logger.info("=" * 60)

    # Write results to JSON file
    output_json = os.environ.get("OUTPUT_JSON", "bench.json")
    output_data = {
        "test_suite": "staged_initialization",
        "all_passed": all_passed,
        "results": results,
    }

    with open(output_json, "w") as f:
        json.dump(output_data, f, indent=2)
    logger.info(f"Results written to {output_json}")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
