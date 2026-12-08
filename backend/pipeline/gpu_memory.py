"""Shared GPU model unloading and VRAM cleanup utilities for 8GB-VRAM pipeline stages."""

from __future__ import annotations

import gc
import sys
from typing import Any, Optional

from backend.utils.logging_utils import get_logger

logger = get_logger("dubstudio.gpu_memory")


def _move_object_to_cpu(obj: Any) -> None:
    """Best-effort move of a PyTorch module, pipeline, or tensor container off GPU to CPU."""
    if obj is None:
        return

    to_fn = getattr(obj, "to", None)
    if callable(to_fn):
        try:
            import torch

            to_fn(torch.device("cpu"))
            return
        except TypeError:
            try:
                to_fn("cpu")
                return
            except Exception:
                pass
        except Exception:
            pass

    cpu_fn = getattr(obj, "cpu", None)
    if callable(cpu_fn):
        try:
            cpu_fn()
        except Exception:
            pass


def _reset_torch_compile_state() -> None:
    """Shut down Inductor CUDA Graph trees and Dynamo compile caches holding GPU tensor references."""
    if "torch._inductor.cudagraph_trees" in sys.modules:
        try:
            cudagraph_trees = sys.modules["torch._inductor.cudagraph_trees"]
            reset_trees = getattr(cudagraph_trees, "reset_cudagraph_trees", None)
            if callable(reset_trees):
                reset_trees()
        except Exception as exc:
            logger.debug("Skipping cudagraph tree reset: %s", exc)

    if "torch._dynamo" in sys.modules:
        try:
            import torch

            compiler = getattr(torch, "compiler", None)
            if compiler is not None and callable(getattr(compiler, "reset", None)):
                compiler.reset()
            else:
                torch._dynamo.reset()
        except Exception as exc:
            logger.debug("Skipping torch.compiler.reset(): %s", exc)


def _clear_voxcpm_internals(tts_model: Any) -> None:
    """Detach non-buffer StaticKVCache tensors and compiled forward_step reference cycles on VoxCPM2."""
    for lm_attr in ("base_lm", "residual_lm"):
        lm = getattr(tts_model, lm_attr, None)
        if lm is None:
            continue
        kv = getattr(lm, "kv_cache", None)
        if kv is not None:
            if hasattr(kv, "kv_cache"):
                try:
                    kv.kv_cache = None
                except Exception:
                    pass
            try:
                lm.kv_cache = None
            except Exception:
                pass
        # Break instance-attribute cycle created by `lm.forward_step = torch.compile(lm.forward_step, ...)`
        lm_dict = getattr(lm, "__dict__", None)
        if isinstance(lm_dict, dict) and "forward_step" in lm_dict:
            lm_dict.pop("forward_step", None)

    if hasattr(tts_model, "_feat_encoder_raw"):
        try:
            tts_model._feat_encoder_raw = None
        except Exception:
            pass


def unload_model_from_gpu(
    model: Any,
    *,
    stage: str = "GPU stage",
    reset_torch_compile: bool = False,
) -> None:
    """Explicitly unload a GPU model (Demucs, faster-whisper/CTranslate2, Pyannote, or VoxCPM2) off VRAM.

    Callers should drop their local reference (`model = None` / `del model`) and call
    `release_gpu_memory(stage)` immediately afterwards.
    """
    if reset_torch_compile:
        _reset_torch_compile_state()

    if model is None:
        return

    try:
        # 1. CTranslate2 / faster-whisper (`WhisperModel.model` or direct `ctranslate2.models.Whisper`)
        ct2_candidates = [getattr(model, "model", None), model]
        unloaded_ct2 = False
        for candidate in ct2_candidates:
            unload_fn = getattr(candidate, "unload_model", None)
            if callable(unload_fn):
                try:
                    unload_fn(to_cpu=False)
                except TypeError:
                    unload_fn()
                except Exception as exc:
                    logger.debug("CTranslate2 unload_model warning during %s: %s", stage, exc)
                unloaded_ct2 = True
                break
        if unloaded_ct2:
            if hasattr(model, "model"):
                try:
                    model.model = None
                except Exception:
                    pass
            return

        # 2. VoxCPM2 wrapper (`VoxCPM.tts_model` + optional `VoxCPM.denoiser`)
        tts_model = getattr(model, "tts_model", None)
        if tts_model is not None:
            _clear_voxcpm_internals(tts_model)
            _move_object_to_cpu(tts_model)
            try:
                model.tts_model = None
            except Exception:
                pass

        denoiser = getattr(model, "denoiser", None)
        if denoiser is not None:
            _move_object_to_cpu(getattr(denoiser, "model", None))
            _move_object_to_cpu(denoiser)
            try:
                model.denoiser = None
            except Exception:
                pass

        # 3. Demucs Separator wrapper (`.model` / `._model`)
        if tts_model is None:
            wrapped = getattr(model, "model", None)
            if wrapped is None:
                wrapped = getattr(model, "_model", None)
            if wrapped is not None:
                _move_object_to_cpu(wrapped)
                if hasattr(model, "_model"):
                    try:
                        model._model = None
                    except Exception:
                        pass
                elif hasattr(model, "model"):
                    try:
                        model.model = None
                    except Exception:
                        pass

        # 4. Direct PyTorch `nn.Module`, `pyannote.audio.Pipeline`, or tensor holder
        _move_object_to_cpu(model)
    except Exception as exc:
        logger.debug("Non-fatal error while unloading model from GPU after %s: %s", stage, exc)


def empty_cuda_cache() -> None:
    """Clear PyTorch's CUDA caching allocator without unloading live models."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def release_gpu_memory(
    stage: Optional[str] = None,
    *,
    reset_torch_compile: bool = False,
) -> None:
    """Run Python garbage collection and empty the PyTorch CUDA cache after a GPU stage finishes."""
    if reset_torch_compile:
        _reset_torch_compile_state()

    gc.collect()

    try:
        import torch
    except Exception:
        return

    try:
        if not torch.cuda.is_available():
            return

        cuda_was_initialized = False
        try:
            cuda_was_initialized = bool(torch.cuda.is_initialized())
        except Exception:
            cuda_was_initialized = False

        if cuda_was_initialized:
            try:
                torch.cuda.synchronize()
            except Exception:
                pass

        torch.cuda.empty_cache()

        if cuda_was_initialized and hasattr(torch.cuda, "ipc_collect"):
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass

        if stage and cuda_was_initialized:
            alloc_mb = torch.cuda.memory_allocated() / (1024.0 * 1024.0)
            reserved_mb = torch.cuda.memory_reserved() / (1024.0 * 1024.0)
            logger.info(
                "Released GPU memory after %s (PyTorch allocated=%.1f MiB, reserved=%.1f MiB).",
                stage,
                alloc_mb,
                reserved_mb,
            )
    except Exception as exc:
        logger.debug("Non-fatal CUDA cache cleanup warning after %s: %s", stage or "GPU stage", exc)
