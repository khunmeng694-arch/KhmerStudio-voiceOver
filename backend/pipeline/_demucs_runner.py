"""Isolated Demucs subprocess runner with TorchAudio/soundfile compatibility and VRAM cleanup."""

from __future__ import annotations

import gc
import sys

import soundfile as sf
import torch
import torchaudio

_orig_save = getattr(torchaudio, "save", None)
_orig_load = getattr(torchaudio, "load", None)

def _compat_save(uri, src, sample_rate, **kwargs):
    if _orig_save is not None:
        try:
            return _orig_save(uri, src, sample_rate, **kwargs)
        except Exception:
            pass
    tensor = src.detach().cpu()
    if tensor.ndim == 2:
        tensor = tensor.transpose(0, 1)
    bits = kwargs.get("bits_per_sample", 16)
    subtype = "PCM_24" if bits == 24 else ("FLOAT" if kwargs.get("encoding") == "PCM_F" else "PCM_16")
    sf.write(str(uri), tensor.numpy(), int(sample_rate), subtype=subtype)


def _compat_load(uri, *args, **kwargs):
    if _orig_load is not None:
        try:
            return _orig_load(uri, *args, **kwargs)
        except Exception:
            pass
    data, sr = sf.read(str(uri), dtype="float32", always_2d=True)
    return torch.from_numpy(data.T), sr


torchaudio.save = _compat_save
torchaudio.load = _compat_load

try:
    import demucs_infer.separate as _demucs_sep
except ImportError:
    import demucs.separate as _demucs_sep

_tracked_demucs = []
_orig_separator = getattr(_demucs_sep, "Separator", None)
if _orig_separator is not None:

    class _TrackedSeparator(_orig_separator):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            _tracked_demucs.append(self)

    _demucs_sep.Separator = _TrackedSeparator

_orig_get_model = getattr(_demucs_sep, "get_model", None)
if _orig_get_model is not None:

    def _tracked_get_model(*args, **kwargs):
        mdl = _orig_get_model(*args, **kwargs)
        _tracked_demucs.append(mdl)
        return mdl

    _demucs_sep.get_model = _tracked_get_model


def main() -> None:
    try:
        _demucs_sep.main(sys.argv[1:])
    finally:
        while _tracked_demucs:
            item = _tracked_demucs.pop()
            mdl = getattr(item, "model", None)
            if mdl is None:
                mdl = getattr(item, "_model", None)
            if mdl is None:
                mdl = item
            if hasattr(mdl, "to"):
                try:
                    mdl.to(torch.device("cpu"))
                except Exception:
                    try:
                        mdl.to("cpu")
                    except Exception:
                        pass
            if hasattr(item, "_model"):
                try:
                    item._model = None
                except Exception:
                    pass
            del mdl, item
        gc.collect()
        if torch.cuda.is_available():
            cuda_init = False
            try:
                cuda_init = bool(torch.cuda.is_initialized())
            except Exception:
                cuda_init = False
            if cuda_init:
                try:
                    torch.cuda.synchronize()
                except Exception:
                    pass
            torch.cuda.empty_cache()
            if cuda_init and hasattr(torch.cuda, "ipc_collect"):
                try:
                    torch.cuda.ipc_collect()
                except Exception:
                    pass


if __name__ == "__main__":
    main()
