"""Loads the LM, on MLX or llama.cpp."""

import os
import sys

from lm import ContextLM

from . import tuning
from .paths import BUNDLED, GGUF_MODEL, LM_ID, MLX_MODEL


def lm_backend():
    """Which runtime the LM uses: ZHIYIN_LM_BACKEND if set ("mlx" or
    "llama"), else MLX on a Mac where it is installed (Apple silicon), else
    llama.cpp (MLX on Linux runs on the CPU only)."""
    choice = os.environ.get("ZHIYIN_LM_BACKEND")
    if choice:
        if choice not in ("mlx", "llama"):
            raise ValueError(f'ZHIYIN_LM_BACKEND is {choice!r}: "mlx" or "llama"')
        return choice
    if sys.platform != "darwin":
        return "llama"
    try:
        import mlx.core  # noqa: F401
        return "mlx"
    except ImportError:
        return "llama"


def gguf_model():
    """The GGUF file the llama.cpp backend loads: ZHIYIN_GGUF, else GGUF_MODEL."""
    return os.environ.get("ZHIYIN_GGUF") or GGUF_MODEL


def load_lm(model_id=LM_ID, mlx_cache_mb=tuning.MLX_CACHE_MB, quantize_bits=tuning.QUANTIZE_BITS, backend=None):
    """The context LM on `backend` (default lm_backend()). With MLX, from
    MLX_MODEL when it holds the default model already quantized as asked;
    else from the local Hugging Face cache without asking the network
    whether it changed (about 1 s faster, and works offline), online only
    when it is not cached yet, and never for a bundled run. With llama.cpp,
    from the GGUF file gguf_model(), quantized as that file is (model_id,
    mlx_cache_mb and quantize_bits do not apply)."""
    if (backend or lm_backend()) == "llama":
        import llama_lm
        return llama_lm.LlamaContextLM(gguf_model())
    import huggingface_hub.constants as hub
    from huggingface_hub.errors import LocalEntryNotFoundError

    os.environ["HF_HUB_OFFLINE"] = "1"
    hub.HF_HUB_OFFLINE = True  # read at import time; set it for this process too
    if model_id == LM_ID and (quantize_bits == tuning.QUANTIZE_BITS or quantize_bits is None) and os.path.isfile(os.path.join(MLX_MODEL, "config.json")):
        # Saved quantized: ContextLM sees QuantizedLinear layers and leaves them.
        return ContextLM(MLX_MODEL, 64, mlx_cache_mb, quantize_bits=quantize_bits)
    try:
        return ContextLM(model_id, 64, mlx_cache_mb, quantize_bits=quantize_bits)
    except LocalEntryNotFoundError:  # not in the cache: fetch it once
        if BUNDLED:  # the app promises no network: a missing model is a broken install
            raise FileNotFoundError(f"{MLX_MODEL} is missing; reinstall 知音") from None
        os.environ.pop("HF_HUB_OFFLINE", None)
        hub.HF_HUB_OFFLINE = False
        return ContextLM(model_id, 64, mlx_cache_mb, quantize_bits=quantize_bits)
