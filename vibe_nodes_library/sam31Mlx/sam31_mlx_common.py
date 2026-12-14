"""Shared plumbing for the SAM 3.1 MLX nodes (Apple Silicon).

MLX clones of the CUDA-only nodes in griptape-ai/griptape-nodes-library-sam3
(SAM3 Segment Image / SAM3 Segment Video / SAM3.1 Multiplex Video).

The model code is mlx-vlm 0.7.6's SAM 3 / SAM 3.1 port, vendored (pruned) in
`_mlx_vlm_pkg/`. It is vendored rather than listed as a pip dependency because every
mlx-vlm release with SAM 3.1 declares `opencv-python>=4.12`, which needs numpy 2 and
conflicts with this library's `numpy~=1.26` pin. The code itself runs fine on numpy 1.26 /
opencv 4.11 / mlx 0.32.2 / transformers 5.15.1 (the library's pins).

Every node file adds this folder to sys.path and imports this module. mlx is imported
lazily so the node files still load on machines without it.
"""

from __future__ import annotations

import asyncio
import functools
import gc
import logging
import platform
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger("sam31_mlx")

_THIS_DIR = Path(__file__).resolve().parent
VENDOR_DIR = _THIS_DIR / "_mlx_vlm_pkg"

DEFAULT_REPO = "mlx-community/sam3.1-bf16"
# Sam3Processor's own fallback tokenizer (CLIP BPE). Used only when the model repo ships none.
FALLBACK_TOKENIZER_REPO = "openai/clip-vit-base-patch32"
# The SAM 3.1 tracker only runs at the model's native input size.
NATIVE_RESOLUTION = 1008

MASK_COLORS = [
    (255, 0, 0),  # Red
    (0, 255, 0),  # Green
    (0, 0, 255),  # Blue
    (255, 255, 0),  # Yellow
    (255, 0, 255),  # Magenta
    (0, 255, 255),  # Cyan
    (255, 128, 0),  # Orange
    (128, 0, 255),  # Purple
    (0, 128, 255),  # Light blue
    (255, 128, 128),  # Light red
    (128, 255, 128),  # Light green
    (128, 128, 255),  # Light purple
]


# ---- Platform / imports ----


def is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def platform_error() -> Exception | None:
    if is_apple_silicon():
        return None
    return RuntimeError(
        f"SAM 3.1 (MLX) needs an Apple Silicon Mac; this machine is {sys.platform}/{platform.machine()}. "
        "Use the CUDA SAM3 library nodes instead."
    )


_PROCESSOR_STACK_OK = False


def ensure_vendor_on_path() -> None:
    """Put the vendored mlx_vlm first on sys.path so it wins over any other install."""
    global _PROCESSOR_STACK_OK  # noqa: PLW0603
    if not _PROCESSOR_STACK_OK:
        # mlx_vlm imports transformers.AutoProcessor at import time; check first so a failure
        # reports its real cause instead of transformers' generic lazy-import message.
        disable_broken_torchvision()
        check_transformers_processor_stack()
        _PROCESSOR_STACK_OK = True
    vendor = str(VENDOR_DIR)
    if vendor not in sys.path:
        sys.path.insert(0, vendor)


def _describe_loaded_modules() -> list[str]:
    """Version + file of the module objects actually loaded (or that would load) in this process."""
    import importlib.util

    lines = []
    for name in ("transformers", "torch", "torchaudio", "tokenizers", "huggingface_hub", "numpy", "PIL"):
        module = sys.modules.get(name)
        if module is not None:
            version = getattr(module, "__version__", "?")
            origin = getattr(module, "__file__", "?")
            lines.append(f"{name} {version} (loaded) from {origin}")
            continue
        try:
            spec = importlib.util.find_spec(name)
        except Exception as e:
            lines.append(f"{name}: find_spec failed ({e})")
            continue
        lines.append(f"{name} not loaded yet; would import from {spec.origin}" if spec else f"{name}: not installed")
    lines.append("sys.path head: " + " | ".join(sys.path[:6]))
    return lines


TORCHVISION_DISABLED_REASON: str | None = None


def disable_broken_torchvision() -> str | None:
    """If torchvision is installed but crashes on import, tell transformers it is unavailable.

    The engine runs every library in one process on a shared sys.path, so torchvision can come
    from another library's venv (e.g. advanced-media pins torch 2.7.0 / torchvision 0.22.0)
    while torch comes from this one (2.15.0). That torchvision then dies on import with
    "operator torchvision::nms does not exist", and transformers -- which only checks that
    torchvision is *installed* -- imports it from image_utils / image_processing_utils /
    video_utils, taking AutoProcessor (and mlx-vlm) down with it.

    SAM 3.1 on MLX never needs torchvision. When it is broken it is broken for every node in this
    process anyway, so marking it unavailable only turns crashes into transformers' normal
    no-torchvision fallbacks. Does nothing when torchvision is absent or imports fine.
    Returns the import error when it disabled torchvision, else None.
    """
    global TORCHVISION_DISABLED_REASON  # noqa: PLW0603
    import importlib.util

    try:
        if importlib.util.find_spec("torchvision") is None:
            return None
    except Exception:
        return None
    try:
        import torchvision  # noqa: F401

        return None  # installed and working: leave it alone
    except Exception as e:
        reason = f"{type(e).__name__}: {e}"

    # Drop the half-imported package so nothing picks up a partial module.
    for name in [n for n in sys.modules if n == "torchvision" or n.startswith("torchvision.")]:
        sys.modules.pop(name, None)

    try:
        import transformers.utils as transformers_utils
        from transformers.utils import import_utils
    except Exception:
        TORCHVISION_DISABLED_REASON = reason
        return reason

    def _unavailable(*_args: Any, **_kwargs: Any) -> bool:
        return False

    # Modules that haven't imported yet read these names from transformers.utils at import time;
    # the import_utils copies cover direct callers and is_torchvision_greater_or_equal.
    for attr in ("is_torchvision_available", "is_torchvision_v2_available"):
        for namespace in (import_utils, transformers_utils):
            if hasattr(namespace, attr):
                setattr(namespace, attr, _unavailable)
    mapping = getattr(import_utils, "BACKENDS_MAPPING", None)
    if mapping is not None and "torchvision" in mapping:
        mapping["torchvision"] = (_unavailable, mapping["torchvision"][1])
    greater = getattr(import_utils, "is_torchvision_greater_or_equal", None)
    if greater is not None and hasattr(greater, "cache_clear"):
        greater.cache_clear()

    TORCHVISION_DISABLED_REASON = reason
    logger.warning(
        "SAM 3.1 (MLX): torchvision is installed but broken in this process (%s); "
        "marked unavailable to transformers so its processor stack can import.",
        reason,
    )
    return reason


def _root_cause_location(exc: BaseException) -> str:
    """Last few traceback lines of the deepest exception in the chain (file + line that failed)."""
    import traceback

    root: BaseException = exc
    while root.__cause__ or root.__context__:
        root = root.__cause__ or root.__context__  # type: ignore[assignment]
    lines = traceback.format_exception(type(root), root, root.__traceback__)
    return "".join(lines[-7:]).rstrip()


def check_transformers_processor_stack() -> None:
    """Fail with the real cause if transformers' processor stack can't import.

    mlx-vlm imports `transformers.AutoProcessor` / `ProcessorMixin` at import time. When that
    breaks, transformers' lazy loader only says "Could not import module 'AutoProcessor'" and
    hides why. Importing `transformers.processing_utils` directly raises the underlying error
    (e.g. a torch/torchaudio build mismatch: transformers' audio_utils imports torchaudio
    whenever torch and torchaudio are both installed).
    """
    try:
        import transformers.processing_utils  # noqa: F401
        from transformers import AutoProcessor  # noqa: F401
    except Exception as e:
        chain: list[str] = []
        current: BaseException | None = e
        while current is not None and len(chain) < 8:
            chain.append(f"{type(current).__name__}: {current}")
            current = current.__cause__ or current.__context__
        msg = (
            "transformers' processor stack failed to import in this engine process "
            "(mlx-vlm needs it at import time).\n"
            "Loaded modules (the copies actually in use, which can come from another library's venv):\n  "
            + "\n  ".join(_describe_loaded_modules())
            + "\nCause chain:\n  "
            + "\n  ".join(chain)
            + "\nRaised at:\n"
            + _root_cause_location(e)
        )
        raise RuntimeError(msg) from e


# ---- Model loading / caching ----


class LoadedSam31:
    def __init__(self, model: Any, processor: Any, model_path: Path) -> None:
        self.model = model
        self.processor = processor
        self.model_path = model_path


_CACHE: dict[tuple[str, str], LoadedSam31] = {}
_CACHE_LOCK = threading.Lock()


def resolve_snapshot(repo_id: str, revision: str | None) -> Path:
    from huggingface_hub import snapshot_download

    try:
        return Path(snapshot_download(repo_id, revision=revision, local_files_only=True))
    except Exception as e:
        msg = (
            f"'{repo_id}' isn't in the local Hugging Face cache. "
            f"Download it with the model picker's download button, or run: huggingface-cli download {repo_id}"
        )
        raise FileNotFoundError(msg) from e


def _load_tokenizer(model_path: Path, log: Callable[[str], None]) -> Any:
    """Prefer a tokenizer shipped in the model repo; else Sam3Processor's CLIP default."""
    if any((model_path / name).exists() for name in ("tokenizer.json", "vocab.json", "tokenizer_config.json")):
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(str(model_path))
            log(f"Tokenizer loaded from model repo ({type(tok).__name__})\n")
            return tok
        except Exception as e:  # fall through to the CLIP default
            log(f"Model repo tokenizer failed to load ({e}); falling back to {FALLBACK_TOKENIZER_REPO}\n")

    from transformers import CLIPTokenizer

    log(f"Loading CLIP tokenizer from {FALLBACK_TOKENIZER_REPO}\n")
    return CLIPTokenizer.from_pretrained(FALLBACK_TOKENIZER_REPO)


def load_sam31(repo_id: str, revision: str | None, log: Callable[[str], None], *, use_cache: bool) -> LoadedSam31:
    key = (repo_id, revision or "")
    with _CACHE_LOCK:
        if key in _CACHE:
            log("Using cached SAM 3.1 MLX model\n")
            return _CACHE[key]

        check_transformers_processor_stack()
        ensure_vendor_on_path()
        from mlx_vlm.models.sam3_1.processing_sam3_1 import Sam31Processor
        from mlx_vlm.utils import load_model

        model_path = resolve_snapshot(repo_id, revision)
        log(f"Loading SAM 3.1 (MLX) from {model_path}\n")
        model = load_model(model_path)
        processor = Sam31Processor.from_pretrained(str(model_path))
        processor._tokenizer = _load_tokenizer(model_path, log)  # noqa: SLF001

        loaded = LoadedSam31(model, processor, model_path)
        if use_cache:
            _CACHE[key] = loaded
        log("Model loaded\n")
        return loaded


def release_model(loaded: LoadedSam31 | None, *, keep_cached: bool) -> None:
    """With keep_cached=False, drop every cached SAM 3.1 model and hand MLX's buffers back to the OS."""
    if keep_cached:
        return
    with _CACHE_LOCK:
        _CACHE.clear()
    del loaded
    gc.collect()
    try:
        import mlx.core as mx

        clear = getattr(mx, "clear_cache", None) or getattr(getattr(mx, "metal", None), "clear_cache", None)
        if clear is not None:
            clear()
    except Exception:
        pass


# ---- MLX worker thread ----
# MLX streams belong to the thread that created them, and some model arrays are built lazily
# and stay bound to the loading thread's stream. So every load and every inference call for
# these nodes runs on this one long-lived thread (which also stops two nodes from fighting
# over the GPU at once). Never clear its streams.
_MLX_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sam31_mlx")


async def run_on_mlx_thread(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_MLX_EXECUTOR, functools.partial(fn, *args, **kwargs))


def wired_limit(model: Any):
    ensure_vendor_on_path()
    from mlx_vlm.generate import wired_limit as _wired_limit

    return _wired_limit(model)


# ---- Misc helpers ----


def parse_prompts(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [p.strip() for p in value.split(",") if p.strip()]
    return [str(p).strip() for p in value if str(p).strip()]


def unique_labels(labels: list[str]) -> list[str]:
    """`car, car, person` -> `car, car_2, person`, so each object can be its own Cryptomatte ID."""
    seen: dict[str, int] = {}
    out = []
    for label in labels:
        count = seen.get(label, 0)
        seen[label] = count + 1
        out.append(label if count == 0 else f"{label}_{count + 1}")
    return out
