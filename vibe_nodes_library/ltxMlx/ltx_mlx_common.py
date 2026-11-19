"""Shared plumbing for the LTX-2.3 MLX nodes (builder + generate).

Both node files add this folder to sys.path and import this module, so the
pipeline cache and the MLX worker thread below are shared between them.

Backend: dgrauet/ltx-2-mlx (pure MLX port of Lightricks LTX-2.3), installed as
the ltx-core-mlx / ltx-pipelines-mlx packages. Apple Silicon only; every
import of mlx / ltx_* is lazy so these node files still load on other OSes.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger("vibe_nodes_library.ltxMlx")

PIPELINE_TYPE = "LTXMLXPipeline"  # Parameter type string connecting builder -> generate

MODEL_CHOICES = [
    "dgrauet/ltx-2.3-mlx-q4",  # ~12 GB transformer; the 16 GB Mac option
    "dgrauet/ltx-2.3-mlx-q8",  # needs low_ram_streaming on 16 GB
    "dgrauet/ltx-2.3-mlx",  # bf16; 32 GB+ with streaming
]
MODE_CHOICES = ["distilled", "two_stage", "two_stage_hq", "one_stage"]
DEFAULT_GEMMA = "mlx-community/gemma-3-12b-it-4bit"

_MODE_CLASS = {
    "distilled": "DistilledPipeline",
    "two_stage": "TI2VidTwoStagesPipeline",
    "two_stage_hq": "TI2VidTwoStagesHQPipeline",
    "one_stage": "TI2VidOneStagePipeline",
}

# ---------------------------------------------------------------------------
# Platform / environment
# ---------------------------------------------------------------------------


def is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def ensure_ffmpeg_on_path() -> None:
    """ltx_core_mlx muxes via shutil.which('ffmpeg').

    The engine is usually launched from Finder, so Homebrew isn't on PATH.
    Prefer Homebrew's ffmpeg, then fall back to static-ffmpeg's bundled binary.
    """
    for brew_bin in ("/opt/homebrew/bin", "/usr/local/bin"):
        if Path(brew_bin, "ffmpeg").exists() and brew_bin not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = brew_bin + os.pathsep + os.environ.get("PATH", "")
    try:
        import static_ffmpeg

        static_ffmpeg.add_paths(weak=True)
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------
# Single MLX worker thread
# ---------------------------------------------------------------------------
# MLX streams are thread-local in recent releases; arrays/models created on one
# thread and used on another can fail with "There is no Stream(gpu, 0) in
# current thread". The engine runs each node's work on arbitrary threads, so
# every MLX call (build + generate) is funnelled through this one thread.

_MLX_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ltx-mlx")


def run_on_mlx_thread(fn: Callable[[], Any]) -> Any:
    return _MLX_EXECUTOR.submit(fn).result()


# ---------------------------------------------------------------------------
# Config <-> cache
# ---------------------------------------------------------------------------


def make_config(
    model: str,
    mode: str,
    gemma_model_id: str,
    low_ram_streaming: bool,
    lora_path: str,
    lora_strength: float,
) -> dict:
    cfg = {
        "model": (model or MODEL_CHOICES[0]).strip(),
        "mode": mode if mode in MODE_CHOICES else "distilled",
        "gemma_model_id": (gemma_model_id or DEFAULT_GEMMA).strip(),
        "low_ram_streaming": bool(low_ram_streaming),
        "lora_path": (lora_path or "").strip(),
        "lora_strength": float(lora_strength if lora_strength is not None else 1.0),
    }
    cfg["config_hash"] = hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
    return cfg


# One pipeline object resident at a time (weights load lazily per generate and
# are freed afterwards by the pipeline's own low_memory handling).
_PIPELINE_CACHE: dict[str, Any] = {}


def _latest_versioned(files: list[str], stem: str) -> str | None:
    """Mirror ltx_pipelines_mlx BasePipeline._resolve_safetensors selection."""
    versioned = sorted(f for f in files if f.startswith(f"{stem}-") and f.endswith(".safetensors"))
    if versioned:
        return versioned[-1]
    exact = f"{stem}.safetensors"
    return exact if exact in files else None


def required_files(repo_files: list[str], mode: str, low_ram_streaming: bool) -> list[str]:
    """Minimal file set for a mode, so we never pull the whole ~60 GB repo."""
    files = set(f for f in repo_files if f.endswith(".json"))
    for name in (
        "connector.safetensors",
        "audio_vae.safetensors",
        "vocoder.safetensors",
        "text_encoder.safetensors",  # LTX-2.5 packs only
    ):
        if name in repo_files:
            files.add(name)
    files.update(f for f in repo_files if f.startswith(("vae_encoder", "vae_decoder")) and f.endswith(".safetensors"))

    if "transformer.safetensors" in repo_files:  # single-transformer packs
        files.add("transformer.safetensors")

    need_distilled = mode == "distilled" or (mode in ("two_stage", "two_stage_hq") and low_ram_streaming)
    need_dev = mode in ("two_stage", "two_stage_hq", "one_stage")
    need_upscaler = mode != "one_stage"

    if need_distilled:
        f = _latest_versioned(repo_files, "transformer-distilled")
        if f:
            files.add(f)
    if need_dev and "transformer-dev.safetensors" in repo_files:
        files.add("transformer-dev.safetensors")
    if mode in ("two_stage", "two_stage_hq") and not low_ram_streaming:
        for stem in ("ltx-2.3-22b-distilled-lora-384", "ltx-2.5-22b-distilled-lora-450-bf16"):
            f = _latest_versioned(repo_files, stem)
            if f:
                files.add(f)
    if need_upscaler:
        files.update(f for f in repo_files if f.startswith("spatial_upscaler_x2") and f.endswith(".safetensors"))
    return sorted(files)


def resolve_model_dir(model: str, mode: str, low_ram_streaming: bool, log: Callable[[str], None]) -> Path:
    local = Path(model).expanduser()
    if local.is_dir():
        log(f"Using local model dir: {local}")
        return local

    from huggingface_hub import list_repo_files, snapshot_download

    repo_files = list_repo_files(model)
    allow = required_files(repo_files, mode, low_ram_streaming)
    log(f"Fetching {len(allow)} files from {model} for mode '{mode}':\n  " + "\n  ".join(allow))
    return Path(snapshot_download(model, allow_patterns=allow))


def prefetch_gemma(gemma_model_id: str, log: Callable[[str], None]) -> None:
    local = Path(gemma_model_id).expanduser()
    if local.is_dir():
        return
    from huggingface_hub import snapshot_download

    log(f"Ensuring text encoder is cached: {gemma_model_id}")
    snapshot_download(gemma_model_id)


def build_pipeline(cfg: dict, log: Callable[[str], None]) -> Any:
    """Download what's needed and construct the pipeline (weights load lazily at generate)."""
    if not is_apple_silicon():
        raise RuntimeError("LTX-2.3 MLX nodes need an Apple Silicon Mac (MLX/Metal).")

    key = cfg["config_hash"]
    if key in _PIPELINE_CACHE:
        log(f"Pipeline {key} already built (cached).")
        return _PIPELINE_CACHE[key]

    ensure_ffmpeg_on_path()
    model_dir = resolve_model_dir(cfg["model"], cfg["mode"], cfg["low_ram_streaming"], log)
    prefetch_gemma(cfg["gemma_model_id"], log)

    def _construct() -> Any:
        import ltx_pipelines_mlx

        cls = getattr(ltx_pipelines_mlx, _MODE_CLASS[cfg["mode"]])
        pipe = cls(
            str(model_dir),
            gemma_model_id=cfg["gemma_model_id"],
            low_memory=True,  # frees DiT/decoders after each run -- required on 16 GB
            low_ram_streaming=cfg["low_ram_streaming"],
        )
        if cfg["lora_path"]:
            pipe._pending_loras = [(cfg["lora_path"], cfg["lora_strength"])]
        return pipe

    pipe = run_on_mlx_thread(_construct)
    _PIPELINE_CACHE.clear()
    _PIPELINE_CACHE[key] = pipe
    log(f"Pipeline built: {_MODE_CLASS[cfg['mode']]} from {model_dir} (hash {key}).")
    return pipe


def get_or_build_pipeline(cfg: dict, log: Callable[[str], None]) -> Any:
    return _PIPELINE_CACHE.get(cfg["config_hash"]) or build_pipeline(cfg, log)


def clear_cache() -> None:
    _PIPELINE_CACHE.clear()


# ---------------------------------------------------------------------------
# Shape helpers
# ---------------------------------------------------------------------------


def snap_frames(n: int) -> int:
    """LTX needs 8k+1 frames; floor like the CLI does."""
    n = max(9, int(n))
    return ((n - 1) // 8) * 8 + 1


def snap_dims(width: int, height: int, mode: str) -> tuple[int, int]:
    """Two-stage modes run stage 1 at half res, so both sides must be multiples of 64."""
    grid = 32 if mode == "one_stage" else 64
    w = max(grid, int(round(width / grid)) * grid)
    h = max(grid, int(round(height / grid)) * grid)
    return w, h
