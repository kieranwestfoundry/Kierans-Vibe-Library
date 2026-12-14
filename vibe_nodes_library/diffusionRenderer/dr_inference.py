"""Griptape-free inference helpers for DiffusionRenderer's inverse (de-lighting) model.

Kept separate from the node so it can be exercised without a running engine.
Mirrors NVIDIA's reference script (inference_svd_rgbx.py + configs/rgbx_inference.yaml)
from https://github.com/nv-tlabs/diffusion-renderer:

- frames are resized with the same "cover target, round up to /64" rule
  (utils_rgbx_inference.resize_upscale_without_padding)
- cond_mode='skip' (no CLIP image encoder), guidance 1.0, fps=7, motion_bucket_id=127,
  noise_aug_strength=0
- one diffusion run per requested G-buffer pass, re-seeded per pass

Differences from the reference script:
- chunk_mode='all' cross-fades overlapping chunks into one continuous output
  (the reference writes each chunk out separately)
- an optional fp32 path / MPS autocast path for non-CUDA machines
"""

from __future__ import annotations

import logging
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

logger = logging.getLogger("vibe_nodes_library.diffusionRenderer")

DEFAULT_REPO = "nexuslrf/diffusion_renderer-inverse-svd"

# Pass name -> context index the UNet was trained with (utils/utils_rgbx.py GBUFFER_INDEX_MAPPING).
PASSES: dict[str, int] = {
    "basecolor": 0,
    "metallic": 1,
    "roughness": 2,
    "normal": 3,
    "depth": 4,
    "diffuse_albedo": 5,
}
# Passes enabled by default -- matches configs/rgbx_inference.yaml.
DEFAULT_PASSES = ("basecolor", "metallic", "roughness", "normal", "depth")

# NVIDIA README: fp16 + decode_chunk_size=8 at 512x512 x 24 frames "still requires over 22 GB".
_REF_GB = 22.0
_REF_WORK = 512 * 512 * 24
_WEIGHTS_GB = 3.0  # ~1.1B-param UNet + temporal VAE in fp16, rough


# -- sizing ---------------------------------------------------------------------


def inference_size(width: int, height: int, short_side: int, divisible_by: int = 64) -> tuple[int, int]:
    """Same rule as resize_upscale_without_padding(): scale to cover short_side x short_side,
    keep aspect, then round each side UP to a multiple of 64."""
    scale = max(short_side / width, short_side / height)
    new_w = int(width * scale)
    new_h = int(height * scale)
    new_w = max(divisible_by, (new_w + divisible_by - 1) // divisible_by * divisible_by)
    new_h = max(divisible_by, (new_h + divisible_by - 1) // divisible_by * divisible_by)
    return new_w, new_h


@dataclass(frozen=True)
class MemoryEstimate:
    width: int
    height: int
    frames: int
    estimated_gb: float


def estimate_memory(width: int, height: int, frames: int) -> MemoryEstimate:
    """Very rough linear extrapolation from NVIDIA's single published figure. Treat as a floor:
    spatial attention grows faster than linearly with resolution."""
    work = width * height * frames
    gb = _WEIGHTS_GB + (_REF_GB - _WEIGHTS_GB) * (work / _REF_WORK)
    return MemoryEstimate(width=width, height=height, frames=frames, estimated_gb=gb)


# -- device / precision ---------------------------------------------------------


def resolve_device(choice: str) -> str:
    import torch

    if choice and choice != "auto":
        return choice
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_dtype(device: str, precision: str):
    import torch

    if device == "cpu":
        if precision == "fp16":
            logger.warning("fp16 isn't practical on CPU -- running in fp32.")
        return torch.float32
    return torch.float16 if precision == "fp16" else torch.float32


def autocast_context(device: str, dtype) -> Any:
    """The reference script runs fp16 weights under torch.autocast. The pipeline builds its
    cross-attention context in fp32 (cond_mode='skip'), so fp16 weights *need* autocast."""
    import torch

    if dtype == torch.float32:
        return nullcontext()
    try:
        return torch.autocast(device_type=device, dtype=dtype)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            f"torch.autocast isn't available for device '{device}' in this torch build ({e}). "
            "Set precision to 'fp32' (needs roughly twice the memory) or update torch."
        ) from e


# -- pipeline -------------------------------------------------------------------


def load_pipeline(repo: str, device: str, dtype, cpu_offload: str) -> Any:
    """Build the pipeline component-by-component.

    The repo's model_index.json points the UNet at a `src.models.custom_unet_st` module path
    from NVIDIA's checkout, so DiffusionPipeline.from_pretrained(repo) can't resolve it here.
    Loading each component directly sidesteps that.
    """
    from diffusers import AutoencoderKLTemporalDecoder, EulerDiscreteScheduler

    from _diffusion_renderer_pkg.custom_unet_st import UNetCustomSpatioTemporalConditionModel

    logger.info("Loading DiffusionRenderer inverse pipeline from %s (%s, %s)", repo, device, dtype)
    unet = UNetCustomSpatioTemporalConditionModel.from_pretrained(
        repo, subfolder="unet", torch_dtype=dtype, low_cpu_mem_usage=True
    )
    vae = AutoencoderKLTemporalDecoder.from_pretrained(repo, subfolder="vae", torch_dtype=dtype)
    scheduler = EulerDiscreteScheduler.from_pretrained(repo, subfolder="scheduler")
    return build_pipeline(unet, vae, scheduler, device, cpu_offload)


def build_pipeline(unet: Any, vae: Any, scheduler: Any, device: str, cpu_offload: str) -> Any:
    from _diffusion_renderer_pkg.pipeline_rgbx import RGBXVideoDiffusionPipeline

    pipe = RGBXVideoDiffusionPipeline(
        vae=vae,
        image_encoder=None,
        unet=unet,
        scheduler=scheduler,
        feature_extractor=None,
        cond_mode="skip",
        use_deterministic_mode=False,
    )
    pipe.set_progress_bar_config(disable=True)

    if device == "cuda" and cpu_offload == "sequential":
        pipe.enable_sequential_cpu_offload()
    elif device == "cuda" and cpu_offload == "model":
        pipe.enable_model_cpu_offload()
    else:
        if cpu_offload != "none" and device != "cuda":
            logger.info("cpu_offload='%s' only applies on CUDA; ignoring on %s.", cpu_offload, device)
        pipe.to(device)
    return pipe


# -- frames ---------------------------------------------------------------------


def read_video_frames(path: str, frame_stride: int = 1, max_frames: int = -1) -> tuple[list[np.ndarray], float]:
    """Decode a video to a list of RGB uint8 frames (H, W, 3) with OpenCV."""
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 24.0
    frames: list[np.ndarray] = []
    idx = 0
    stride = max(1, int(frame_stride))
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                if 0 < max_frames <= len(frames):
                    break
            idx += 1
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"No frames decoded from video: {path}")
    return frames, fps / stride


def resize_frames(frames: list[np.ndarray], width: int, height: int) -> np.ndarray:
    """Resize to (width, height) with PIL bilinear, like the reference script. Returns (N, H, W, 3) uint8."""
    from PIL import Image

    out = []
    for f in frames:
        img = Image.fromarray(f)
        if img.size != (width, height):
            img = img.resize((width, height), resample=Image.BILINEAR)
        out.append(np.asarray(img.convert("RGB")))
    return np.stack(out, axis=0)


def resize_back(frames: np.ndarray, width: int, height: int) -> np.ndarray:
    import cv2

    if frames.shape[2] == width and frames.shape[1] == height:
        return frames
    return np.stack([cv2.resize(f, (width, height), interpolation=cv2.INTER_LINEAR) for f in frames], axis=0)


def chunk_starts(n_total: int, chunk: int, overlap: int, mode: str) -> list[int]:
    """Start indices of each chunk. 'first' = one chunk (reference default), 'all' = cover every frame."""
    if mode == "first" or n_total <= chunk:
        return [0]
    stride = max(1, chunk - max(0, overlap))
    starts = list(range(0, max(1, n_total - overlap), stride))
    # drop a final start whose chunk would be entirely covered by the previous one
    while len(starts) > 1 and starts[-1] + overlap >= n_total and starts[-2] + chunk >= n_total:
        starts.pop()
    return starts


# -- inference ------------------------------------------------------------------


def run_pass_chunk(
    pipe: Any,
    frames_u8: np.ndarray,
    pass_index: int,
    *,
    n_steps: int,
    seed: int,
    decode_chunk_size: int,
    device: str,
    dtype,
) -> np.ndarray:
    """One diffusion run for one G-buffer pass over one chunk. frames_u8: (F, H, W, 3) uint8.
    Returns (F, H, W, 3) float32 in [0, 1]."""
    import torch

    f, h, w, _ = frames_u8.shape
    x = frames_u8[None, ...].astype(np.float32) / 255.0  # (1, F, H, W, C) in [0, 1]
    cond_images = {"rgb": x, "input_context": pass_index}
    cond_labels = {"rgb": "vae"}
    # CPU generator: diffusers' randn_tensor samples on CPU and moves it, so the same seed
    # gives the same noise on CUDA, MPS and CPU.
    generator = torch.Generator(device="cpu").manual_seed(int(seed))

    with torch.inference_mode(), autocast_context(device, dtype):
        out = pipe(
            cond_images,
            cond_labels,
            height=h,
            width=w,
            num_frames=f,
            num_inference_steps=n_steps,
            min_guidance_scale=1.0,
            max_guidance_scale=1.0,
            fps=7,
            motion_bucket_id=127,
            noise_aug_strength=0.0,
            generator=generator,
            decode_chunk_size=decode_chunk_size,
            output_type="np",
        ).frames[0]
    return np.clip(np.asarray(out, dtype=np.float32), 0.0, 1.0)


def run_inverse(
    pipe: Any,
    frames_u8: np.ndarray,
    passes: list[str],
    *,
    n_frames: int,
    overlap: int,
    chunk_mode: str,
    n_steps: int,
    seed: int,
    decode_chunk_size: int,
    device: str,
    dtype,
    progress: Callable[[str], None] | None = None,
) -> dict[str, np.ndarray]:
    """Run every requested pass over the clip. Returns {pass: (N, H, W, 3) uint8}.

    With chunk_mode='all', overlapping chunks are linearly cross-faded. The final chunk is
    padded by repeating the last frame (as the reference does); padded frames are discarded.
    """
    n_total = frames_u8.shape[0]
    if chunk_mode == "first":
        n_total = min(n_total, n_frames)
    overlap = max(0, min(int(overlap), n_frames - 1))
    starts = chunk_starts(n_total, n_frames, overlap, chunk_mode)

    results: dict[str, np.ndarray] = {}
    for p_i, name in enumerate(passes):
        if name not in PASSES:
            raise ValueError(f"Unknown pass '{name}'. Valid: {', '.join(PASSES)}")
        acc = np.zeros((n_total, *frames_u8.shape[1:]), dtype=np.float32)
        wsum = np.zeros((n_total, 1, 1, 1), dtype=np.float32)

        for c_i, s in enumerate(starts):
            idx = [min(s + j, frames_u8.shape[0] - 1) for j in range(n_frames)]
            if progress:
                progress(f"pass {p_i + 1}/{len(passes)} '{name}', chunk {c_i + 1}/{len(starts)} (frames {s}-{s + n_frames - 1})")
            out = run_pass_chunk(
                pipe,
                frames_u8[idx],
                PASSES[name],
                n_steps=n_steps,
                seed=seed,
                decode_chunk_size=decode_chunk_size,
                device=device,
                dtype=dtype,
            )
            first, last = c_i == 0, c_i == len(starts) - 1
            for j in range(n_frames):
                t = s + j
                if t >= n_total:
                    break
                wgt = 1.0
                if not first and j < overlap:
                    wgt = min(wgt, (j + 1) / (overlap + 1))
                if not last and j >= n_frames - overlap:
                    wgt = min(wgt, (n_frames - j) / (overlap + 1))
                acc[t] += wgt * out[j]
                wsum[t] += wgt

        results[name] = (np.clip(acc / np.maximum(wsum, 1e-8), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return results


# -- writing --------------------------------------------------------------------


def write_video(frames_u8: np.ndarray, path: Path, fps: float) -> None:
    """H.264 mp4 via mediapy (needs ffmpeg on PATH -- the node calls static_ffmpeg.add_paths()).
    Pads odd dimensions to even, which yuv420p requires."""
    import mediapy

    h, w = frames_u8.shape[1:3]
    if h % 2 or w % 2:
        frames_u8 = np.pad(frames_u8, ((0, 0), (0, h % 2), (0, w % 2), (0, 0)), mode="edge")
    mediapy.write_video(str(path), frames_u8, fps=max(1.0, float(fps)))


def write_png_sequence(frames_u8: np.ndarray, out_dir: Path, pass_name: str) -> Path:
    """Write <out_dir>/<pass_name>/<pass_name>.####.png. Returns the folder."""
    from PIL import Image

    folder = out_dir / pass_name
    folder.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(frames_u8):
        Image.fromarray(f).save(folder / f"{pass_name}.{i:04d}.png")
    return folder
