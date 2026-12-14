"""Griptape Nodes wrapper for DiffusionRenderer's inverse renderer (NVIDIA, CVPR 2025).

Feed it a plate, get back per-pixel G-buffer passes estimated by a video diffusion model:
basecolor, metallic, roughness, normal, depth and (optionally) diffuse albedo.

Weights: https://huggingface.co/nexuslrf/diffusion_renderer-inverse-svd  (~6.3 GB)
Code:    https://github.com/nv-tlabs/diffusion-renderer

The UNet + pipeline code is vendored into ./_diffusion_renderer_pkg/ with three import-only
patches so it runs on current diffusers (see the "[vibe-library patch]" comments there).
All inference logic lives in ./dr_inference.py, which doesn't import griptape.

LICENCE: NVIDIA Source Code License -- non-commercial / research use only
(./_diffusion_renderer_pkg/LICENSE.txt). The base model is SVD (Stability AI Community License).

HARDWARE: NVIDIA's numbers are A100 80 GB; an RTX 4090 works at the default 512 / 24 frames /
fp16 but "still requires over 22 GB". On Apple Silicon this runs through MPS + fp16 autocast:
untested by NVIDIA, slow, and it needs a lot of unified memory.
"""

from __future__ import annotations

import gc
import logging
import os
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

from griptape.artifacts import VideoUrlArtifact
from griptape_nodes.exe_types.core_types import Parameter, ParameterMessage, ParameterMode
from griptape_nodes.exe_types.node_types import AsyncResult, SuccessFailureNode
from griptape_nodes.retained_mode.griptape_nodes import GriptapeNodes
from griptape_nodes.traits.options import Options
from griptape_nodes.traits.slider import Slider

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import dr_inference as dr  # noqa: E402

logger = logging.getLogger("vibe_nodes_library.diffusionRenderer")

# Same reason as the NormalCrafter node: mediapy needs ffmpeg on PATH, and static-ffmpeg
# only puts it there when asked. weak=True keeps a real system ffmpeg if there is one.
try:
    import static_ffmpeg

    static_ffmpeg.add_paths(weak=True)
except Exception:  # noqa: BLE001
    logger.warning("Could not add static-ffmpeg to PATH; video saving needs a system ffmpeg.")

# Same cross-venv xformers/scipy guard as the NormalCrafter node: stop diffusers importing
# xformers on its first model import.
try:
    import diffusers.utils.import_utils as _diffusers_import_utils

    _diffusers_import_utils._xformers_available = False
except Exception:  # noqa: BLE001
    logger.warning("Could not pre-disable diffusers' xformers auto-detection.")


# One loaded pipeline at a time, keyed by (repo, device, dtype, cpu_offload).
_PIPELINE_CACHE: dict[tuple[str, str, str, str], Any] = {}

DEVICE_CHOICES = ["auto", "cuda", "mps", "cpu"]
PRECISION_CHOICES = ["fp16", "fp32"]
CPU_OFFLOAD_CHOICES = ["none", "model", "sequential"]
CHUNK_MODE_CHOICES = ["first", "all"]

HIGH_MEMORY_WARNING_GB = 24.0


class DiffusionRendererInverseNode(SuccessFailureNode):
    """Estimates G-buffer passes (basecolor, metallic, roughness, normal, depth, diffuse albedo) from a video."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)

        self._video_dims: tuple[int, int] | None = None  # (width, height) of the last-probed input

        self.add_parameter(
            Parameter(
                name="input_video",
                input_types=["VideoArtifact", "VideoUrlArtifact"],
                type="VideoUrlArtifact",
                tooltip="Plate to de-light / decompose into G-buffers.",
                allowed_modes={ParameterMode.INPUT},
            )
        )

        # -- passes --------------------------------------------------------------
        for pass_name in dr.PASSES:
            self.add_parameter(
                Parameter(
                    name=f"pass_{pass_name}",
                    type="bool",
                    default_value=pass_name in dr.DEFAULT_PASSES,
                    tooltip=f"Estimate the {pass_name} pass. Each pass is a separate full diffusion run.",
                    allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
                )
            )

        # -- sampling ------------------------------------------------------------
        self.add_parameter(
            Parameter(
                name="inference_res",
                type="int",
                default_value=512,
                tooltip=(
                    "Short side (px) for inference. Frames are scaled to cover res x res, keep aspect, "
                    "then each side is rounded UP to /64 (NVIDIA's rule) -- so 16:9 at 512 runs at 960x512. "
                    "The model was trained at 512."
                ),
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
                traits={Slider(min_val=256, max_val=1024)},
            )
        )
        self.add_parameter(
            Parameter(
                name="n_frames",
                type="int",
                default_value=24,
                tooltip="Frames denoised together per chunk (reference: 24). Main VRAM driver along with resolution.",
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
                traits={Slider(min_val=1, max_val=32)},
            )
        )
        self.add_parameter(
            Parameter(
                name="chunk_mode",
                type="str",
                default_value="first",
                tooltip=(
                    "first: only the first n_frames of the clip (NVIDIA's default). "
                    "all: the whole clip, in overlapping chunks cross-faded together."
                ),
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
                traits={Options(choices=CHUNK_MODE_CHOICES)},
            )
        )
        self.add_parameter(
            Parameter(
                name="overlap_n_frames",
                type="int",
                default_value=6,
                tooltip="Frames shared between neighbouring chunks when chunk_mode is 'all' (reference: 6).",
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
            )
        )
        self.add_parameter(
            Parameter(
                name="frame_stride",
                type="int",
                default_value=1,
                tooltip="Use every Nth source frame. NVIDIA's demo extracts at ~6 fps, so 4 for a 24 fps plate gets closer to that.",
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
            )
        )
        self.add_parameter(
            Parameter(
                name="n_steps",
                type="int",
                default_value=20,
                tooltip="Denoising steps (reference: 20).",
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
                traits={Slider(min_val=1, max_val=50)},
            )
        )
        self.add_parameter(
            Parameter(
                name="decode_chunk_size",
                type="int",
                default_value=8,
                tooltip="Frames per VAE decode. Lower uses less VRAM; NVIDIA notes it can slightly hurt temporal consistency.",
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
            )
        )
        self.add_parameter(
            Parameter(
                name="seed",
                type="int",
                default_value=0,
                tooltip="Random seed (reference: 0). Re-applied for every pass and chunk.",
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
            )
        )
        self.add_parameter(
            Parameter(
                name="resize_to_source",
                type="bool",
                default_value=True,
                tooltip="Scale outputs back to the source resolution so they line up with the plate. Off = inference resolution.",
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
            )
        )
        self.add_parameter(
            Parameter(
                name="frames_output_dir",
                type="str",
                default_value="",
                tooltip=(
                    "Optional folder to also write PNG sequences to: <dir>/<pass>/<pass>.####.png. "
                    "Leave empty to output videos only."
                ),
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
            )
        )

        # -- hardware ------------------------------------------------------------
        self.add_parameter(
            Parameter(
                name="device",
                type="str",
                default_value="auto",
                tooltip="auto picks cuda > mps > cpu. NVIDIA only tested CUDA (A100 / RTX 4090).",
                allowed_modes={ParameterMode.PROPERTY},
                traits={Options(choices=DEVICE_CHOICES)},
            )
        )
        self.add_parameter(
            Parameter(
                name="precision",
                type="str",
                default_value="fp16",
                tooltip="fp16 under autocast, as in the reference config. fp32 roughly doubles memory. CPU always runs fp32.",
                allowed_modes={ParameterMode.PROPERTY},
                traits={Options(choices=PRECISION_CHOICES)},
            )
        )
        self.add_parameter(
            Parameter(
                name="cpu_offload",
                type="str",
                default_value="none",
                tooltip=(
                    "CUDA only. none: whole pipeline on GPU (reference). model: move submodules to CPU between "
                    "stages -- for cards under ~24 GB, which NVIDIA doesn't recommend. sequential: lowest VRAM, very slow."
                ),
                allowed_modes={ParameterMode.PROPERTY},
                traits={Options(choices=CPU_OFFLOAD_CHOICES)},
            )
        )
        self.add_parameter(
            Parameter(
                name="model_repo",
                type="str",
                default_value=dr.DEFAULT_REPO,
                tooltip="HuggingFace repo (or local folder) with unet/, vae/ and scheduler/ subfolders.",
                allowed_modes={ParameterMode.PROPERTY},
            )
        )

        self._memory_message = ParameterMessage(
            name="memory_estimate",
            variant="info",
            title="Estimated Memory",
            value="Connect a video to estimate memory use.",
        )
        self.add_node_element(self._memory_message)

        # -- outputs -------------------------------------------------------------
        for pass_name in dr.PASSES:
            self.add_parameter(
                Parameter(
                    name=f"output_{pass_name}",
                    output_type="VideoUrlArtifact",
                    tooltip=f"Estimated {pass_name} pass (empty if the pass is disabled).",
                    allowed_modes={ParameterMode.OUTPUT},
                )
            )
        self.add_parameter(
            Parameter(
                name="preprocessed_video",
                output_type="VideoUrlArtifact",
                tooltip="The resized / strided frames actually fed to the model.",
                allowed_modes={ParameterMode.OUTPUT},
            )
        )
        self.add_parameter(
            Parameter(
                name="frames_folder",
                output_type="str",
                type="str",
                tooltip="Folder the PNG sequences were written to (empty if frames_output_dir is unset).",
                allowed_modes={ParameterMode.OUTPUT},
            )
        )

        self._create_status_parameters(
            result_details_tooltip="Details about the DiffusionRenderer run.",
            result_details_placeholder="Run details appear here after execution.",
        )

    # -- dynamic memory label ----------------------------------------------------

    def after_value_set(self, parameter: Parameter, value: Any) -> None:
        super().after_value_set(parameter, value)
        if parameter.name == "input_video":
            self._video_dims = self._probe_dims(value) if value is not None else None
            self._update_memory_estimate()
        elif parameter.name in ("inference_res", "n_frames"):
            self._update_memory_estimate()

    def _probe_dims(self, video: Any) -> tuple[int, int] | None:
        try:
            import cv2

            path, is_temp = _resolve_local_video_path(video)
            try:
                cap = cv2.VideoCapture(str(path))
                w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cap.release()
            finally:
                if is_temp:
                    path.unlink(missing_ok=True)
            return (w, h) if w > 0 and h > 0 else None
        except Exception as e:  # noqa: BLE001
            logger.info("%s: couldn't probe input video (%s)", self.name, e)
            return None

    def _update_memory_estimate(self) -> None:
        if self._video_dims is None:
            self._memory_message.value = "Connect a video to estimate memory use."
            self._memory_message.variant = "info"
            return
        res = int(self.get_parameter_value("inference_res") or 512)
        n_frames = int(self.get_parameter_value("n_frames") or 24)
        src_w, src_h = self._video_dims
        w, h = dr.inference_size(src_w, src_h, res)
        est = dr.estimate_memory(w, h, n_frames)
        self._memory_message.value = (
            f"{w}x{h} x {n_frames} frames (from {src_w}x{src_h}) → roughly {est.estimated_gb:.0f}+ GB at fp16\n"
            "Linear extrapolation from NVIDIA's one figure (>22 GB at 512x512 x 24) -- treat it as a floor, "
            "not a measurement. fp32 is roughly double."
        )
        self._memory_message.variant = "warning" if est.estimated_gb >= HIGH_MEMORY_WARNING_GB else "info"

    # -- inference ---------------------------------------------------------------

    def process(self) -> AsyncResult:
        self._clear_execution_status()
        yield lambda: self._run()

    def _run(self) -> None:
        try:
            details = self._infer()
            self._set_status_results(was_successful=True, result_details=details)
        except Exception as e:  # noqa: BLE001
            logger.exception("%s: DiffusionRenderer inference failed", self.name)
            self._set_status_results(was_successful=False, result_details=str(e))
            self._handle_failure_exception(e)

    def _infer(self) -> str:
        import time

        import torch

        input_video = self.get_parameter_value("input_video")
        if input_video is None:
            raise ValueError("Missing required 'input_video' input.")

        passes = [p for p in dr.PASSES if self.get_parameter_value(f"pass_{p}")]
        if not passes:
            raise ValueError("No passes enabled -- tick at least one pass_* toggle.")

        res = int(self.get_parameter_value("inference_res") or 512)
        n_frames = max(1, int(self.get_parameter_value("n_frames") or 24))
        chunk_mode = self.get_parameter_value("chunk_mode") or "first"
        overlap = int(self.get_parameter_value("overlap_n_frames") or 0)
        frame_stride = max(1, int(self.get_parameter_value("frame_stride") or 1))
        n_steps = max(1, int(self.get_parameter_value("n_steps") or 20))
        decode_chunk_size = max(1, int(self.get_parameter_value("decode_chunk_size") or 8))
        seed_value = self.get_parameter_value("seed")
        seed = int(seed_value) if seed_value is not None else 0
        resize_to_source = bool(self.get_parameter_value("resize_to_source"))
        frames_output_dir = (self.get_parameter_value("frames_output_dir") or "").strip()
        device = dr.resolve_device(self.get_parameter_value("device") or "auto")
        dtype = dr.resolve_dtype(device, self.get_parameter_value("precision") or "fp16")
        cpu_offload = self.get_parameter_value("cpu_offload") or "none"
        repo = self.get_parameter_value("model_repo") or dr.DEFAULT_REPO

        if device == "cpu":
            logger.warning("%s: running DiffusionRenderer on CPU -- expect this to be extremely slow.", self.name)

        local_path, is_temp = _resolve_local_video_path(input_video)
        out_dir = Path(tempfile.mkdtemp(prefix="diffusion_renderer_"))
        t0 = time.time()
        try:
            # Only decode what 'first' mode will use.
            max_frames = n_frames if chunk_mode == "first" else -1
            frames, fps = dr.read_video_frames(str(local_path), frame_stride=frame_stride, max_frames=max_frames)
            src_h, src_w = frames[0].shape[:2]
            w, h = dr.inference_size(src_w, src_h, res)
            x = dr.resize_frames(frames, w, h)
            del frames

            pipe = self._get_pipeline(repo, device, dtype, cpu_offload)
            results = dr.run_inverse(
                pipe,
                x,
                passes,
                n_frames=n_frames,
                overlap=overlap,
                chunk_mode=chunk_mode,
                n_steps=n_steps,
                seed=seed,
                decode_chunk_size=decode_chunk_size,
                device=device,
                dtype=dtype,
                progress=lambda msg: logger.info("%s: %s", self.name, msg),
            )

            seq_root = None
            if frames_output_dir:
                seq_root = Path(frames_output_dir).expanduser()
                seq_root.mkdir(parents=True, exist_ok=True)

            n_out = 0
            for pass_name in dr.PASSES:
                if pass_name not in results:
                    self.parameter_output_values[f"output_{pass_name}"] = None
                    continue
                frames_out = results[pass_name]
                if resize_to_source:
                    frames_out = dr.resize_back(frames_out, src_w, src_h)
                n_out = frames_out.shape[0]
                vid = out_dir / f"{pass_name}.mp4"
                dr.write_video(frames_out, vid, fps)
                self.parameter_output_values[f"output_{pass_name}"] = _publish_video(vid)
                if seq_root is not None:
                    dr.write_png_sequence(frames_out, seq_root, pass_name)

            pre = out_dir / "preprocessed.mp4"
            dr.write_video(x[:n_out] if n_out else x, pre, fps)
            self.parameter_output_values["preprocessed_video"] = _publish_video(pre)
            self.parameter_output_values["frames_folder"] = str(seq_root) if seq_root else ""

            out_res = f"{src_w}x{src_h}" if resize_to_source else f"{w}x{h}"
            return (
                f"DiffusionRenderer: {len(passes)} pass(es) [{', '.join(passes)}], {n_out} frames, "
                f"inference {w}x{h}, output {out_res}, {device}/{str(dtype).replace('torch.', '')}, "
                f"{time.time() - t0:.1f}s"
            )
        finally:
            if is_temp:
                local_path.unlink(missing_ok=True)
            for f in out_dir.glob("*"):
                f.unlink(missing_ok=True)
            out_dir.rmdir()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                torch.mps.empty_cache()

    def _get_pipeline(self, repo: str, device: str, dtype: Any, cpu_offload: str) -> Any:
        key = (repo, device, str(dtype), cpu_offload)
        cached = _PIPELINE_CACHE.get(key)
        if cached is not None:
            return cached
        _PIPELINE_CACHE.clear()  # single slot: free the old pipeline before loading a new one
        gc.collect()
        pipe = dr.load_pipeline(repo, device, dtype, cpu_offload)
        _PIPELINE_CACHE[key] = pipe
        return pipe


def _resolve_local_video_path(video_artifact: Any) -> tuple[Path, bool]:
    """Local path for a video artifact. Returns (path, is_temp); caller deletes temp files."""
    url = getattr(video_artifact, "value", video_artifact)
    if isinstance(url, (str, os.PathLike)) and not str(url).strip():
        raise ValueError("input_video has no url/value set -- check a video is actually loaded upstream.")
    if isinstance(url, (str, os.PathLike)) and Path(url).is_file():
        return Path(url), False

    from griptape_nodes.files.file import File

    suffix = Path(str(url)).suffix or ".mp4"
    fd, tmp = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    tmp_path = Path(tmp)
    tmp_path.write_bytes(File(str(url)).read_bytes())
    return tmp_path, True


def _publish_video(path: Path) -> VideoUrlArtifact:
    filename = f"{uuid.uuid4()}{path.suffix}"
    url = GriptapeNodes.StaticFilesManager().save_static_file(path.read_bytes(), filename)
    return VideoUrlArtifact(url)
