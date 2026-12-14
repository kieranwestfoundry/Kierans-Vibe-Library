"""LTX-2.3 MLX Generate: text/image-to-video from an LTX-2.3 MLX Pipeline Builder.

Takes the builder's `pipeline` config, reuses the cached pipeline (or builds it),
and runs generate_and_save on the shared MLX thread. Optional `image` anchors
frame 0 (I2V) at strength 1.0, which is the uncontrolled video-to-video test path:
restyled keyframe in, camera move described in the prompt.
"""

from __future__ import annotations

import logging
import os
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from griptape.artifacts import VideoUrlArtifact
from griptape_nodes.exe_types.core_types import Parameter, ParameterMode
from griptape_nodes.exe_types.node_types import AsyncResult, SuccessFailureNode
from griptape_nodes.retained_mode.griptape_nodes import GriptapeNodes
from griptape_nodes.traits.slider import Slider
from griptape_nodes.traits.options import Options

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import ltx_mlx_common as common  # noqa: E402

logger = logging.getLogger("vibe_nodes_library.ltxMlx")


def _image_to_temp_file(image_artifact: Any) -> Path:
    """Write an ImageArtifact / ImageUrlArtifact to a temp file the pipeline can read."""
    value = getattr(image_artifact, "value", image_artifact)
    if isinstance(value, (bytes, bytearray)):
        data = bytes(value)
        suffix = "." + (getattr(image_artifact, "format", None) or "png")
    else:
        url = str(value).strip()
        if not url:
            raise ValueError("Connected image has no url/value.")
        if Path(url).is_file():
            return Path(url)
        from griptape_nodes.files.file import File

        data = File(url).read_bytes()
        suffix = Path(url.split("?")[0]).suffix or ".png"
    fd, tmp = tempfile.mkstemp(prefix="ltx_mlx_img_", suffix=suffix)
    os.close(fd)
    Path(tmp).write_bytes(data)
    return Path(tmp)


def _video_to_file(video: Any, dest_dir: Path) -> Path:
    """VideoUrlArtifact / bytes / path string -> a file ffmpeg can read. Local files are used in place."""
    value = getattr(video, "value", video)
    if isinstance(value, (bytes, bytearray)):
        dest = dest_dir / "ltx_mlx_control.mp4"
        dest.write_bytes(bytes(value))
        return dest
    src = str(value).strip()
    if not src:
        raise ValueError("control_video is empty.")
    local = Path(src).expanduser()
    if local.is_file():
        return local
    from griptape_nodes.files.file import File

    dest = dest_dir / ("ltx_mlx_control" + (Path(src.split("?")[0]).suffix or ".mp4"))
    dest.write_bytes(File(src).read_bytes())
    return dest


class LTXMLXGenerateNode(SuccessFailureNode):
    """Generates video (+ optional audio) with LTX-2.3 on MLX."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)

        self.add_parameter(
            Parameter(
                name="pipeline",
                input_types=[common.PIPELINE_TYPE],
                type=common.PIPELINE_TYPE,
                tooltip="From LTX-2.3 MLX Pipeline Builder.",
                allowed_modes={ParameterMode.INPUT},
            )
        )
        self.add_parameter(
            Parameter(
                name="prompt",
                type="str",
                default_value="",
                tooltip="One flowing paragraph: shot, camera move, subject, light, sound.",
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
                ui_options={"multiline": True},
            )
        )
        self.add_parameter(
            Parameter(
                name="negative_prompt",
                type="str",
                default_value="",
                tooltip="CFG modes only (two_stage / two_stage_hq / one_stage). Ignored in distilled mode.",
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
                ui_options={"multiline": True},
            )
        )
        self.add_parameter(
            Parameter(
                name="image",
                input_types=["ImageArtifact", "ImageUrlArtifact"],
                type="ImageUrlArtifact",
                default_value=None,
                tooltip="Optional first-frame anchor (I2V, frame 0, strength 1.0).",
                allowed_modes={ParameterMode.INPUT},
            )
        )
        self.add_parameter(
            Parameter(
                name="control_video",
                input_types=["VideoUrlArtifact", "str"],
                type="VideoUrlArtifact",
                default_value=None,
                tooltip=(
                    "ic_lora mode: control video (depth, canny or pose render). Needs at least num_frames frames "
                    "at the output frame rate. A local file path string also works."
                ),
                allowed_modes={ParameterMode.INPUT},
            )
        )
        self.add_parameter(
            Parameter(
                name="control_strength",
                type="float",
                default_value=1.0,
                tooltip="ic_lora mode: strength of the control video conditioning.",
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
                traits={Slider(min_val=0.0, max_val=1.0)},
            )
        )
        self.add_parameter(
            Parameter(
                name="ic_lora_stages",
                type="str",
                default_value=common.IC_LORA_STAGES[0],
                tooltip=(
                    "ic_lora mode. upsample_refine: half-res gen + control-aware refine (recommended). "
                    "two_stage: upstream default, refine drops the control. single_stage: full res, heaviest."
                ),
                allowed_modes={ParameterMode.PROPERTY},
                traits={Options(choices=common.IC_LORA_STAGES)},
            )
        )
        self.add_parameter(
            Parameter(
                name="width",
                type="int",
                default_value=576,
                tooltip="Snapped to a multiple of 64 (32 in one_stage).",
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
            )
        )
        self.add_parameter(
            Parameter(
                name="height",
                type="int",
                default_value=320,
                tooltip="Snapped to a multiple of 64 (32 in one_stage).",
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
            )
        )
        self.add_parameter(
            Parameter(
                name="num_frames",
                type="int",
                default_value=97,
                tooltip="Floored to 8k+1. 97 = 4 s at 24 fps; longer needs more RAM.",
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
                traits={Slider(min_val=9, max_val=257)},
            )
        )
        self.add_parameter(
            Parameter(
                name="frame_rate",
                type="float",
                default_value=24.0,
                tooltip="Output frame rate.",
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
            )
        )
        self.add_parameter(
            Parameter(
                name="seed",
                type="int",
                default_value=42,
                tooltip="Random seed.",
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
            )
        )
        self.add_parameter(
            Parameter(
                name="generate_audio",
                type="bool",
                default_value=True,
                tooltip="LTX-2.3 generates synced audio. Off skips the audio decoder (less RAM).",
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
            )
        )
        self.add_parameter(
            Parameter(
                name="output_video",
                output_type="VideoUrlArtifact",
                tooltip="Generated video.",
                allowed_modes={ParameterMode.OUTPUT},
            )
        )

        self._create_status_parameters(
            result_details_tooltip="Run log.",
            result_details_placeholder="Run details appear here after execution.",
        )

    def validate_before_node_run(self) -> list[Exception] | None:
        errors: list[Exception] = []
        if not common.is_apple_silicon():
            errors.append(RuntimeError(f"{self.name}: LTX-2.3 MLX needs an Apple Silicon Mac."))
        if not isinstance(self.get_parameter_value("pipeline"), dict):
            errors.append(ValueError(f"{self.name}: connect an LTX-2.3 MLX Pipeline Builder to 'pipeline'."))
        if not (self.get_parameter_value("prompt") or "").strip():
            errors.append(ValueError(f"{self.name}: prompt is empty."))
        cfg = self.get_parameter_value("pipeline")
        if isinstance(cfg, dict) and cfg.get("mode") == "ic_lora" and not self.get_parameter_value("control_video"):
            errors.append(ValueError(f"{self.name}: ic_lora mode needs a control_video (depth / canny / pose)."))
        return errors or None

    def process(self) -> AsyncResult:
        self._clear_execution_status()
        yield lambda: self._run()

    def _run(self) -> None:
        lines: list[str] = []

        def log(msg: str) -> None:
            lines.append(msg)
            logger.info("%s: %s", self.name, msg)

        try:
            self._generate(log)
            self._set_status_results(was_successful=True, result_details="\n".join(lines))
        except Exception as e:  # noqa: BLE001
            logger.exception("%s: LTX-2.3 MLX generation failed", self.name)
            lines.append(f"FAILED: {type(e).__name__}: {e}")
            import traceback  # debug: show the traceback in the node output, not only the engine log
            lines.append(traceback.format_exc().rstrip())
            self._set_status_results(was_successful=False, result_details="\n".join(lines))
            self._handle_failure_exception(e)

    def _ic_lora_kwargs(self, kwargs: dict, out_dir: Path, log) -> dict:
        """Map the T2V/I2V kwargs onto ICLoraPipeline.generate_and_save."""
        control = _video_to_file(self.get_parameter_value("control_video"), out_dir)
        strength = self.get_parameter_value("control_strength")
        strength = float(1.0 if strength is None else strength)
        stages = self.get_parameter_value("ic_lora_stages") or common.IC_LORA_STAGES[0]

        out = {k: v for k, v in kwargs.items() if k not in ("image", "negative_prompt")}
        out["video_conditioning"] = [(str(control), strength)]
        if "image" in kwargs:  # style keyframe on frame 0
            out["images"] = [(kwargs["image"], 0, 1.0)]
        if "negative_prompt" in kwargs:
            log("Negative prompt ignored: ic_lora runs the distilled transformer without CFG.")
        if stages == "upsample_refine":
            out.update(upsample_only=True, refine_steps=3)
        elif stages == "single_stage":
            out["single_stage"] = True
        log(f"IC-LoRA: control {control.name} @ {strength:.2f}, stages={stages}.")
        return out

    def _generate(self, log) -> None:
        cfg = self.get_parameter_value("pipeline")
        mode = cfg["mode"]
        pipe = common.get_or_build_pipeline(cfg, log)

        prompt = self.get_parameter_value("prompt").strip()
        negative = (self.get_parameter_value("negative_prompt") or "").strip()
        req_w = int(self.get_parameter_value("width") or 576)
        req_h = int(self.get_parameter_value("height") or 320)
        req_f = int(self.get_parameter_value("num_frames") or 97)
        width, height = common.snap_dims(req_w, req_h, mode)
        num_frames = common.snap_frames(req_f)
        frame_rate = float(self.get_parameter_value("frame_rate") or 24.0)
        seed = int(self.get_parameter_value("seed") or 0)
        generate_audio = bool(self.get_parameter_value("generate_audio"))

        if (width, height) != (req_w, req_h):
            log(f"Resolution snapped {req_w}x{req_h} -> {width}x{height}.")
        if num_frames != req_f:
            log(f"Frames snapped {req_f} -> {num_frames} (8k+1).")
        if negative and mode == "distilled":
            log("Negative prompt ignored: distilled mode runs without CFG.")
            negative = ""

        image_art = self.get_parameter_value("image")
        image_path: Path | None = None
        temp_image = False
        if image_art is not None:
            image_path = _image_to_temp_file(image_art)
            temp_image = image_path.name.startswith("ltx_mlx_img_")
            log(f"I2V anchor: frame 0 <- {image_path.name}")

        out_dir = Path(tempfile.mkdtemp(prefix="ltx_mlx_out_"))
        out_path = out_dir / f"ltx23_{cfg['config_hash']}_{seed}.mp4"

        kwargs: dict[str, Any] = dict(
            prompt=prompt,
            output_path=str(out_path),
            height=height,
            width=width,
            num_frames=num_frames,
            frame_rate=frame_rate,
            seed=seed,
        )
        if image_path is not None:
            kwargs["image"] = str(image_path)
        if negative:
            kwargs["negative_prompt"] = negative
        if mode == "ic_lora":
            kwargs = self._ic_lora_kwargs(kwargs, out_dir, log)

        def _do() -> None:
            pipe.generate_audio = generate_audio
            pipe.generate_and_save(**kwargs)

        log(f"Generating {width}x{height}, {num_frames} frames @ {frame_rate} fps, mode={mode}, seed={seed}...")
        t0 = time.time()
        try:
            common.ensure_ffmpeg_on_path()
            common.run_on_mlx_thread(_do)
            log(f"Done in {time.time() - t0:.0f} s.")
            filename = f"{uuid.uuid4()}.mp4"
            url = GriptapeNodes.StaticFilesManager().save_static_file(out_path.read_bytes(), filename)
            self.parameter_output_values["output_video"] = VideoUrlArtifact(url)
        finally:
            if temp_image and image_path is not None:
                image_path.unlink(missing_ok=True)
            for f in out_dir.glob("*"):
                f.unlink(missing_ok=True)
            out_dir.rmdir()
