"""Shared video node for SAM 3.1 (MLX): detect on one frame, then track with the Object Multiplex tracker.

Mirrors the CUDA library's video nodes (same inputs/outputs), with the predictor swapped for
mlx-vlm's SAM 3.1 port:

1. Detect every text prompt on `prompt_frame` (one ViT pass, one DETR pass per prompt).
2. Seed the multiplex tracker with those masks and propagate forward to the last frame.
3. If `prompt_frame` > 0, seed a second tracker from the same detections and propagate backward to frame 0.

Objects that first appear after `prompt_frame` are not picked up, matching the CUDA nodes,
which also only prompt on `prompt_frame`.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from griptape.artifacts import VideoUrlArtifact
from griptape_nodes.exe_types.core_types import NodeError, Parameter, ParameterMode
from griptape_nodes.exe_types.node_types import SuccessFailureNode
from griptape_nodes.exe_types.param_components.huggingface.huggingface_repo_parameter import HuggingFaceRepoParameter
from griptape_nodes.exe_types.param_components.log_parameter import LogParameter
from griptape_nodes.exe_types.param_components.project_file_parameter import ProjectFileParameter
from griptape_nodes.files.file import File
from griptape_nodes.traits.slider import Slider

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import sam31_mlx_common as common  # noqa: E402

logger = logging.getLogger("sam31_mlx")

_PROGRESS_EVERY = 10


class Sam31MlxVideoBase(SuccessFailureNode):
    """Base for the SAM 3.1 MLX video nodes. Subclasses add their prompt parameter."""

    PROMPT_PARAM = "text_prompts"
    DEFAULT_FILENAME = "sam31_mlx_video.mp4"
    TITLE = "SAM 3.1 (MLX) video segmentation"

    def __init__(self, name: str, metadata: dict[Any, Any] | None = None) -> None:
        super().__init__(name, metadata)

        self._model_repo_parameter = HuggingFaceRepoParameter(
            self,
            repo_ids=[common.DEFAULT_REPO],
            parameter_name="model",
        )
        self._model_repo_parameter.add_input_parameters()

        self.add_parameter(
            Parameter(
                name="input_video",
                input_types=["VideoUrlArtifact"],
                type="VideoUrlArtifact",
                tooltip="The input video to segment",
            )
        )

        self._add_prompt_parameter()

        self.add_parameter(
            Parameter(
                name="prompt_frame",
                input_types=["int"],
                type="int",
                default_value=0,
                tooltip="Frame index to apply the prompt(s) on (0 = first frame). Tracking runs forward and backward from here.",
            )
        )

        self.add_parameter(
            Parameter(
                name="score_threshold",
                input_types=["float"],
                type="float",
                default_value=0.5,
                tooltip="Minimum detection confidence on the prompt frame (0.0 to 1.0). Lower it if objects are missed.",
                traits={Slider(min_val=0.0, max_val=1.0)},
            )
        )

        self.add_parameter(
            Parameter(
                name="mask_opacity",
                input_types=["float"],
                type="float",
                default_value=0.4,
                tooltip="Opacity of the mask overlay (0.0 to 1.0)",
                traits={Slider(min_val=0.0, max_val=1.0)},
            )
        )

        self.add_parameter(
            Parameter(
                name="keep_model_loaded",
                input_types=["bool"],
                type="bool",
                default_value=True,
                tooltip="Keep the model in unified memory between runs (faster re-runs). Turn off to free ~2 GB after each run.",
            )
        )

        # Outputs
        self.add_parameter(
            Parameter(
                name="output_masks",
                output_type="list[VideoUrlArtifact]",
                tooltip="List of mask videos as VideoUrlArtifacts (one per segmented object)",
                allowed_modes={ParameterMode.OUTPUT},
            )
        )
        self.add_parameter(
            Parameter(
                name="output_composite",
                output_type="VideoUrlArtifact",
                tooltip="Composite video with all masks overlaid",
                allowed_modes={ParameterMode.OUTPUT},
            )
        )
        self.add_parameter(
            Parameter(
                name="object_labels",
                output_type="list[str]",
                tooltip="One unique label per mask video, in the same order (e.g. ['car', 'car_2', 'person']). Wire into Cryptomatte Compiler 'items'.",
                allowed_modes={ParameterMode.OUTPUT},
            )
        )
        self.add_parameter(
            Parameter(
                name="num_frames_processed",
                output_type="int",
                tooltip="Number of frames processed",
                allowed_modes={ParameterMode.OUTPUT},
            )
        )
        self.add_parameter(
            Parameter(
                name="num_objects_found",
                output_type="int",
                tooltip="Number of objects segmented",
                allowed_modes={ParameterMode.OUTPUT},
            )
        )

        self.log_params = LogParameter(self)
        self.log_params.add_output_parameters()

        self._create_status_parameters(
            result_details_tooltip="Details about the video segmentation operation result",
            result_details_placeholder="Segmentation results will appear here.",
        )

        self._output_file = ProjectFileParameter(
            node=self,
            name="output_file",
            default_filename=self.DEFAULT_FILENAME,
        )
        self._output_file.add_parameter()

    # ---- Subclass hooks ----

    def _add_prompt_parameter(self) -> None:
        raise NotImplementedError

    def _get_prompts(self) -> list[str]:
        return common.parse_prompts(self.get_parameter_value(self.PROMPT_PARAM))

    # ---- Validation ----

    def validate_before_node_run(self) -> list[Exception] | None:
        errors: list[Exception] = []

        platform_error = common.platform_error()
        if platform_error:
            errors.append(platform_error)

        model_errors = self._model_repo_parameter.validate_before_node_run()
        if model_errors:
            errors.extend(model_errors)

        if not self._get_prompts():
            errors.append(ValueError("Text prompt cannot be empty. Please provide a description of what to segment."))

        return errors if errors else None

    # ---- Run ----

    async def aprocess(self) -> None:
        await self._process()

    async def _process(self) -> None:
        self._clear_execution_status()
        temp_dir: Path | None = None

        try:
            input_video_artifact = self.get_parameter_value("input_video")
            prompts = self._get_prompts()
            prompt_frame = int(self.get_parameter_value("prompt_frame") or 0)
            threshold = float(self.get_parameter_value("score_threshold"))
            mask_opacity = float(self.get_parameter_value("mask_opacity"))
            keep_loaded = bool(self.get_parameter_value("keep_model_loaded"))

            if not input_video_artifact:
                error_details = "No input video provided"
                self._set_status_results(was_successful=False, result_details=f"FAILURE: {error_details}")
                self._handle_failure_exception(ValueError(error_details))
                return

            self.log_params.append_to_logs(f"Starting {self.TITLE}...\n")
            self.log_params.append_to_logs(f"Text prompts ({len(prompts)}): {prompts}\n")

            temp_dir = Path(tempfile.mkdtemp(prefix="sam31_mlx_"))
            frames_dir = temp_dir / "frames"
            frames_dir.mkdir()

            self.log_params.append_to_logs("Extracting video frames...\n")
            fps, frame_count = await asyncio.to_thread(self._extract_frames, input_video_artifact, frames_dir)
            self.log_params.append_to_logs(f"Extracted {frame_count} frames at {fps:.2f} FPS\n")
            if frame_count == 0:
                raise NodeError(
                    "No frames could be read from the input video. "
                    "Its codec may not be supported; re-encode it as an H.264 MP4 and try again."
                )

            if prompt_frame < 0 or prompt_frame >= frame_count:
                prompt_frame = 0
                self.log_params.append_to_logs("Prompt frame adjusted to 0 (was out of range)\n")

            repo_id, revision = self._model_repo_parameter.get_repo_revision()

            composite_dir = temp_dir / "composite_frames"
            composite_dir.mkdir()
            mask_frame_dirs, labels = await common.run_on_mlx_thread(
                self._run_tracking,
                repo_id,
                revision,
                frames_dir,
                frame_count,
                prompts,
                prompt_frame,
                threshold,
                keep_loaded,
                temp_dir,
                composite_dir,
                mask_opacity,
            )

            self.log_params.append_to_logs("Creating output videos...\n")
            mask_artifacts = []
            for obj_idx, mask_frames_dir in enumerate(mask_frame_dirs):
                mask_video_path = temp_dir / f"mask_{obj_idx}.mp4"
                await self._encode_video(mask_frames_dir, mask_video_path, fps)
                mask_artifacts.append(self._video_to_artifact(mask_video_path))
                self.log_params.append_to_logs(f"Created mask video {obj_idx + 1} ({labels[obj_idx]})\n")

            composite_video_path = temp_dir / "composite.mp4"
            await self._encode_video(composite_dir, composite_video_path, fps)
            composite_artifact = self._video_to_artifact(composite_video_path)

            self.set_parameter_value("output_masks", mask_artifacts)
            self.set_parameter_value("output_composite", composite_artifact)
            self.set_parameter_value("object_labels", labels)
            self.set_parameter_value("num_frames_processed", frame_count)
            self.set_parameter_value("num_objects_found", len(mask_artifacts))

            self.parameter_output_values["output_masks"] = mask_artifacts
            self.parameter_output_values["output_composite"] = composite_artifact
            self.parameter_output_values["object_labels"] = labels
            self.parameter_output_values["num_frames_processed"] = frame_count
            self.parameter_output_values["num_objects_found"] = len(mask_artifacts)

            self.log_params.append_to_logs(f"{self.TITLE} complete!\n")
            success_details = (
                f"{self.TITLE} completed successfully\n"
                f"Text prompts: {', '.join(prompts)}\n"
                f"Frames processed: {frame_count}\n"
                f"Objects found: {len(mask_artifacts)} ({', '.join(labels)})"
            )
            self._set_status_results(was_successful=True, result_details=f"SUCCESS: {success_details}")

        except Exception as e:
            error_msg = f"Error during {self.TITLE}: {e!s}"
            self.log_params.append_to_logs(f"{error_msg}\n")
            logger.error(error_msg, exc_info=True)
            failure_details = f"{self.TITLE} failed\nError: {e!s}\nException type: {type(e).__name__}"
            self._set_status_results(was_successful=False, result_details=f"FAILURE: {failure_details}")
            self._handle_failure_exception(e)

        finally:
            if temp_dir and temp_dir.exists():
                try:
                    shutil.rmtree(temp_dir)
                except Exception as cleanup_error:
                    logger.warning(f"Failed to clean up temp directory: {cleanup_error}")

    # ---- Tracking (worker thread) ----

    def _run_tracking(  # noqa: PLR0913
        self,
        repo_id: str,
        revision: str | None,
        frames_dir: Path,
        frame_count: int,
        prompts: list[str],
        prompt_frame: int,
        threshold: float,
        keep_loaded: bool,
        temp_dir: Path,
        composite_dir: Path,
        opacity: float,
    ) -> tuple[list[Path], list[str]]:
        import cv2
        import mlx.core as mx
        from PIL import Image

        common.ensure_vendor_on_path()
        from mlx_vlm.models.sam3_1.generate import (
            Sam3Predictor,
            _detect_with_backbone,
            _get_backbone_features,
            _init_tracker_state,
            _propagate_tracker,
        )

        log = self.log_params.append_to_logs
        loaded = None
        try:
            loaded = common.load_sam31(repo_id, revision, log, use_cache=keep_loaded)
            model, processor = loaded.model, loaded.processor
            processor.image_size = common.NATIVE_RESOLUTION
            predictor = Sam3Predictor(model, processor, score_threshold=threshold)

            def read_frame(idx: int):
                frame_bgr = cv2.imread(str(frames_dir / f"{idx:06d}.jpg"))
                if frame_bgr is None:
                    return None, None, None
                pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
                pixel_values = mx.array(processor.preprocess_image(pil)["pixel_values"])
                return frame_bgr, pil.size, _get_backbone_features(model, pixel_values)

            with common.wired_limit(model):
                frame_bgr, image_size, backbone = read_frame(prompt_frame)
                if frame_bgr is None:
                    raise NodeError(f"Could not read prompt frame {prompt_frame}.")

                log(f"Detecting {prompts} on frame {prompt_frame}...\n")
                detection = _detect_with_backbone(predictor, backbone, prompts, image_size, threshold)
                num_objects = len(detection.scores)
                if num_objects == 0:
                    quoted_prompts = ", ".join(f"'{prompt}'" for prompt in prompts)
                    raise NodeError(
                        f"No objects matched {quoted_prompts} on frame {prompt_frame}. "
                        "Try a simpler noun, a lower score threshold or a different prompt frame.",
                        fields={self.PROMPT_PARAM: ", ".join(prompts), "prompt_frame": prompt_frame},
                    )

                raw_labels = list(detection.labels) if detection.labels else [prompts[0]] * num_objects
                labels = common.unique_labels(raw_labels)
                for label, score in zip(labels, detection.scores, strict=False):
                    log(f"  {label}: score={float(score):.3f}\n")
                log(f"Total objects to track: {num_objects}\n")

                writer = _MaskFrameWriter(temp_dir, composite_dir, num_objects, opacity)
                writer.write(prompt_frame, frame_bgr, detection.masks)
                seed_masks = list(detection.masks)

                passes = [("forward", range(prompt_frame + 1, frame_count))]
                if prompt_frame > 0:
                    passes.append(("backward", range(prompt_frame - 1, -1, -1)))

                done = 1
                for direction, indices in passes:
                    if len(indices) == 0:
                        continue
                    log(f"Propagating {direction} (Object Multiplex, {len(indices)} frames)...\n")
                    state = _init_tracker_state(model, backbone, seed_masks)
                    for step, idx in enumerate(indices, start=1):
                        frame_bgr, image_size, frame_backbone = read_frame(idx)
                        if frame_bgr is None:
                            writer.write_blank(idx)
                            continue
                        tracked = _propagate_tracker(
                            model, state, frame_backbone, step, num_objects, image_size, run_mem_encoder=True
                        )
                        writer.write(idx, frame_bgr, tracked.masks)
                        done += 1
                        if done % _PROGRESS_EVERY == 0:
                            log(f"  {done}/{frame_count} frames\n")

                return writer.mask_dirs, labels
        finally:
            common.release_model(loaded, keep_cached=keep_loaded)

    # ---- IO helpers (same behaviour as the CUDA nodes) ----

    def _extract_frames(self, video_artifact: Any, output_dir: Path) -> tuple[float, int]:
        import cv2

        video_url = video_artifact["value"] if isinstance(video_artifact, dict) else video_artifact.value
        video_data = File(video_url).read_bytes()

        temp_video = output_dir.parent / "input_video.mp4"
        temp_video.write_bytes(video_data)

        cap = cv2.VideoCapture(str(temp_video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            cv2.imwrite(str(output_dir / f"{frame_count:06d}.jpg"), frame)
            frame_count += 1
        cap.release()
        return fps, frame_count

    async def _encode_video(self, frames_dir: Path, output_path: Path, fps: float) -> None:
        frame_files = sorted(frames_dir.glob("*.jpg"))
        if not frame_files:
            raise ValueError("No frames to encode")

        ffmpeg_path, _ = self._get_ffmpeg_paths()
        process = await asyncio.create_subprocess_exec(
            ffmpeg_path,
            "-framerate",
            str(fps),
            "-i",
            str(frames_dir / "%06d.jpg"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-y",
            str(output_path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await process.communicate()
        if process.returncode != 0:
            error_message = stderr.decode() if stderr else "Unknown error"
            raise RuntimeError(f"ffmpeg encoding failed: {error_message}")

    def _get_ffmpeg_paths(self) -> tuple[str, str]:
        import static_ffmpeg

        try:
            return static_ffmpeg.run.get_or_fetch_platform_executables_else_raise()
        except Exception as e:
            msg = f"FFmpeg not found. Please ensure static-ffmpeg is properly installed. Error: {e!s}"
            raise ValueError(msg) from e

    def _video_to_artifact(self, video_path: Path) -> VideoUrlArtifact:
        saved = self._output_file.build_file().write_bytes(video_path.read_bytes())
        return VideoUrlArtifact(value=saved.location)


class _MaskFrameWriter:
    """Writes per-object white-on-black mask frames plus a colour composite, frame by frame."""

    def __init__(self, temp_dir: Path, composite_dir: Path, num_objects: int, opacity: float) -> None:
        self.composite_dir = composite_dir
        self.opacity = opacity
        self.num_objects = num_objects
        self.mask_dirs = []
        for obj_idx in range(num_objects):
            mask_dir = temp_dir / f"mask_frames_{obj_idx}"
            mask_dir.mkdir()
            self.mask_dirs.append(mask_dir)
        self._shape: tuple[int, ...] | None = None

    def write(self, frame_idx: int, frame: Any, masks: Any) -> None:
        import cv2
        import numpy as np

        self._shape = frame.shape
        overlay = frame.copy()
        masks = np.asarray(masks)
        if masks.ndim == 2:
            masks = masks[np.newaxis, ...]

        for obj_idx in range(self.num_objects):
            mask_frame = np.zeros_like(frame)
            if obj_idx < len(masks) and masks[obj_idx].size:
                mask = masks[obj_idx]
                if mask.shape[:2] != frame.shape[:2]:
                    mask = cv2.resize(mask.astype(np.float32), (frame.shape[1], frame.shape[0])) > 0.5
                mask = mask > 0
                mask_frame[mask] = (255, 255, 255)
                overlay[mask] = common.MASK_COLORS[obj_idx % len(common.MASK_COLORS)]
            cv2.imwrite(str(self.mask_dirs[obj_idx] / f"{frame_idx:06d}.jpg"), mask_frame)

        composite = cv2.addWeighted(frame, 1 - self.opacity, overlay, self.opacity, 0)
        cv2.imwrite(str(self.composite_dir / f"{frame_idx:06d}.jpg"), composite)

    def write_blank(self, frame_idx: int) -> None:
        import cv2
        import numpy as np

        blank = np.zeros(self._shape or (480, 640, 3), dtype=np.uint8)
        for mask_dir in self.mask_dirs:
            cv2.imwrite(str(mask_dir / f"{frame_idx:06d}.jpg"), blank)
        cv2.imwrite(str(self.composite_dir / f"{frame_idx:06d}.jpg"), blank)
