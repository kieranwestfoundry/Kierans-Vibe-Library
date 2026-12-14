"""SAM3.1 Segment Image (MLX): clone of the CUDA 'SAM3 Segment Image' node for Apple Silicon."""

from __future__ import annotations

import asyncio
import logging
import sys
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from griptape.artifacts import ImageArtifact, ImageUrlArtifact
from griptape_nodes.exe_types.core_types import Parameter, ParameterMode
from griptape_nodes.exe_types.node_types import SuccessFailureNode
from griptape_nodes.exe_types.param_components.huggingface.huggingface_repo_parameter import HuggingFaceRepoParameter
from griptape_nodes.exe_types.param_components.log_parameter import LogParameter
from griptape_nodes.exe_types.param_components.project_file_parameter import ProjectFileParameter
from griptape_nodes.files.file import File
from griptape_nodes.traits.slider import Slider
from PIL import Image

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import sam31_mlx_common as common  # noqa: E402

logger = logging.getLogger("sam31_mlx")


class Sam31MlxSegmentImage(SuccessFailureNode):
    """Segment objects matching a text prompt in an image with SAM 3.1, on MLX."""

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
                name="input_image",
                input_types=["ImageArtifact", "ImageUrlArtifact"],
                type="ImageArtifact",
                tooltip="The input image to segment",
            )
        )
        self.add_parameter(
            Parameter(
                name="text_prompt",
                input_types=["str"],
                type="str",
                default_value="",
                tooltip="Text prompt describing what to segment (e.g., 'person', 'car', 'dog')",
            )
        )
        self.add_parameter(
            Parameter(
                name="max_masks",
                input_types=["int"],
                type="int",
                default_value=10,
                tooltip="Maximum number of masks to return",
                traits={Slider(min_val=1, max_val=100)},
            )
        )
        self.add_parameter(
            Parameter(
                name="score_threshold",
                input_types=["float"],
                type="float",
                default_value=0.5,
                tooltip="Minimum confidence score for masks (0.0 to 1.0)",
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

        self.add_parameter(
            Parameter(
                name="output_masks",
                output_type="list[ImageUrlArtifact]",
                tooltip="List of segmentation masks as ImageUrlArtifacts",
                allowed_modes={ParameterMode.OUTPUT},
            )
        )
        self.add_parameter(
            Parameter(
                name="output_composite",
                output_type="ImageUrlArtifact",
                tooltip="Composite image with all masks overlaid",
                allowed_modes={ParameterMode.OUTPUT},
            )
        )
        self.add_parameter(
            Parameter(
                name="num_masks_found",
                output_type="int",
                tooltip="Number of masks found",
                allowed_modes={ParameterMode.OUTPUT},
            )
        )

        self.log_params = LogParameter(self)
        self.log_params.add_output_parameters()

        self._create_status_parameters(
            result_details_tooltip="Details about the segmentation operation result",
            result_details_placeholder="Segmentation results will appear here.",
        )

        self._output_file = ProjectFileParameter(
            node=self,
            name="output_file",
            default_filename="segmented_image.png",
        )
        self._output_file.add_parameter()

    def validate_before_node_run(self) -> list[Exception] | None:
        errors: list[Exception] = []

        platform_error = common.platform_error()
        if platform_error:
            errors.append(platform_error)

        model_errors = self._model_repo_parameter.validate_before_node_run()
        if model_errors:
            errors.extend(model_errors)

        text_prompt = self.get_parameter_value("text_prompt")
        if not text_prompt or text_prompt.strip() == "":
            errors.append(ValueError("Text prompt cannot be empty. Please provide a description of what to segment."))

        return errors if errors else None

    async def aprocess(self) -> None:
        await self._process()

    async def _process(self) -> None:
        self._clear_execution_status()
        text_prompt = None

        try:
            input_image_artifact = self.get_parameter_value("input_image")
            text_prompt = self.get_parameter_value("text_prompt").strip()
            max_masks = int(self.get_parameter_value("max_masks"))
            score_threshold = float(self.get_parameter_value("score_threshold"))
            keep_loaded = bool(self.get_parameter_value("keep_model_loaded"))

            if not input_image_artifact:
                error_details = "No input image provided"
                self._set_status_results(was_successful=False, result_details=f"FAILURE: {error_details}")
                self._handle_failure_exception(ValueError(error_details))
                return

            self.log_params.append_to_logs("Starting SAM 3.1 (MLX) segmentation...\n")
            self.log_params.append_to_logs(f"Text prompt: {text_prompt}\n")

            input_image = self._artifact_to_pil(input_image_artifact)
            self.log_params.append_to_logs(f"Image size: {input_image.size}\n")

            repo_id, revision = self._model_repo_parameter.get_repo_revision()
            masks, scores = await common.run_on_mlx_thread(
                self._segment, repo_id, revision, input_image, text_prompt, score_threshold, keep_loaded
            )

            # Highest score first, then cap (the CUDA node keeps model order; MLX returns NMS order).
            order = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)
            order = [i for i in order if float(scores[i]) >= score_threshold][:max_masks]
            filtered_masks = [masks[i] for i in order]
            filtered_scores = [float(scores[i]) for i in order]

            num_found = len(filtered_masks)
            self.log_params.append_to_logs(f"Found {num_found} masks with score >= {score_threshold}\n")

            mask_artifacts = []
            for i, mask in enumerate(filtered_masks):
                mask_artifacts.append(self._pil_to_artifact(self._mask_to_image(mask)))
                self.log_params.append_to_logs(f"Mask {i + 1}: score={filtered_scores[i]:.3f}\n")

            composite_artifact = self._pil_to_artifact(self._create_composite(input_image, filtered_masks))

            self.set_parameter_value("output_masks", mask_artifacts)
            self.set_parameter_value("output_composite", composite_artifact)
            self.set_parameter_value("num_masks_found", num_found)

            self.parameter_output_values["output_masks"] = mask_artifacts
            self.parameter_output_values["output_composite"] = composite_artifact
            self.parameter_output_values["num_masks_found"] = num_found

            self.log_params.append_to_logs("Segmentation complete!\n")
            success_details = (
                f"Segmentation completed successfully\n"
                f"Text prompt: {text_prompt}\n"
                f"Masks found: {num_found}\n"
                f"Score threshold: {score_threshold}"
            )
            self._set_status_results(was_successful=True, result_details=f"SUCCESS: {success_details}")

        except Exception as e:
            error_msg = f"Error during segmentation: {e!s}"
            self.log_params.append_to_logs(f"{error_msg}\n")
            logger.error(error_msg, exc_info=True)
            failure_details = (
                f"Segmentation failed\n"
                f"Text prompt: {text_prompt or 'N/A'}\n"
                f"Error: {e!s}\n"
                f"Exception type: {type(e).__name__}"
            )
            self._set_status_results(was_successful=False, result_details=f"FAILURE: {failure_details}")
            self._handle_failure_exception(e)

    def _segment(
        self,
        repo_id: str,
        revision: str | None,
        image: Image.Image,
        text_prompt: str,
        score_threshold: float,
        keep_loaded: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        common.ensure_vendor_on_path()
        from mlx_vlm.models.sam3_1.generate import Sam3Predictor, predict_multi

        loaded = None
        try:
            loaded = common.load_sam31(repo_id, revision, self.log_params.append_to_logs, use_cache=keep_loaded)
            loaded.processor.image_size = common.NATIVE_RESOLUTION
            predictor = Sam3Predictor(loaded.model, loaded.processor, score_threshold=score_threshold)
            self.log_params.append_to_logs(f"Segmenting '{text_prompt}'...\n")
            with common.wired_limit(loaded.model):
                result = predict_multi(predictor, image, [text_prompt], score_threshold=score_threshold)
            return np.asarray(result.masks), np.asarray(result.scores)
        finally:
            common.release_model(loaded, keep_cached=keep_loaded)

    # ---- Image helpers (same behaviour as the CUDA node) ----

    def _artifact_to_pil(self, artifact: ImageArtifact | ImageUrlArtifact | dict) -> Image.Image:
        if isinstance(artifact, dict):
            if "value" in artifact:
                value = artifact["value"]
                if isinstance(value, str):
                    return Image.open(BytesIO(File(value).read_bytes())).convert("RGB")
                if isinstance(value, bytes):
                    return Image.open(BytesIO(value)).convert("RGB")
            raise ValueError(f"Unsupported dict format: {artifact.keys()}")
        if isinstance(artifact, ImageUrlArtifact):
            return Image.open(BytesIO(File(artifact.value).read_bytes())).convert("RGB")
        if isinstance(artifact, ImageArtifact):
            if hasattr(artifact, "value") and isinstance(artifact.value, bytes):
                return Image.open(BytesIO(artifact.value)).convert("RGB")
            if hasattr(artifact, "to_bytes"):
                return Image.open(BytesIO(artifact.to_bytes())).convert("RGB")
            return Image.open(BytesIO(bytes(artifact.value))).convert("RGB")
        raise ValueError(f"Unsupported artifact type: {type(artifact)}")

    def _pil_to_artifact(self, image: Image.Image) -> ImageUrlArtifact:
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        saved = self._output_file.build_file().write_bytes(buffer.getvalue())
        return ImageUrlArtifact(value=saved.location)

    def _mask_to_image(self, mask: Any) -> Image.Image:
        mask = np.asarray(mask)
        if mask.ndim > 2:
            mask = mask.squeeze()
        mask_uint8 = ((mask > 0) * 255).astype(np.uint8)
        return Image.fromarray(mask_uint8, mode="L").convert("RGB")

    def _create_composite(self, original: Image.Image, masks: list) -> Image.Image:
        composite = original.copy().convert("RGBA")
        colors = [
            (255, 0, 0, 100),
            (0, 255, 0, 100),
            (0, 0, 255, 100),
            (255, 255, 0, 100),
            (255, 0, 255, 100),
            (0, 255, 255, 100),
            (255, 128, 0, 100),
            (128, 0, 255, 100),
        ]
        for i, mask in enumerate(masks):
            mask = np.asarray(mask)
            if mask.ndim > 2:
                mask = mask.squeeze()
            if mask.shape[:2] != (composite.size[1], composite.size[0]):
                mask_img = Image.fromarray(((mask > 0) * 255).astype(np.uint8))
                mask_img = mask_img.resize(composite.size, Image.Resampling.NEAREST)
                mask = np.array(mask_img) > 128
            else:
                mask = mask > 0
            overlay_array = np.zeros((composite.size[1], composite.size[0], 4), dtype=np.uint8)
            overlay_array[mask] = colors[i % len(colors)]
            composite = Image.alpha_composite(composite, Image.fromarray(overlay_array))
        return composite.convert("RGB")
