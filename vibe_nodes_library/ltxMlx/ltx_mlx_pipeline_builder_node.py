"""LTX-2.3 MLX Pipeline Builder.

Cloned in spirit from the diffusers library's LatentDiffusionPipelineBuilderNode
(pipeline config out, build/cache on run, Status + logs), but backed by
dgrauet/ltx-2-mlx instead of diffusers/torch. The diffusers builder can't load
these checkpoints: they are MLX int4/int8 packs (packed uint32 + .scales/.biases),
not PyTorch single-file weights.

Output `pipeline` is a small JSON-able config dict; the built pipeline object
lives in ltx_mlx_common's cache, keyed by config_hash, and the LTX-2.3 MLX
Generate node picks it up (or builds it itself if this node didn't run).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

from griptape_nodes.exe_types.core_types import Parameter, ParameterMessage, ParameterMode
from griptape_nodes.exe_types.node_types import AsyncResult, SuccessFailureNode
from griptape_nodes.traits.options import Options

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import ltx_mlx_common as common  # noqa: E402

logger = logging.getLogger("vibe_nodes_library.ltxMlx")


class LTXMLXPipelineBuilderNode(SuccessFailureNode):
    """Builds (downloads + constructs) an LTX-2.3 MLX pipeline for Apple Silicon."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)

        self.add_parameter(
            Parameter(
                name="model",
                type="str",
                default_value=common.MODEL_CHOICES[0],
                tooltip="MLX weight pack: a HuggingFace repo id or a local pack folder. q4 is the 16 GB option.",
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
                traits={Options(choices=common.MODEL_CHOICES)},
            )
        )
        self.add_parameter(
            Parameter(
                name="local_model_dir",
                type="str",
                default_value="",
                tooltip="Optional local pack folder. Overrides `model` when set.",
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
            )
        )
        self.add_parameter(
            Parameter(
                name="mode",
                type="str",
                default_value="distilled",
                tooltip=(
                    "distilled: fastest, no CFG (negative prompt ignored). "
                    "two_stage: dev + CFG + upscale. two_stage_hq: res_2s sampler, highest quality. "
                    "one_stage: dev + CFG at full res, no upscaler. Non-distilled modes download the dev transformer."
                ),
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
                traits={Options(choices=common.MODE_CHOICES)},
            )
        )
        self.add_parameter(
            Parameter(
                name="low_ram_streaming",
                type="bool",
                default_value=False,
                tooltip="Stream transformer blocks from disk. Needed for q8 on 16 GB; slower.",
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
            )
        )
        self.add_parameter(
            Parameter(
                name="gemma_model_id",
                type="str",
                default_value=common.DEFAULT_GEMMA,
                tooltip="Text encoder (Gemma 3 12B, MLX). Freed after prompt encoding.",
                allowed_modes={ParameterMode.PROPERTY},
            )
        )
        self.add_parameter(
            Parameter(
                name="lora_path",
                type="str",
                default_value="",
                tooltip="Optional LTX-2.3 LoRA: local .safetensors path or HF repo id (one .safetensors).",
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
            )
        )
        self.add_parameter(
            Parameter(
                name="lora_strength",
                type="float",
                default_value=1.0,
                tooltip="LoRA strength.",
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
            )
        )

        self.add_parameter(
            Parameter(
                name="ic_lora",
                type="str",
                default_value=common.DEFAULT_IC_LORA,
                tooltip=(
                    "ic_lora mode only: video-to-video IC-LoRA (HF repo id or local .safetensors). "
                    "Union Control follows a depth / canny / pose control video wired into Generate."
                ),
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
            )
        )

        self._info = ParameterMessage(
            name="ltx_mlx_info",
            variant="info",
            title="16 GB guide",
            value=(
                "q4 + distilled, up to 97 frames (4 s @ 24 fps) at ~576x320.\n"
                "Width/height snap to multiples of 64 in two-stage modes."
            ),
        )
        self.add_node_element(self._info)

        self.add_parameter(
            Parameter(
                name="pipeline",
                output_type=common.PIPELINE_TYPE,
                type=common.PIPELINE_TYPE,
                tooltip="LTX-2.3 MLX pipeline config. Connect to LTX-2.3 MLX Generate.",
                allowed_modes={ParameterMode.OUTPUT},
            )
        )

        self._create_status_parameters(
            result_details_tooltip="Build log.",
            result_details_placeholder="Build details appear here after execution.",
        )
        self._publish_config()

    # -- config ------------------------------------------------------------------

    def _current_config(self) -> dict:
        local_dir = (self.get_parameter_value("local_model_dir") or "").strip()
        cfg = common.make_config(
            model=local_dir or self.get_parameter_value("model"),
            mode=self.get_parameter_value("mode"),
            gemma_model_id=self.get_parameter_value("gemma_model_id"),
            low_ram_streaming=self.get_parameter_value("low_ram_streaming"),
            lora_path=self.get_parameter_value("lora_path"),
            lora_strength=self.get_parameter_value("lora_strength"),
        )
        return common.with_ic_lora(cfg, self.get_parameter_value("ic_lora"))

    def _publish_config(self) -> None:
        cfg = self._current_config()
        self.set_parameter_value("pipeline", cfg)
        self.parameter_output_values["pipeline"] = cfg

    def after_value_set(self, parameter: Parameter, value: Any) -> None:
        super().after_value_set(parameter, value)
        if parameter.name != "pipeline":
            self._publish_config()

    def validate_before_node_run(self) -> list[Exception] | None:
        if not common.is_apple_silicon():
            return [RuntimeError(f"{self.name}: LTX-2.3 MLX needs an Apple Silicon Mac.")]
        return None

    # -- run -----------------------------------------------------------------------

    def process(self) -> AsyncResult:
        self._clear_execution_status()
        yield lambda: self._run()

    def _run(self) -> None:
        lines: list[str] = []

        def log(msg: str) -> None:
            lines.append(msg)
            logger.info("%s: %s", self.name, msg)

        try:
            cfg = self._current_config()
            self._publish_config()
            common.build_pipeline(cfg, log)
            self._set_status_results(was_successful=True, result_details="\n".join(lines))
        except Exception as e:  # noqa: BLE001
            logger.exception("%s: LTX-2.3 MLX pipeline build failed", self.name)
            lines.append(f"FAILED: {type(e).__name__}: {e}")
            self._set_status_results(was_successful=False, result_details="\n".join(lines))
            self._handle_failure_exception(e)
