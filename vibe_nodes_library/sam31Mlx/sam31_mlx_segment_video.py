"""SAM3.1 Segment Video (MLX): clone of the CUDA 'SAM3 Segment Video' node for Apple Silicon."""

import sys
from pathlib import Path

from griptape_nodes.exe_types.core_types import Parameter

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from sam31_mlx_video_base import Sam31MlxVideoBase  # noqa: E402


class Sam31MlxSegmentVideo(Sam31MlxVideoBase):
    """Segment objects matching one text prompt across a video with SAM 3.1, on MLX."""

    PROMPT_PARAM = "text_prompt"
    DEFAULT_FILENAME = "segmented_video.mp4"
    TITLE = "SAM 3.1 (MLX) video segmentation"

    def _add_prompt_parameter(self) -> None:
        self.add_parameter(
            Parameter(
                name="text_prompt",
                input_types=["str"],
                type="str",
                default_value="",
                tooltip="Text prompt describing what to segment (e.g., 'person', 'car', 'dog')",
            )
        )

    def _get_prompts(self) -> list[str]:
        # One prompt, taken whole (commas are part of the phrase here, unlike the multiplex node).
        value = self.get_parameter_value(self.PROMPT_PARAM)
        text = str(value).strip() if value is not None else ""
        return [text] if text else []
