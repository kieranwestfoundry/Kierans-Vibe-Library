"""SAM3.1 Multiplex Video (MLX): clone of the CUDA 'SAM3.1 Multiplex Video' node for Apple Silicon."""

import sys
from pathlib import Path

from griptape_nodes.exe_types.core_types import Parameter

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from sam31_mlx_video_base import Sam31MlxVideoBase  # noqa: E402


class Sam31MlxMultiplexVideo(Sam31MlxVideoBase):
    """Segment and track multiple objects in a video with SAM 3.1 Object Multiplex, on MLX."""

    PROMPT_PARAM = "text_prompts"
    DEFAULT_FILENAME = "multiplex_segmented_video.mp4"
    TITLE = "SAM 3.1 (MLX) multiplex video segmentation"

    def _add_prompt_parameter(self) -> None:
        self.add_parameter(
            Parameter(
                name="text_prompts",
                input_types=["str", "list[str]"],
                type="str",
                default_value="",
                tooltip="Text prompts describing objects to segment. Use comma-separated values for multiple objects (e.g., 'person, car, dog')",
            )
        )
