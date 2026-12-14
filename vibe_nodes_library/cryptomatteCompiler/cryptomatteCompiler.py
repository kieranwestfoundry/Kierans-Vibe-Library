"""Cryptomatte Compiler Node for Griptape.

Dependencies:
    OpenEXR~=3.3.0
    numpy~=1.26.0
    opencv-python>=4.11.0
    mmh3>=5.0.0
"""

import os
import json
import struct
import tempfile
from pathlib import Path
from typing import Any

# type: ignore[import-untyped] is used for libraries lacking type stubs
import cv2  # type: ignore[import-untyped]
import numpy as np  # type: ignore[import-untyped]
import mmh3  # type: ignore[import-untyped]
import OpenEXR  # type: ignore[import-untyped]

from griptape_nodes.common.sequences import MissingItemPolicy, Sequence, SequenceEntry
from griptape_nodes.exe_types.node_types import SuccessFailureNode
from griptape_nodes.exe_types.core_types import (
    Parameter, 
    ParameterList, 
    ParameterMode, 
    ParameterTypeBuiltin
)
from griptape_nodes.traits.file_system_picker import FileSystemPicker


class CryptomatteCompiler(SuccessFailureNode):
    """Compiles binary mask videos into a VFX CY2025 compliant Cryptomatte EXR sequence."""

    def __init__(self, name: str, metadata: dict[Any, Any] | None = None) -> None:
        super().__init__(name, metadata)

        # --- Metadata Parameters ---
        self.add_parameter(Parameter(
            name="total_frames",
            type=ParameterTypeBuiltin.INT.value,
            default_value=150,
            tooltip="Total frames to process"
        ))
        
        self.add_parameter(Parameter(
            name="resolution_width",
            type=ParameterTypeBuiltin.INT.value,
            default_value=1920,
            tooltip="Output EXR width"
        ))
        
        self.add_parameter(Parameter(
            name="resolution_height",
            type=ParameterTypeBuiltin.INT.value,
            default_value=1080,
            tooltip="Output EXR height"
        ))
        
        self.add_parameter(Parameter(
            name="layer_name",
            type=ParameterTypeBuiltin.STR.value,
            default_value="SAM2_Objects",
            tooltip="The root name for the Cryptomatte layer"
        ))
        
        self.add_parameter(Parameter(
            name="output_dir",
            type=ParameterTypeBuiltin.STR.value,
            default_value="./cryptomatte_renders",
            allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            tooltip="Directory to save the EXR sequence",
            traits={FileSystemPicker()}
        ))
        
        self.add_parameter(Parameter(
            name="frame_padding",
            type=ParameterTypeBuiltin.INT.value,
            default_value=4,
            tooltip="Zero-padding for frame numbers (e.g., 4 = 0001)"
        ))
        
        self.add_parameter(Parameter(
            name="start_frame",
            type=ParameterTypeBuiltin.INT.value,
            default_value=1001,
            tooltip="The starting frame number for the sequence"
        ))

        # --- List Parameters for Layers ---
        self.add_parameter(ParameterList(
            name="items",
            input_types=["list", "list[str]", "str"],
            allowed_modes={ParameterMode.INPUT},
            tooltip="List of item names (e.g., ['Car', 'Pedestrian'])"
        ))
        
        self.add_parameter(ParameterList(
            name="pathtovideo",
            input_types=["list", "list[str]", "str"],
            allowed_modes={ParameterMode.INPUT},
            tooltip="List of file paths to the MP4 masks corresponding to the items"
        ))

        self.add_parameter(ParameterList(
            name="videos",
            input_types=["VideoUrlArtifact", "VideoArtifact", "list", "list[VideoUrlArtifact]"],
            type="VideoUrlArtifact",
            allowed_modes={ParameterMode.INPUT},
            tooltip=(
                "List of mask video artifacts, one per item. When connected, these are used instead of "
                "'pathtovideo'. If 'items' is left empty, item names are taken from the video filenames."
            ),
        ))

        # --- Outputs ---
        self.add_parameter(Parameter(
            name="output_path",
            tooltip="Directory containing the finalized Cryptomatte EXR sequence",
            type=ParameterTypeBuiltin.STR.value,
            output_type=ParameterTypeBuiltin.STR.value,
            allowed_modes={ParameterMode.OUTPUT},
        ))

        self.add_parameter(Parameter(
            name="sequence",
            type="Sequence",
            output_type="Sequence",
            default_value=None,
            tooltip="The compiled Cryptomatte EXRs as one sequence. Wire into Inspect Sequence, the Nuke bridge, or any Sequence input.",
            allowed_modes={ParameterMode.OUTPUT},
        ))

        self._create_status_parameters(
            result_details_tooltip="Details about the EXR compilation operation",
            result_details_placeholder="Execution details will appear here.",
        )

    def process(self) -> None:
        """Execute the compilation from MP4 masks to Cryptomatte EXRs."""
        self._clear_execution_status()
        self.parameter_output_values["output_path"] = None
        self.parameter_output_values["sequence"] = None
        self._temp_videos: list[Path] = []

        try:
            # 1. Retrieve & Validate Lists
            items = self.get_parameter_list_value("items") or []
            paths = self.get_parameter_list_value("pathtovideo") or []

            # 1b. Video artifacts take precedence over raw paths when connected
            videos = self.get_parameter_list_value("videos") or []
            if videos:
                paths = []
                video_names = []
                for position, video in enumerate(videos, start=1):
                    local_path, source_name = self._resolve_video_artifact(video, position)
                    paths.append(str(local_path))
                    video_names.append(source_name)
                if not items:
                    items = self._unique_names(video_names)

            if len(items) != len(paths):
                raise ValueError(
                    f"List mismatch: Received {len(items)} items but {len(paths)} video paths. "
                    "They must correspond 1:1."
                )

            # 2. Retrieve Metadata
            width = self.get_parameter_value("resolution_width")
            height = self.get_parameter_value("resolution_height")
            total_frames = self.get_parameter_value("total_frames")
            layer_name = self.get_parameter_value("layer_name")
            output_dir = self.get_parameter_value("output_dir")
            frame_padding = self.get_parameter_value("frame_padding")
            start_frame = self.get_parameter_value("start_frame")

            if not output_dir:
                raise ValueError("output_dir must be specified.")
            os.makedirs(output_dir, exist_ok=True)

            # 3. Cryptomatte ID Generation & Manifest
            manifest = {}
            hash_floats = {}

            for item_name in items:
                item_str = str(item_name)
                hash_int = mmh3.hash(item_str, 0, signed=False)
                hash_float = struct.unpack('<f', struct.pack('<I', hash_int))[0]
                hash_hex = f"{hash_int:08x}"

                manifest[item_str] = hash_hex
                hash_floats[item_str] = hash_float

            # 4. Video Ingestion Setup
            caps = {}
            for item_name, vid_path in zip(items, paths):
                item_str = str(item_name)
                path_str = str(vid_path)
                cap = cv2.VideoCapture(path_str)
                if not cap.isOpened():
                    raise RuntimeError(f"Could not open mask video: {path_str}")
                caps[item_str] = cap

            try:
                # 5. Frame Processing Loop
                for f in range(total_frames):
                    # Initialize blank 32-bit float arrays for RGBA
                    ch_r = np.zeros((height, width), dtype=np.float32)
                    ch_g = np.zeros((height, width), dtype=np.float32)
                    ch_b = np.zeros((height, width), dtype=np.float32)
                    ch_a = np.zeros((height, width), dtype=np.float32)

                    for item_name in items:
                        item_str = str(item_name)
                        cap = caps[item_str]
                        ret, frame = cap.read()

                        if not ret:
                            continue  

                        # Threshold first channel to create binary mask
                        mask = (frame[:, :, 0] > 127).astype(np.float32)
                        if mask.shape != (int(height), int(width)):
                            mask = cv2.resize(mask, (int(width), int(height)), interpolation=cv2.INTER_NEAREST)

                        # Write hash_float to R, 1.0 coverage to G where mask is active
                        active_pixels = mask > 0
                        ch_r[active_pixels] = hash_floats[item_str]
                        ch_g[active_pixels] = 1.0

                    # 6. EXR Header & Channels (New OpenEXR 3.3+ API)
                    current_frame = start_frame + f
                    filename = f"crypto_{current_frame:0{frame_padding}d}.exr"
                    filepath = os.path.join(output_dir, filename)

                    exr_header = {
                        "compression": OpenEXR.ZIP_COMPRESSION,
                        "type": OpenEXR.scanlineimage,
                        "dataWindow": ((0, 0), (int(width) - 1, int(height) - 1)),
                        "displayWindow": ((0, 0), (int(width) - 1, int(height) - 1)),
                        # The modern API accepts custom metadata effortlessly
                        "cryptomatte/0/name": str(layer_name),
                        "cryptomatte/0/hash": "MurmurHash3_32",
                        "cryptomatte/0/manifest": json.dumps(manifest)
                    }

                    exr_channels = {
                        f"{layer_name}00.R": ch_r,
                        f"{layer_name}00.G": ch_g,
                        f"{layer_name}00.B": ch_b,
                        f"{layer_name}00.A": ch_a
                    }

                    # 7. Write File via Context Manager
                    with OpenEXR.File(exr_header, exr_channels) as out_file:
                        out_file.write(filepath)

            finally:
                # Cleanup capture objects unconditionally
                for cap in caps.values():
                    cap.release()
                self._cleanup_temp_videos()

            # Set outputs and success status
            self.parameter_output_values["output_path"] = output_dir
            self.parameter_output_values["sequence"] = self._build_sequence(
                output_dir, start_frame, total_frames, frame_padding
            )
            self._set_status_results(
                was_successful=True, 
                result_details=f"SUCCESS: Compiled {total_frames} frames to {output_dir}"
            )

        except Exception as e:
            self._cleanup_temp_videos()
            self._set_status_results(was_successful=False, result_details=f"FAILURE: {str(e)}")
            self._handle_failure_exception(e)

    # ---- Video artifact helpers ----

    def _resolve_video_artifact(self, video: Any, position: int) -> tuple[Path, str]:
        """Return (local file path, display name) for a VideoUrlArtifact / VideoArtifact / path / dict."""
        if isinstance(video, dict):
            value = video.get("value")
            artifact_name = video.get("name")
        else:
            value = getattr(video, "value", video)
            artifact_name = getattr(video, "name", None)

        if isinstance(value, (bytes, bytearray, memoryview)):
            fd, temp_str = tempfile.mkstemp(suffix=".mp4", prefix="crypto_mask_")
            os.close(fd)
            temp_path = Path(temp_str)
            temp_path.write_bytes(bytes(value))
            self._temp_videos.append(temp_path)
            return temp_path, str(artifact_name or f"item_{position}")

        if not isinstance(value, (str, os.PathLike)) or not str(value).strip():
            raise ValueError(f"Video {position} is empty -- check a video is actually loaded upstream.")
        location = str(value).strip()
        source_name = Path(location.split("?", 1)[0]).stem or f"item_{position}"

        if Path(location).is_file():
            return Path(location), source_name

        # URL, project macro or static-server path: let the engine resolve it
        from griptape_nodes.files.file import File

        try:
            resolved = File(location).resolve()
            if resolved and Path(resolved).is_file():
                return Path(resolved), source_name
        except Exception:
            pass

        suffix = Path(location.split("?", 1)[0]).suffix or ".mp4"
        fd, temp_str = tempfile.mkstemp(suffix=suffix, prefix="crypto_mask_")
        os.close(fd)
        temp_path = Path(temp_str)
        self._temp_videos.append(temp_path)
        temp_path.write_bytes(File(location).read_bytes())
        return temp_path, source_name

    @staticmethod
    def _unique_names(names: list[str]) -> list[str]:
        """De-duplicate auto item names so each gets its own Cryptomatte ID."""
        seen: dict[str, int] = {}
        unique = []
        for name in names:
            count = seen.get(name, 0)
            seen[name] = count + 1
            unique.append(name if count == 0 else f"{name}_{count + 1}")
        return unique

    def _cleanup_temp_videos(self) -> None:
        for temp_path in getattr(self, "_temp_videos", []):
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
        self._temp_videos = []

    @staticmethod
    def _build_sequence(output_dir: str, start_frame: int, total_frames: int, frame_padding: int) -> Sequence | None:
        """Wrap the written crypto_####.exr frames as an engine Sequence."""
        directory = Path(output_dir).resolve()
        padding = max(int(frame_padding), 1)
        entries = []
        for f in range(int(total_frames)):
            number = int(start_frame) + f
            padded = f"{number:0{padding}d}"
            frame_path = directory / f"crypto_{number:0{int(frame_padding)}d}.exr"
            if frame_path.is_file():
                entries.append(SequenceEntry(number=number, padded_number=padded, path=str(frame_path)))
        if not entries:
            return None
        numbers = [e.number for e in entries]
        return Sequence(
            entries=entries,
            first=numbers[0],
            last=numbers[-1],
            discovered_first=numbers[0],
            discovered_last=numbers[-1],
            padding=padding,
            pattern=f"crypto_{'#' * padding}.exr",
            directory=str(directory),
            policy=MissingItemPolicy.SKIP,
            present_numbers=set(numbers),
        )
