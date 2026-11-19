"""ListToSequence: turn a list of frames into an engine `Sequence`.

Input is a list in frame order: file paths, project macros (`{outputs}/x.png`),
`file://` or static-server URLs, remote URLs, `ImageUrlArtifact`s, `ImageArtifact`s
(in-memory bytes) or their serialized dicts.

A `Sequence` has to be a real numbered pattern on disk (`dir/name.####.ext`), since
consumers such as the Nuke bridge build one Read from `directory + pattern + first/last`.
So the node either:

- **references** the originals, when they already are one numbered sequence in one
  folder (same name, same extension, consistent padding, frame numbers rising in list
  order), or
- **copies** them, in list order, into a fresh versioned project folder as
  `name.####.ext`, then scans that folder into a `Sequence`.

Modes:
- Auto: reference when the list is already a gap-free sequence, otherwise copy.
- Reference originals: reference or fail (gaps are allowed, recorded as missing numbers).
- Copy to new sequence: always copy.

Copying writes the bytes unchanged, so every item must be the same file type. The
output extension always follows the source frames, not the filename typed in
`Output file`.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import itertools
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from griptape_nodes.common.sequences import MissingItemPolicy, Sequence, SequenceEntry
from griptape_nodes.exe_types.core_types import Parameter, ParameterMode
from griptape_nodes.exe_types.node_types import SuccessFailureNode
from griptape_nodes.exe_types.param_components.project_file_sequence_parameter import ProjectFileSequenceParameter
from griptape_nodes.files.file import File
from griptape_nodes.files.path_utils import is_url
from griptape_nodes.traits.options import Options

logger = logging.getLogger("griptape_nodes")

__all__ = ["ListToSequence"]

MODE_AUTO = "Auto"
MODE_REFERENCE = "Reference originals"
MODE_COPY = "Copy to new sequence"
_MODES = [MODE_AUTO, MODE_REFERENCE, MODE_COPY]

# Artifact class names whose `value` is the file's bytes (base64 text when serialized).
_BYTES_ARTIFACT_TYPES = frozenset({"ImageArtifact", "BlobArtifact", "AudioArtifact"})

# Extensions that name the same format, so `a.jpg` and `b.jpeg` can share one sequence.
_EXTENSION_ALIASES = {"jpeg": "jpg", "tiff": "tif"}

# The frame number is the last digit run directly before the extension:
# `render.0001.png`, `render_0001.png`, `render0001.png`.
_FRAME_NAME = re.compile(r"^(?P<head>.*?)(?P<number>\d+)(?P<tail>\.[A-Za-z0-9]+)$")

_DATA_URI = re.compile(r"^data:(?P<mime>[\w.+-]+/(?P<subtype>[\w.+-]+))?(?:;[\w=.+-]+)*;base64,", re.IGNORECASE)

# Preview cap for lists of item numbers in status messages.
_PREVIEW_COUNT = 5


class ListToSequenceError(ValueError):
    """A list that cannot become a Sequence, with a message written for the artist."""


@dataclass
class _Item:
    """One input frame, normalized.

    Attributes:
        position: 1-based position in the input list, for messages.
        location: Caller-form location (path, macro or URL), or None for in-memory bytes.
        data: In-memory bytes, or None when the frame is read from `location`.
        extension: Lowercase extension without the dot, or None when it can't be told.
        local_path: The existing local file this frame names, or None.
    """

    position: int
    location: str | None
    data: bytes | None
    extension: str | None
    local_path: Path | None = None


@dataclass(frozen=True)
class _ReferencePlan:
    """The outcome of checking whether the list already is one sequence on disk."""

    sequence: Sequence | None
    reason: str = ""
    missing_numbers: tuple[int, ...] = ()


class ListToSequence(SuccessFailureNode):
    """Turn a list of frames into a `Sequence`, referencing the originals or copying them into one."""

    def __init__(self, name: str, metadata: dict[Any, Any] | None = None) -> None:
        super().__init__(name, metadata)

        self._items_param = Parameter(
            name="items",
            input_types=["list"],
            type="list",
            output_type="list",
            default_value=[],
            tooltip=(
                "The frames, in frame order. Paths, project macros like `{outputs}/frame.png`, URLs, "
                "ImageUrlArtifacts or ImageArtifacts. List order is frame order."
            ),
            allowed_modes={ParameterMode.INPUT},
            ui_options={"display_name": "List"},
        )
        self.add_parameter(self._items_param)

        self._mode_param = Parameter(
            name="mode",
            input_types=["str"],
            type="str",
            output_type="str",
            default_value=MODE_AUTO,
            tooltip=(
                "Auto: use the files where they are when they already form one gap-free numbered "
                "sequence in one folder, otherwise copy them into a new one.\n"
                "Reference originals: use the files where they are, or fail.\n"
                "Copy to new sequence: always copy, in list order, into a new versioned folder."
            ),
            allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            traits={Options(choices=_MODES)},
            ui_options={"display_name": "Mode"},
        )
        self.add_parameter(self._mode_param)

        self._start_param = Parameter(
            name="start_frame",
            input_types=["int"],
            type="int",
            output_type="int",
            default_value=1,
            tooltip="Frame number of the first item when copying. Ignored when the originals are referenced.",
            allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            ui_options={"display_name": "Start frame"},
        )
        self.add_parameter(self._start_param)

        self._output_file = ProjectFileSequenceParameter(self, "output_file", default_filename="sequence.png")
        self._output_file.add_parameter()

        self._sequence_param = Parameter(
            name="sequence",
            type="Sequence",
            output_type="Sequence",
            default_value=None,
            tooltip="The frames as one sequence. Wire into Inspect Sequence, the Nuke bridge, or any Sequence input.",
            allowed_modes={ParameterMode.OUTPUT},
            ui_options={"display_name": "Sequence"},
        )
        self.add_parameter(self._sequence_param)

        self._create_status_parameters(
            result_details_tooltip="How the list became a sequence, or why it could not.",
            result_details_placeholder="Sequence details will appear here.",
        )

    # ---- UI ----

    def after_value_set(self, parameter: Parameter, value: Any) -> None:
        if parameter.name == self._mode_param.name:
            copy_params = (self._start_param.name, "output_file")
            if value == MODE_REFERENCE:
                for param_name in copy_params:
                    self.hide_parameter_by_name(param_name)
            else:
                for param_name in copy_params:
                    self.show_parameter_by_name(param_name)
        return super().after_value_set(parameter, value)

    # ---- Run ----

    async def aprocess(self) -> None:
        self._clear_execution_status()
        self.parameter_output_values[self._sequence_param.name] = None

        mode = self.get_parameter_value(self._mode_param.name) or MODE_AUTO
        try:
            items = self._normalize_items(self.get_parameter_value(self._items_param.name))
            if mode == MODE_COPY:
                sequence = await self._copy(items)
                details = self._copy_details(sequence, reason="")
            else:
                plan = self._plan_reference(items, allow_gaps=mode == MODE_REFERENCE)
                if plan.sequence is not None:
                    sequence = plan.sequence
                    details = self._reference_details(sequence, plan.missing_numbers)
                elif mode == MODE_REFERENCE:
                    raise ListToSequenceError(f"Can't use the originals as a sequence: {plan.reason}")
                else:
                    sequence = await self._copy(items)
                    details = self._copy_details(sequence, reason=plan.reason)
        except Exception as e:
            self._set_status_results(was_successful=False, result_details=str(e))
            self._handle_failure_exception(e)
            return

        self.parameter_output_values[self._sequence_param.name] = sequence
        self._set_status_results(was_successful=True, result_details=details)

    # ---- Input normalization ----

    def _normalize_items(self, value: Any) -> list[_Item]:
        raw_items = _as_list(value)
        if not raw_items:
            msg = "The list is empty. Connect a list of frames."
            raise ListToSequenceError(msg)
        return [self._normalize_item(position, raw) for position, raw in enumerate(raw_items, start=1)]

    def _normalize_item(self, position: int, raw: Any) -> _Item:
        if isinstance(raw, Path):
            raw = str(raw)
        if isinstance(raw, (bytes, bytearray, memoryview)):
            return _Item(position, None, bytes(raw), None)

        type_name: str | None = None
        fmt: str | None = None
        if isinstance(raw, dict):
            type_name = raw.get("type")
            fmt = raw.get("format")
            raw_value = raw.get("value")
        elif isinstance(raw, str):
            raw_value = raw
        elif hasattr(raw, "value"):
            type_name = type(raw).__name__
            fmt = getattr(raw, "format", None)
            raw_value = raw.value
        else:
            msg = f"Item {position} is a {type(raw).__name__}, which isn't a file path, URL or image."
            raise ListToSequenceError(msg)

        if isinstance(raw_value, (bytes, bytearray, memoryview)):
            return _Item(position, None, bytes(raw_value), _normalize_extension(fmt))

        if not isinstance(raw_value, str) or not raw_value.strip():
            msg = f"Item {position} is empty."
            raise ListToSequenceError(msg)
        text = raw_value.strip()

        # A serialized ImageArtifact holds base64 text, not a location.
        if type_name in _BYTES_ARTIFACT_TYPES:
            return _Item(position, None, _decode_base64(text, position), _normalize_extension(fmt))

        data_uri = _DATA_URI.match(text)
        if data_uri:
            data = _decode_base64(text[data_uri.end() :], position)
            return _Item(position, None, data, _normalize_extension(data_uri.group("subtype")))

        return _Item(position, text, None, _extension_of(text), self._local_path(text))

    @staticmethod
    def _local_path(location: str) -> Path | None:
        """The existing local file `location` names, or None for a remote URL or missing file."""
        try:
            resolved = File(location).resolve()
        except Exception as e:
            logger.debug("ListToSequence could not resolve '%s': %s", location, e)
            return None
        if is_url(resolved):
            return None
        path = Path(resolved)
        return path if path.is_file() else None

    # ---- Reference ----

    def _plan_reference(self, items: list[_Item], *, allow_gaps: bool) -> _ReferencePlan:  # noqa: PLR0911
        """Build a Sequence over the original files, or say why the list isn't one already."""
        not_on_disk = [item.position for item in items if item.local_path is None]
        if not_on_disk:
            return _ReferencePlan(None, f"these items aren't files on this machine: {_preview(not_on_disk)}.")

        local_paths = [item.local_path for item in items if item.local_path is not None]
        folders = {path.parent for path in local_paths}
        if len(folders) > 1:
            return _ReferencePlan(None, f"the files are spread over {len(folders)} folders.")

        matches = []
        for item, path in zip(items, local_paths, strict=True):
            match = _FRAME_NAME.match(path.name)
            if match is None:
                return _ReferencePlan(
                    None, f"item {item.position} (`{path.name}`) has no frame number before its extension."
                )
            matches.append(match)

        heads_and_tails = {(m.group("head"), m.group("tail")) for m in matches}
        if len(heads_and_tails) > 1:
            return _ReferencePlan(None, "the filenames don't share one name and extension around the frame number.")
        head, tail = heads_and_tails.pop()

        digit_runs = [m.group("number") for m in matches]
        padding = min(len(digits) for digits in digit_runs)
        if any(digits != f"{int(digits):0{padding}d}" for digits in digit_runs):
            return _ReferencePlan(None, "the frame numbers aren't zero-padded consistently.")

        numbers = [int(digits) for digits in digit_runs]
        if any(later <= earlier for earlier, later in itertools.pairwise(numbers)):
            return _ReferencePlan(None, "the list order doesn't follow the frame numbers (or a frame repeats).")

        first, last = numbers[0], numbers[-1]
        present = set(numbers)
        missing = tuple(n for n in range(first, last + 1) if n not in present)
        if missing and not allow_gaps:
            return _ReferencePlan(None, f"the frame numbers have gaps at {_preview(list(missing))}.")

        directory, entry_paths = self._caller_form_paths(items, local_paths)
        entries = [
            SequenceEntry(number=number, padded_number=f"{number:0{padding}d}", path=entry_path)
            for number, entry_path in zip(numbers, entry_paths, strict=True)
        ]
        sequence = Sequence(
            entries=entries,
            first=first,
            last=last,
            discovered_first=first,
            discovered_last=last,
            padding=padding,
            pattern=f"{head}{'#' * padding}{tail}",
            directory=directory,
            policy=MissingItemPolicy.SKIP,
            present_numbers=present,
        )
        return _ReferencePlan(sequence, missing_numbers=missing)

    @staticmethod
    def _caller_form_paths(items: list[_Item], local_paths: list[Path]) -> tuple[str, list[str]]:
        """Keep the project-macro form when every item uses the same macro folder, so the workflow stays portable.

        Anything else (plain paths, file:// and static-server URLs) is reported as its absolute local path.
        """
        macro_folders = set()
        for item, path in zip(items, local_paths, strict=True):
            location = item.location or ""
            if "{" not in location or is_url(location):
                break
            folder, _, name = location.rpartition("/")
            if name != path.name or not folder:
                break
            macro_folders.add(folder)
        else:
            if len(macro_folders) == 1:
                folder = macro_folders.pop()
                return folder, [f"{folder}/{path.name}" for path in local_paths]

        directory = local_paths[0].parent
        return str(directory), [str(path) for path in local_paths]

    # ---- Copy ----

    async def _copy(self, items: list[_Item]) -> Sequence:
        """Write the items, in list order, as frames start..start+N-1 of a new versioned sequence."""
        start = self.get_parameter_value(self._start_param.name)
        start = 1 if start is None else int(start)
        if start < 0:
            msg = f"Start frame must be 0 or more, got {start}."
            raise ListToSequenceError(msg)

        extension = _shared_extension(items)
        destination = self._output_file.build_sequence(file_extension=extension)

        for offset, item in enumerate(items):
            data = item.data if item.data is not None else await File(item.location or "").aread_bytes()
            await destination.entry(start + offset).awrite_bytes(data)

        file_sequence = destination.file_sequence
        if file_sequence is None:
            msg = "No frames were written, so there is no sequence to return."
            raise ListToSequenceError(msg)
        last = start + len(items) - 1
        # Bounded, so leftovers from a longer earlier run in the same folder are not picked up.
        sequences = await asyncio.to_thread(file_sequence.scan, policy=MissingItemPolicy.SKIP, start=start, end=last)
        if len(sequences) != 1 or len(sequences[0].entries) != len(items):
            found = sum(len(s.entries) for s in sequences)
            msg = f"Wrote {len(items)} frames but the scan found {found} in {len(sequences)} sequence(s)."
            raise ListToSequenceError(msg)
        return sequences[0]

    # ---- Messages ----

    @staticmethod
    def _reference_details(sequence: Sequence, missing: tuple[int, ...]) -> str:
        details = (
            f"Referenced {len(sequence.entries)} original frames as `{sequence.pattern}`, "
            f"frames {sequence.first}–{sequence.last}."
        )
        if missing:
            details += f" Missing frames: {_preview(list(missing))}."
        return details

    @staticmethod
    def _copy_details(sequence: Sequence, *, reason: str) -> str:
        details = (
            f"Copied {len(sequence.entries)} frames to `{sequence.directory}/{sequence.pattern}`, "
            f"frames {sequence.first}–{sequence.last}."
        )
        if reason:
            details += f" Copied rather than referenced because {reason}"
        return details


# ---- Helpers ----


def _as_list(value: Any) -> list[Any]:
    """Accept a list, a ListArtifact-style wrapper, or a JSON list string."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as e:
                msg = f"The list input is text that looks like a list but isn't valid JSON: {e}"
                raise ListToSequenceError(msg) from e
            if isinstance(parsed, list):
                return parsed
        return [value] if stripped else []
    inner = getattr(value, "value", None)
    if isinstance(inner, (list, tuple)):
        return list(inner)
    return [value]


def _decode_base64(text: str, position: int) -> bytes:
    try:
        return base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError) as e:
        msg = f"Item {position} holds image data that isn't valid base64."
        raise ListToSequenceError(msg) from e


def _extension_of(location: str) -> str | None:
    """The extension of a path, macro or URL (query and fragment ignored)."""
    path = unquote(urlparse(location).path) if is_url(location) else location
    name = re.split(r"[\\/]", path)[-1]
    if "." not in name.strip("."):
        return None
    return _normalize_extension(name.rsplit(".", 1)[-1])


def _normalize_extension(extension: str | None) -> str | None:
    if not extension:
        return None
    return extension.lower().lstrip(".") or None


def _shared_extension(items: list[_Item]) -> str:
    """The one file type every item shares, so the copied frames form one pattern."""
    unknown = [item.position for item in items if item.extension is None]
    if unknown:
        msg = f"Can't tell the file type of item(s) {_preview(unknown)}. Give them a file extension."
        raise ListToSequenceError(msg)
    canonical = {_EXTENSION_ALIASES.get(item.extension or "", item.extension) for item in items}
    if len(canonical) > 1:
        msg = (
            f"The items mix file types ({', '.join(sorted(str(c) for c in canonical))}). "
            "A sequence needs one type, so convert them first."
        )
        raise ListToSequenceError(msg)
    return items[0].extension or ""


def _preview(numbers: list[int]) -> str:
    shown = ", ".join(str(n) for n in numbers[:_PREVIEW_COUNT])
    if len(numbers) > _PREVIEW_COUNT:
        shown += f", … (+{len(numbers) - _PREVIEW_COUNT} more)"
    return shown
