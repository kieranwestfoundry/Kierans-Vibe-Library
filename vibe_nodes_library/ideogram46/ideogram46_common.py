"""Shared plumbing for the Ideogram 4.6 dev node. No griptape or ML imports in here.

Ideogram 4.6 can't share the library's venv: diffusers' pipeline needs transformers>=5.18 and the
MLX runtime (an mflux fork) needs numpy>=2, while the library pins transformers==5.15.1 and
numpy~=1.26. So inference runs in a subprocess (ideogram46_worker.py) with its own venv per runtime.
The node never installs anything: if a venv is missing it fails with the commands to create it.
"""

from __future__ import annotations

import json
import os
import platform
import queue
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable

WORKER = Path(__file__).resolve().parent / "ideogram46_worker.py"
ENV_ROOT = Path.home() / ".cache" / "vibe-library"

BASE_REPO = "ideogram-ai/Ideogram-4.6-dev"
# repo -> (runtime, peak memory in GiB or None). MLX peaks are VisualInference's own 1024x1024 figures
# (M5 Max, low_memory=True). They're quantized conversions, not retrained weights.
MODELS: dict[str, tuple[str, float | None]] = {
    BASE_REPO: ("diffusers", None),
    "VisualInference/Ideogram-4.6-dev-MLX-6bit": ("mlx", 17.8),
    "VisualInference/Ideogram-4.6-dev-MLX-5bit": ("mlx", 16.5),
    "VisualInference/Ideogram-4.6-dev-MLX-8bit": ("mlx", 24.2),
}

# Pinned commits: mflux fork branch `ideogram-4.6` (not in upstream mflux yet) and diffusers main
# (Ideogram46Pipeline isn't in 0.43.0).
_REQUIREMENTS = {
    "mlx": ["mflux @ git+https://github.com/felix-ab/mflux@9bd12ded5edc438676453c09a48f152ed20a82b1"],
    "diffusers": [
        "diffusers @ git+https://github.com/huggingface/diffusers@7db8167bea15e9ee2db2dc23d0436ddfa6f719a8",
        "transformers>=5.18.0",
        "accelerate",
        "opencv-python",
        "torch",
        "torchvision",
        "pillow",
    ],
}

MIN_SIDE, MAX_SIDE = 256, 8192
MAX_PIXELS = 4096 * 4096
MAX_ASPECT = 6
GRID = 16


class WorkerCancelled(Exception):
    pass


def is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def runtime_python(runtime: str) -> Path:
    env = ENV_ROOT / f"ideogram46-{runtime}"
    return env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def setup_commands(runtime: str) -> str:
    env = f"~/.cache/vibe-library/ideogram46-{runtime}"
    python = f"{env}/{'Scripts/python.exe' if sys.platform == 'win32' else 'bin/python'}"
    reqs = " ".join(f'"{r}"' for r in _REQUIREMENTS[runtime])
    return f"uv venv --python 3.12 {env}\nuv pip install --python {python} {reqs}"


def physical_ram_gib() -> float | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        return None


def snap(value: int) -> int:
    return max(GRID, round(value / GRID) * GRID)


def size_error(label: str, width: int, height: int) -> str | None:
    if (
        min(width, height) < MIN_SIDE
        or max(width, height) > MAX_SIDE
        or max(width, height) > MAX_ASPECT * min(width, height)
    ):
        return (
            f"{label} is {width}x{height}. Ideogram 4.6 needs each side between {MIN_SIDE} and {MAX_SIDE} px "
            f"and an aspect ratio of at most {MAX_ASPECT}:1."
        )
    return None


def _worker_env() -> dict[str, str]:
    # The engine can export its own PYTHONPATH / venv, which would leak the library's pins into the worker.
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    env["HF_HUB_OFFLINE"] = "1"  # weights are already in the cache; the worker never needs the network
    return env


def run_worker(
    python: Path,
    job: dict,
    work_dir: Path,
    log: Callable[[str], None],
    should_cancel: Callable[[], bool],
) -> Path:
    """Run one generation and return the output PNG. Kills the worker if should_cancel() turns true."""
    out = work_dir / "out.png"
    job_file = work_dir / "job.json"
    job_file.write_text(json.dumps({**job, "out": str(out)}), encoding="utf-8")

    proc = subprocess.Popen(  # noqa: S603
        [str(python), "-I", "-u", str(WORKER), str(job_file)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,  # also turns tqdm's \r updates into lines
        encoding="utf-8",
        errors="replace",
        env=_worker_env(),
        cwd=str(work_dir),
    )
    lines: queue.Queue[str | None] = queue.Queue()

    def _read() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.put(line)
        lines.put(None)

    threading.Thread(target=_read, name="ideogram46-log", daemon=True).start()

    tail: list[str] = []
    try:
        while True:
            if should_cancel():
                raise WorkerCancelled("Cancelled.")
            try:
                line = lines.get(timeout=0.25)
            except queue.Empty:
                continue
            if line is None:
                break
            if line.strip():
                tail = [*tail[-39:], line.rstrip()]
                log(line)
        code = proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    if code != 0:
        hint = " (killed: most likely out of memory)" if code in (-9, 137) else ""
        raise RuntimeError(f"Ideogram 4.6 worker exited with code {code}{hint}.\n" + "\n".join(tail))
    if not out.is_file():
        raise RuntimeError("Ideogram 4.6 worker finished without writing an image.\n" + "\n".join(tail))
    return out
