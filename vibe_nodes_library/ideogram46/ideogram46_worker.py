"""Ideogram 4.6 dev worker: one generation per process. Run by ideogram46_common.run_worker.

Runs under the isolated runtime venv, not the library's, so it must not import griptape or
anything else from this library. Usage: python -I ideogram46_worker.py job.json
"""

from __future__ import annotations

import json
import sys
import time


def _size_kwargs(job: dict) -> dict:
    # width/height None = output matches the first reference image.
    return {} if job["width"] is None else {"width": job["width"], "height": job["height"]}


def run_mlx(job: dict, references: list):
    from mflux.models.ideogram4_6 import Ideogram46

    model = Ideogram46(job["model_path"], low_memory=job["low_memory"])
    print("Model loaded, sampling...")
    return model.generate_image(
        job["prompt"],
        seed=job["seed"],
        reference_images=references or None,
        num_steps=job["steps"],
        snapback=job["snapback"],
        **_size_kwargs(job),
    )


def run_diffusers(job: dict, references: list):
    import torch
    from diffusers import Ideogram46Pipeline

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Loading Ideogram46Pipeline (bf16, {device})...")
    pipe = Ideogram46Pipeline.from_pretrained(job["model_path"], dtype=torch.bfloat16, local_files_only=True)
    if device == "cuda" and job["low_memory"]:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    print("Model loaded, sampling...")
    kwargs = {"reference_images": [references]} if references else {}
    return pipe(
        job["prompt"],
        num_inference_steps=job["steps"],
        generator=torch.Generator("cpu").manual_seed(job["seed"]),
        snapback=job["snapback"],
        **kwargs,
        **_size_kwargs(job),
    ).images[0]


def main() -> None:
    with open(sys.argv[1], encoding="utf-8") as f:
        job = json.load(f)

    from PIL import Image

    references = [Image.open(p).convert("RGB") for p in job["references"]]
    start = time.time()
    image = {"mlx": run_mlx, "diffusers": run_diffusers}[job["runtime"]](job, references)
    image.save(job["out"])
    print(f"Done: {image.size[0]}x{image.size[1]} in {time.time() - start:.0f}s (including model load)")


if __name__ == "__main__":
    main()
