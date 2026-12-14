# Vendored mlx-vlm (pruned)

- Source: `mlx-vlm==0.7.6` wheel from PyPI (https://github.com/Blaizzy/mlx-vlm), MIT licence (see `LICENSE`).
  Wheel sha256: 17fad1745e6c43dc0fd4d3b8593967b29928a1da5dbf6f781ca783922f68115d
- Pruned: `mlx_vlm/models/*` subpackages except `sam3` and `sam3_1`; `evals/`, `server/`, `chat_ui.py`. No code edits.
- Why vendored instead of a pip dependency: every mlx-vlm release with SAM 3.1 declares
  `opencv-python>=4.12`, which needs numpy 2 and clashes with this library's `numpy~=1.26` pin.
  The code itself was checked importing and running against the library's pins
  (numpy 1.26.4, mlx 0.32.2, transformers 5.15.1, opencv 4.11, huggingface_hub 1.33.0).
- To upgrade: replace `mlx_vlm/` with a newer wheel's copy, prune the same way, rerun the nodes.
