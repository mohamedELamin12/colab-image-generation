#!/usr/bin/env python3
"""Build notebooks/image_generation_t4.ipynb from the cells below.

The helper module imagegen.py is embedded verbatim in the notebook so the
notebook works standalone in Colab. Run this script after editing imagegen.py
or any cell:

    python tools/build_notebook.py          # write the notebook
    python tools/build_notebook.py --check  # exit 1 if the notebook is stale
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "image_generation_t4.ipynb"
HELPERS = ROOT / "imagegen.py"


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.strip("\n").splitlines(keepends=True),
    }


def code(text: str) -> dict:
    lines = text.strip("\n").splitlines(keepends=True)
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def build_cells() -> list[dict]:
    helpers = HELPERS.read_text(encoding="utf-8").rstrip() + "\n"

    return [
        md(
            """
# Image Generation on Google Colab (Tesla T4)

Text-to-image with two of the best open models that fit a free T4:

| Mode | Model | Steps | Notes |
| --- | --- | --- | --- |
| `sdxl-lightning` (default) | SDXL base + ByteDance SDXL-Lightning LoRA | 4 | Fast, high quality, fits comfortably in 16 GB VRAM. |
| `flux-schnell` (optional) | FLUX.1-schnell | 4 | Newer model, slower on T4, needs CPU offload. |

**Runtime:** `Runtime -> Change runtime type -> T4 GPU`.

**What the notebook does**

1. Checks the GPU.
2. Installs `diffusers`, `transformers` and `accelerate`.
3. Loads the pipeline you pick.
4. Generates a batch of prompts at the aspect ratio and seeds you choose.
5. Shows a contact sheet and per-image statistics (spots blank/broken output).
6. Saves PNGs named by prompt slug with the prompt, seed, model and settings
   embedded as PNG text metadata.
7. Zips the results and optionally copies them to Google Drive.

**Licenses:** SDXL base is CreativeML OpenRAIL++-M, SDXL-Lightning is
Apache-2.0, FLUX.1-schnell is Apache-2.0. Check each model card before
commercial use.
"""
        ),
        code(
            """
import platform
import subprocess

import torch

print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print("GPU:", props.name)
    print("VRAM:", round(props.total_memory / 1024**3, 1), "GB")
    print("Compute capability:", f"{props.major}.{props.minor}")
    print(
        subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
else:
    print("No GPU detected. In Colab: Runtime -> Change runtime type -> T4 GPU")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
"""
        ),
        code(
            """
# diffusers + transformers + accelerate; the rest is preinstalled on Colab.
%pip install -q -U "diffusers>=0.31" "transformers>=4.45" accelerate safetensors sentencepiece protobuf

print("diffusers installed.")
"""
        ),
        md(
            """
If the import in the next cell fails with `ModuleNotFoundError`, use
`Runtime -> Restart session` and then run the notebook from the top. The
install cell can be skipped on later runs.
"""
        ),
        code(
            """
import io
import os
import random
import time
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
if device.type == "cuda":
    print("Running on:", torch.cuda.get_device_name(0))
"""
        ),
        md(
            """
## Load a model

`sdxl-lightning` is the default: SDXL base with the 4-step Lightning LoRA
merged in. It gives good images in a few seconds per image on a T4.

`flux-schnell` is a stronger model, but the 12B transformer is a tight fit on
a T4. The cell loads it with fp16 weights and CPU offload. If your images come
out black or noisy, switch back to `sdxl-lightning` (or try 4-bit loading with
`bitsandbytes`).
"""
        ),
        code(
            """
MODEL = "sdxl-lightning"   # "sdxl-lightning" or "flux-schnell"

if MODEL == "sdxl-lightning":
    from diffusers import AutoPipelineForText2Image

    pipe = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
    ).to(device)
    pipe.load_lora_weights(
        "ByteDance/SDXL-Lightning",
        weight_name="sdxl_lightning_4step_unet.safetensors",
    )
    try:
        pipe.fuse_lora()
    except Exception as exc:
        print("fuse_lora skipped:", exc)
    pipe.set_progress_bar_config(disable=True)
    STEPS = 4
    GUIDANCE = 1.0
    print("Loaded SDXL-Lightning (4-step)")
elif MODEL == "flux-schnell":
    from diffusers import FluxPipeline

    pipe = FluxPipeline.from_pretrained(
        "black-forest-labs/FLUX.1-schnell",
        torch_dtype=torch.float16,
    )
    pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    STEPS = 4
    GUIDANCE = 0.0
    print("Loaded FLUX.1-schnell (4-step, CPU offload)")
else:
    raise ValueError(f"Unknown MODEL: {MODEL!r}")
"""
        ),
        md(
            """
## Helper functions

The next cell is `imagegen.py` from this repository, embedded so the notebook
works on its own in Colab. It contains aspect-ratio sizing, deterministic seed
derivation, contact sheets, image statistics and PNG prompt metadata, all in
plain NumPy/Python. The same file is unit-tested in the repository
(`python -m unittest discover -s tests -t .`).
"""
        ),
        code(
            "# --- imagegen.py (embedded; tools/build_notebook.py keeps this in sync) ---\n"
            + helpers
            + "# --- end imagegen.py ---"
        ),
        md(
            """
## Settings

- `PROMPTS`: one or more prompts. Each prompt gets `IMAGES_PER_PROMPT` images.
- `ASPECT`: `1:1`, `4:3`, `3:4`, `16:9`, `9:16` or `W:H` such as `3:2`.
- `SIZE`: target side length in pixels (1024 is the sweet spot for SDXL/FLUX).
- `BASE_SEED`: change it to explore; the seeds are derived deterministically.
- `NEGATIVE_PROMPT`: only used when CFG is active (guidance > 1), so it is
  ignored by the 4-step Lightning/schnell defaults.

Prompts are best written as one clear subject, then setting, then style, then
lighting: "a red fox sitting in fresh snow, pine forest, soft morning light,
photograph, shallow depth of field".
"""
        ),
        code(
            """
PROMPTS = [
    "a red fox sitting in fresh snow, pine forest at sunrise, soft light, wildlife photograph, shallow depth of field",
    "a cozy reading corner by a rainy window, warm lamp, stacked books, cat on a knitted blanket, photorealistic interior",
    "a futuristic electric motorcycle in a neon-lit city street at night, cinematic lighting, product shot",
    "a bowl of ramen on a wooden table, steam rising, soft window light, food photography, 50mm lens",
]
NEGATIVE_PROMPT = "blurry, low quality, watermark, text, logo, deformed"
ASPECT = "1:1"          # 1:1, 4:3, 3:4, 16:9, 9:16 or W:H
SIZE = 1024
IMAGES_PER_PROMPT = 2
BASE_SEED = 42

width, height = bucket_size(ASPECT, target_area=SIZE * SIZE, step=64)
print(f"Resolution: {width}x{height} for aspect {ASPECT}")
"""
        ),
        md(
            """
## Generate

Each image uses its own deterministic generator seed, so the same settings
reproduce the same images. Generation time is printed per image.
"""
        ),
        code(
            """
def generate(prompt, seed, width, height):
    generator = torch.Generator(device=device).manual_seed(int(seed))
    kwargs = dict(
        prompt=prompt,
        width=width,
        height=height,
        num_inference_steps=STEPS,
        generator=generator,
    )
    if MODEL == "flux-schnell":
        kwargs["guidance_scale"] = GUIDANCE
        kwargs["max_sequence_length"] = 256
    else:
        kwargs["guidance_scale"] = GUIDANCE
        if GUIDANCE > 1.0:
            kwargs["negative_prompt"] = NEGATIVE_PROMPT
    t0 = time.perf_counter()
    image = pipe(**kwargs).images[0]
    if device.type == "cuda":
        torch.cuda.synchronize()
    return image, time.perf_counter() - t0


images = []
records = []
for prompt_index, prompt in enumerate(PROMPTS):
    seeds = derive_seeds(BASE_SEED + prompt_index, IMAGES_PER_PROMPT)
    for seed in seeds:
        image, seconds = generate(prompt, seed, width, height)
        images.append(image)
        records.append({"prompt": prompt, "seed": seed, "seconds": seconds})
        print(f"[{len(images)}/{len(PROMPTS) * IMAGES_PER_PROMPT}] {seconds:.2f}s  seed={seed}  {prompt[:60]}...")

print(f"Generated {len(images)} images in {sum(r['seconds'] for r in records):.1f}s")
"""
        ),
        code(
            """
for record, image in zip(records, images):
    stats = image_stats(np.asarray(image))
    flag = "  <-- BLANK/BROKEN" if stats["constant"] else ""
    print(
        f"seed={record['seed']}  size={stats['shape'][1]}x{stats['shape'][0]}  "
        f"mean={stats['mean'][0]:.1f}  std={stats['std'][0]:.1f}{flag}"
    )

grid = make_grid([np.asarray(image) for image in images], cols=IMAGES_PER_PROMPT, pad=10, background=(24, 24, 24))
fig, ax = plt.subplots(figsize=(4 * IMAGES_PER_PROMPT, 4 * (len(images) // IMAGES_PER_PROMPT)))
ax.imshow(grid)
ax.axis("off")
plt.tight_layout()
plt.show()
"""
        ),
        md(
            """
## Save PNGs with prompt metadata

Files are written to `outputs/` and named `<prompt-slug>-<seed>.png`. Each PNG
carries `tEXt` chunks (`prompt`, `seed`, `model`, `steps`, `guidance`,
`size`) so you can see how an image was made in any metadata viewer or with
`png_read_text()`.
"""
        ),
        code(
            """
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def save_png(image, path, metadata):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    data = buffer.getvalue()
    for key, value in metadata.items():
        data = png_add_text(data, key, str(value))
    Path(path).write_bytes(data)


saved = []
for index, (record, image) in enumerate(zip(records, images), 1):
    name = f"{prompt_slug(record['prompt'], max_len=36)}-{record['seed']}.png"
    path = OUTPUT_DIR / name
    save_png(
        image,
        path,
        {
            "prompt": record["prompt"],
            "seed": record["seed"],
            "model": MODEL,
            "steps": STEPS,
            "guidance": GUIDANCE,
            "size": f"{image.width}x{image.height}",
        },
    )
    saved.append(path)
    print("Wrote", path, f"({path.stat().st_size / 1e6:.2f} MB)")

zip_path = "generated_images.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for path in saved:
        zf.write(path, arcname=path.name)
print(f"Zipped {len(saved)} images into {zip_path}")

# Inspect the metadata of the first file to confirm it was embedded.
print("Metadata of first image:", png_read_text(saved[0].read_bytes()))
"""
        ),
        md("## Save to Google Drive (optional)"),
        code(
            """
# from google.colab import drive
# import shutil
# drive.mount("/content/drive")
# for path in saved:
#     shutil.copy(path, f"/content/drive/MyDrive/{path.name}")
# print("Copied images to My Drive")
"""
        ),
        md(
            """
## T4 tips and troubleshooting

**Performance**

- SDXL-Lightning (4 steps) is typically a few seconds per 1024x1024 image on
  a T4. The first image is slower because the pipeline warms up.
- FLUX.1-schnell on a T4 is much slower (CPU offload moves the 12B transformer
  between RAM and VRAM for every step). Expect tens of seconds to minutes per
  image, and lower your expectations for 4-step quality at fp16.
- Reduce `SIZE` to 768 or 512 and `IMAGES_PER_PROMPT` to 1 while you are
  experimenting with prompts, then raise them for the final batch.
- Generated images are kept in RAM as PIL images. For large batches, save and
  clear `images` between rounds.

**Troubleshooting**

- `No GPU detected` -> Runtime -> Change runtime type -> T4 GPU, then
  Runtime -> Restart session.
- `ModuleNotFoundError: diffusers` -> run the `%pip install` cell again, then
  Runtime -> Restart session, then run from the top.
- Out of memory -> lower `SIZE`, set `IMAGES_PER_PROMPT = 1`, or restart the
  runtime. SDXL base at 1024x1024 in fp16 needs about 8-10 GB.
- `load_lora_weights` error -> make sure `diffusers` was installed with `-U`
  in the install cell; the SDXL-Lightning loading API has changed across
  diffusers versions.
- Black or noisy FLUX images -> T4 (compute capability 7.5) has no native
  bfloat16. Switch `MODEL = "sdxl-lightning"` or try 4-bit loading with
  `bitsandbytes`.
- `fuse_lora skipped` is harmless; generation still works.

**Prompt tips**

- One subject, then setting, then style, then lighting.
- Name the medium: "photograph, 50mm lens", "oil painting", "3D render",
  "flat vector illustration".
- Use `NEGATIVE_PROMPT` only if you raise `GUIDANCE` above 1.0 for SDXL.
"""
        ),
    ]


def build_notebook() -> dict:
    return {
        "cells": build_cells(),
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": [], "toc_visible": True},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def render() -> str:
    return json.dumps(build_notebook(), indent=1, ensure_ascii=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the Colab notebook")
    parser.add_argument("--check", action="store_true", help="only check that the notebook is up to date")
    args = parser.parse_args()

    text = render()
    if args.check:
        if not NOTEBOOK.exists():
            print(f"{NOTEBOOK} is missing", file=sys.stderr)
            return 1
        if NOTEBOOK.read_text(encoding="utf-8") != text:
            print(f"{NOTEBOOK} is out of date; run python tools/build_notebook.py", file=sys.stderr)
            return 1
        print(f"{NOTEBOOK} is up to date")
        return 0

    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK.write_text(text, encoding="utf-8", newline="\n")
    print(f"Wrote {NOTEBOOK}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
