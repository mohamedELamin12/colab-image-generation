# colab-image-generation

**Text-to-image in Google Colab on a free Tesla T4** with open diffusion models that actually fit the GPU: SDXL-Lightning (default, 4 steps) or FLUX.1-schnell (optional). Deterministic seeds, aspect-ratio buckets, blank-image checks, contact sheets and PNGs with their prompt and settings embedded as metadata.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mohamedELamin12/colab-image-generation/blob/main/notebooks/image_generation_t4.ipynb)
[![CI](https://github.com/mohamedELamin12/colab-image-generation/actions/workflows/ci.yml/badge.svg)](https://github.com/mohamedELamin12/colab-image-generation/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](requirements.txt)

| Mode | Model | Steps | Speed on a T4 | License |
| --- | --- | --- | --- | --- |
| `sdxl-lightning` (default) | SDXL base + ByteDance SDXL-Lightning 4-step LoRA | 4 | a few seconds per 1024×1024 image | base: CreativeML OpenRAIL++-M, LoRA: Apache-2.0 |
| `flux-schnell` (optional) | FLUX.1-schnell (12B, CPU offload) | 4 | much slower (tens of seconds to minutes per image) | Apache-2.0 |

---

## Table of contents

- [Visual tour](#visual-tour)
- [What you get](#what-you-get)
- [Open in Colab](#open-in-colab)
- [Notebook walkthrough](#notebook-walkthrough)
- [Settings](#settings)
- [How it works](#how-it-works)
  - [Aspect-ratio buckets](#aspect-ratio-buckets)
  - [Deterministic seeds](#deterministic-seeds)
  - [Generation](#generation)
  - [Quality check with `image_stats`](#quality-check-with-image_stats)
  - [PNG metadata](#png-metadata)
  - [Contact sheet](#contact-sheet)
- [Outputs](#outputs)
- [Models and licenses](#models-and-licenses)
- [T4 tips and troubleshooting](#t4-tips-and-troubleshooting)
- [Prompt tips](#prompt-tips)
- [Running locally and tests](#running-locally-and-tests)
- [Repository layout](#repository-layout)
- [Regenerating the README visuals](#regenerating-the-readme-visuals)
- [FAQ](#faq)
- [License](#license)

---

## Visual tour

### What the default prompts look like

![2×2 contact sheet of the four default prompts: red fox in snow, reading corner, electric motorcycle, bowl of ramen](docs/demo-contact-sheet.png)

> **About this image:** it is a *clearly-labelled external example*, not notebook output. The four default prompts from the notebook were sent to the free public [Pollinations.ai](https://pollinations.ai) endpoint (its Sana model, 768×768, one image per 45 s) by [`tools/make_demo.py`](tools/make_demo.py), then arranged with the same `imagegen.make_grid()` and tagged with the same `imagegen.png_add_text()` metadata helpers the notebook uses. The notebook itself generates its own images with **SDXL-Lightning on a Colab T4 at 1024×1024** — no GPU was available on the machine that built these docs, so real model output is not shown here. The individual examples live in [`docs/examples/`](docs/examples) with `prompt`, `seed`, `model` and a `note` in their PNG metadata.

### Aspect-ratio buckets

![Diagram of bucket_size() results for 1:1, 4:3, 3:2, 3:4, 16:9 and 9:16 at SIZE 1024](docs/aspect-buckets.svg)

### How the notebook works

![Pipeline: prompts → size → seeds → diffuse → check → save](docs/architecture.svg)

---

## What you get

- **A single self-contained notebook**, `notebooks/image_generation_t4.ipynb`. The helper module `imagegen.py` is embedded in it, so it runs in Colab without cloning anything else.
- **Two model modes** that fit a free T4: `sdxl-lightning` (default) and `flux-schnell`.
- **Batch generation** over a list of prompts, each with `IMAGES_PER_PROMPT` images and reproducible per-image seeds.
- **Sensible sizing**: `bucket_size()` turns an aspect ratio into width/height that are multiples of 64 and keep roughly one megapixel of area.
- **Automatic sanity check**: `image_stats()` reports mean, standard deviation and a `constant` flag so blank or broken outputs are easy to spot.
- **Metadata inside every PNG** (`prompt`, `seed`, `model`, `steps`, `guidance`, `size`) using a small dependency-free PNG `tEXt` writer.
- **A contact sheet**, a `generated_images.zip` archive and a commented cell for copying results to Google Drive.
- **Unit-tested helpers** that run on plain NumPy, no GPU or torch needed.

---

## Open in Colab

1. Click the badge above, or open this link:

   ```text
   https://colab.research.google.com/github/mohamedELamin12/colab-image-generation/blob/main/notebooks/image_generation_t4.ipynb
   ```

2. In Colab choose **Runtime → Change runtime type → T4 GPU** (free tier).
3. Run the cells from top to bottom. The first run installs `diffusers`, `transformers`, `accelerate` and friends and downloads the model weights (several GB).
4. Edit `PROMPTS`, `ASPECT`, `SIZE`, `IMAGES_PER_PROMPT` or `BASE_SEED` in the **Settings** cell, then run the generation cells again.

> Free Colab T4 sessions are time-limited and can disconnect. Save the ZIP or copy outputs to Google Drive before closing the tab.

---

## Notebook walkthrough

| # | Section | What it does |
| --- | --- | --- |
| 1 | Title and overview | Explains the two modes and what the notebook produces. |
| 2 | Check the GPU | Prints the CUDA device name, VRAM and compute capability (and warns if you are on CPU). |
| 3 | Install | `%pip install -q -U "diffusers>=0.31" "transformers>=4.45" accelerate safetensors sentencepiece protobuf`. |
| 4 | Imports and seed | Imports torch, diffusers, numpy, PIL, matplotlib; sets `SEED = 42` for reproducibility. |
| 5 | Load a model | Loads `sdxl-lightning` (SDXL base fp16 + 4-step LoRA, fused) or `flux-schnell` (fp16 with model CPU offload). Sets `STEPS` and `GUIDANCE`. |
| 6 | Helper functions | The full `imagegen.py` module embedded verbatim: `bucket_size`, `derive_seeds`, `prompt_slug`, `make_grid`, `image_stats`, `png_add_text`, `png_read_text`. |
| 7 | Settings | `PROMPTS`, `NEGATIVE_PROMPT`, `ASPECT`, `SIZE`, `IMAGES_PER_PROMPT`, `BASE_SEED`; prints the resolved `width × height`. |
| 8 | Generate | For each prompt and each derived seed, runs the pipeline, times it, prints per-image stats and shows the images. |
| 9 | Save PNGs with prompt metadata | Writes `outputs/<slug>-<seed>.png` with embedded `tEXt` chunks, zips them into `generated_images.zip`, and prints the metadata of the first file to confirm. |
| 10 | Save to Google Drive (optional) | Commented cell that mounts Drive and copies `outputs/` to `MyDrive`. |
| 11 | T4 tips and troubleshooting | Performance notes, common errors and prompt-writing advice. |

The model cells are written for Colab; the local test suite only executes the pure-NumPy helpers and the notebook structure check.

---

## Settings

All settings live in one cell:

| Setting | Default | Notes |
| --- | --- | --- |
| `MODEL` | `sdxl-lightning` | Or `"flux-schnell"`. |
| `PROMPTS` | 4 example prompts | One prompt per idea: subject, setting, style, lighting. |
| `NEGATIVE_PROMPT` | `"blurry, low quality, watermark, text, logo, deformed"` | Only passed when `GUIDANCE > 1.0` on SDXL. Lightning uses `GUIDANCE = 1.0`, so it is unused by default. |
| `ASPECT` | `"1:1"` | `1:1`, `4:3`, `3:4`, `16:9`, `9:16` or any `W:H` such as `3:2`. |
| `SIZE` | `1024` | Target side length; the area is `SIZE × SIZE` and dimensions are rounded to multiples of 64. |
| `IMAGES_PER_PROMPT` | `2` | Each prompt gets this many images with different seeds. |
| `BASE_SEED` | `42` | Seeds are derived from `BASE_SEED + prompt_index`. Change it to explore; keep it to reproduce. |

The four default prompts are:

1. *a red fox sitting in fresh snow, pine forest at sunrise, soft light, wildlife photograph, shallow depth of field*
2. *a cozy reading corner by a rainy window, warm lamp, stacked books, cat on a knitted blanket, photorealistic interior*
3. *a futuristic electric motorcycle in a neon-lit city street at night, cinematic lighting, product shot*
4. *a bowl of ramen on a wooden table, steam rising, soft window light, food photography, 50mm lens*

---

## How it works

### Aspect-ratio buckets

Diffusion models need width and height that are multiples of 64 (for the VAE and UNet downsampling), and they are trained around one megapixel. `bucket_size(aspect, target_area, step)`:

1. Parses `"W:H"` (or a pair of numbers) into a ratio.
2. Computes `width = sqrt(target_area × ratio)`, `height = width / ratio`.
3. Rounds both to the nearest multiple of `step` (64) and clamps to at least one step.

With `SIZE = 1024` (`target_area = 1024²`) the buckets are:

| `ASPECT` | Result | Megapixels |
| --- | --- | --- |
| `1:1` | 1024 × 1024 | 1.05 |
| `4:3` | 1152 × 896 | 1.03 |
| `3:2` | 1280 × 832 | 1.07 |
| `3:4` | 896 × 1152 | 1.03 |
| `16:9` | 1344 × 768 | 1.03 |
| `9:16` | 768 × 1344 | 1.03 |

Invalid input (non-positive numbers, malformed strings, `step < 1`) raises a `ValueError` with a clear message.

### Deterministic seeds

`derive_seeds(seed, count)` uses `numpy.random.SeedSequence(seed).spawn(count)` and turns each child into one 32-bit integer. The notebook calls `derive_seeds(BASE_SEED + prompt_index, IMAGES_PER_PROMPT)`, so every image has its own independent, reproducible seed:

| Prompt index | `derive_seeds(BASE_SEED + index, 2)` with `BASE_SEED = 42` |
| --- | --- |
| 0 | `2684470948`, `4091952314` |
| 1 | `3245521287`, `1692733417` |
| 2 | `2535795776`, `2706348293` |
| 3 | `384309742`, `2165957773` |

The seed is passed to a `torch.Generator` on the same device, so the same model, prompt, size and seed reproduce the same image.

### Generation

- **`sdxl-lightning`**: `stabilityai/stable-diffusion-xl-base-1.0` in fp16 + `ByteDance/SDXL-Lightning` LoRA `sdxl_lightning_4step_unet.safetensors`, fused with `pipe.fuse_lora()`. `STEPS = 4`, `GUIDANCE = 1.0` (no classifier-free guidance, so it is fast). If `fuse_lora()` fails, the notebook prints a note and continues.
- **`flux-schnell`**: `black-forest-labs/FLUX.1-schnell` in fp16 with `enable_model_cpu_offload()`, `STEPS = 4`, `GUIDANCE = 0.0`, `max_sequence_length = 256`.

Each image is timed; the notebook prints `[n/total] seconds  seed=...  prompt...`.

### Quality check with `image_stats`

Before showing or saving, every image goes through `image_stats(rgb)`, which returns:

| Key | Meaning |
| --- | --- |
| `shape` | `(height, width, channels)` |
| `mean` | Per-channel mean (0–255). |
| `std` | Per-channel standard deviation. |
| `min`, `max` | Pixel extremes. |
| `constant` | `True` when the overall std is below 0.001 — a blank or single-colour image. |

A `constant: True` image almost always means something went wrong (wrong dtype, broken LoRA, NaN); the notebook prints the stats next to each image so this is visible immediately.

### PNG metadata

`png_add_text(png_bytes, key, value)` inserts a PNG `tEXt` chunk (keyword + text, with a hand-built CRC32) right before `IEND`; `png_read_text(png_bytes)` parses them back. No extra dependency is needed. Non-Latin-1 characters are replaced rather than crashing the writer, and non-PNG input is rejected.

The notebook writes:

| Key | Example |
| --- | --- |
| `prompt` | the full prompt string |
| `seed` | `2684470948` |
| `model` | `sdxl-lightning` |
| `steps` | `4` |
| `guidance` | `1.0` |
| `size` | `1024x1024` |

Inspect them with the notebook's own `png_read_text(Path("outputs/<file>.png").read_bytes())`, with ImageMagick (`identify -verbose file.png`), or with any PNG metadata viewer.

### Contact sheet

`make_grid(images, cols=None, pad=8, background=(255, 255, 255))` places equal-sized RGB arrays in a padded grid (default columns = `ceil(sqrt(n))`) and returns one array. It raises clear errors for empty lists, mismatched shapes and invalid padding.

---

## Outputs

After a full run the Colab session contains:

```text
outputs/
  a-red-fox-sitting-in-fresh-snow-pine-2684470948.png
  a-red-fox-sitting-in-fresh-snow-pine-4091952314.png
  a-cozy-reading-corner-by-a-rainy-win-3245521287.png
  ...                                   (one PNG per prompt × image, max 36-char slug + seed)
generated_images.zip                    all PNGs above, deflate-compressed
```

- **File name**: `prompt_slug(prompt, max_len=36) + "-" + seed + ".png"`. The slug is lowercase `a–z`, `0–9` and dashes; empty slugs become `image`.
- **ZIP**: `generated_images.zip` in the Colab working directory (`/content`), ready to download from the Files panel.
- **Drive**: uncomment the last cell to mount Google Drive and copy every PNG to `MyDrive/`.

---

## Models and licenses

| Model | Hugging Face ID | License |
| --- | --- | --- |
| SDXL base 1.0 | `stabilityai/stable-diffusion-xl-base-1.0` | CreativeML OpenRAIL++-M (use restrictions apply) |
| SDXL-Lightning 4-step LoRA | `ByteDance/SDXL-Lightning` | Apache-2.0 |
| FLUX.1-schnell | `black-forest-labs/FLUX.1-schnell` | Apache-2.0 |

The code in this repository is MIT-licensed. Model weights are **not** included and remain under their own licenses — always check the model cards on Hugging Face before commercial use. You are responsible for the prompts you run and how you use the outputs.

---

## T4 tips and troubleshooting

**Performance**

- SDXL-Lightning (4 steps) is typically a few seconds per 1024×1024 image on a T4. The first image is slower while the pipeline warms up.
- FLUX.1-schnell on a T4 is much slower: CPU offload moves the 12B transformer between RAM and VRAM every step. Expect tens of seconds to minutes per image.
- While experimenting with prompts, lower `SIZE` to 768 or 512 and set `IMAGES_PER_PROMPT = 1`, then raise them for the final batch.
- Generated images are kept in RAM as PIL images; for very large batches, save and clear `images` between rounds.

**Troubleshooting**

| Symptom | Fix |
| --- | --- |
| `No GPU detected` | Runtime → Change runtime type → T4 GPU, then Runtime → Restart session. |
| `ModuleNotFoundError: diffusers` | Run the `%pip install` cell again, then Runtime → Restart session, then run from the top. |
| Out of memory | Lower `SIZE`, set `IMAGES_PER_PROMPT = 1`, or restart the runtime. SDXL base at 1024×1024 in fp16 needs about 8–10 GB. |
| `load_lora_weights` error | Make sure `diffusers` was installed with `-U`; the SDXL-Lightning loading API has changed across diffusers versions. |
| Black or noisy FLUX images | A T4 (compute capability 7.5) has no native bfloat16. Switch `MODEL = "sdxl-lightning"`, or look into 4-bit loading with `bitsandbytes`. |
| `fuse_lora skipped` | Harmless — generation still works. |

---

## Prompt tips

- **Order**: one clear subject → setting → style/medium → lighting.
- **Name the medium**: "wildlife photograph, 50mm lens", "oil painting", "3D render", "flat vector illustration".
- **One idea per prompt**; run several seeds to explore instead of cramming everything into one sentence.
- Keep prompts in `PROMPTS` as plain Python strings; each gets its own derived seeds automatically.

---

## Running locally and tests

The helpers only need NumPy, so they can be tested without torch or a GPU:

```bash
pip install numpy
python -m unittest discover -s tests -t . -v      # 17 tests
python tools/build_notebook.py --check            # notebook is in sync with imagegen.py
```

`tools/build_notebook.py` rebuilds `notebooks/image_generation_t4.ipynb` and embeds `imagegen.py` verbatim. After editing `imagegen.py` (or the notebook text), run:

```bash
python tools/build_notebook.py
```

The model cells (pipeline download, generation) are written for Colab and are **not** executed by the local test suite or CI.

---

## Repository layout

```text
colab-image-generation/
  imagegen.py                         pure-NumPy/Python helpers (buckets, seeds, slug, grid, stats, PNG metadata)
  notebooks/image_generation_t4.ipynb the Colab notebook (self-contained, imagegen.py embedded)
  tools/build_notebook.py             rebuilds the notebook; `--check` verifies it is in sync
  tools/make_demo.py                  regenerates docs/ (external examples, contact sheet, aspect diagram)
  tests/test_imagegen.py              17 unit tests for the helpers
  docs/                               architecture.svg, aspect-buckets.svg, demo-contact-sheet.png, examples/
  requirements.txt                    Colab pip requirements and local test note
  .github/workflows/ci.yml            unittest + build_notebook.py --check on Python 3.11
```

---

## Regenerating the README visuals

```bash
pip install numpy pillow matplotlib
python tools/make_demo.py
```

What it does:

1. Sends the four default prompts to Pollinations.ai's free endpoint (Sana model) with a 46-second gap (free tier: one image per 45 s). Native output is 768×768 and is kept as-is.
2. Adds `prompt`, `seed`, `model` and `note` metadata with `imagegen.png_add_text()` and reads it back with `png_read_text()`.
3. Builds `docs/demo-contact-sheet.png` with `imagegen.make_grid()` and writes `docs/metrics.json` with the stats.
4. Draws `docs/aspect-buckets.svg` from live `bucket_size()` results.

`docs/architecture.svg` is hand-written SVG. Because the external endpoint's free model and rate limit change over time, the script retries on HTTP 402 and is only meant for refreshing the README pictures — the notebook does not depend on it.

---

## FAQ

**Is the contact sheet produced by SDXL-Lightning?** No. It is an external example from Pollinations.ai (Sana), labelled as such in the image, its caption and its PNG metadata, because the docs were built on a machine without a GPU. The notebook is the real SDXL-Lightning / FLUX.1-schnell pipeline; run it on a Colab T4 to get genuine output.

**Why are the example images 768×768 when `SIZE` is 1024?** The free external endpoint returns 768×768. The notebook itself uses `bucket_size("1:1", 1024*1024, 64)` → 1024×1024.

**Do I need to clone the repo to use the notebook?** No. Open it from GitHub in Colab; `imagegen.py` is embedded in the notebook.

**Can I run it on CPU?** Technically yes, but SDXL on CPU is extremely slow. The notebook is designed for a free T4.

**Why is `NEGATIVE_PROMPT` ignored by default?** SDXL-Lightning uses `GUIDANCE = 1.0`, which disables classifier-free guidance, so there is no negative prompt pass. Raise `GUIDANCE` above 1.0 to enable it (slower).

**Can I use my own prompts?** Yes — edit the `PROMPTS` list. Each entry gets `IMAGES_PER_PROMPT` images with seeds derived from `BASE_SEED + prompt_index`.

**Are the images copyrighted?** The code is MIT. Outputs depend on the model licenses and your prompts; review the model cards and any applicable rules before publishing or selling images.

---

## License

[MIT](LICENSE) for the code. Model weights are covered by their own licenses (see [Models and licenses](#models-and-licenses)).
