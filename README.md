# colab-image-generation

Text-to-image in Google Colab on a **Tesla T4** with open diffusion models that
actually fit the free GPU:

| Mode | Model | Steps | Speed on T4 | License |
| --- | --- | --- | --- | --- |
| `sdxl-lightning` (default) | SDXL base + ByteDance SDXL-Lightning 4-step LoRA | 4 | seconds per image | base: CreativeML OpenRAIL++-M, LoRA: Apache-2.0 |
| `flux-schnell` (optional) | FLUX.1-schnell | 4 | much slower (CPU offload) | Apache-2.0 |

## Open in Colab

1. Push this repository to GitHub.
2. Open `notebooks/image_generation_t4.ipynb` in Colab. Direct link once pushed:

   ```text
   https://colab.research.google.com/github/<your-username>/colab-image-generation/blob/main/notebooks/image_generation_t4.ipynb
   ```

3. In Colab choose **Runtime -> Change runtime type -> T4 GPU**.
4. Run the cells from top to bottom. The first run installs `diffusers` and
   downloads the model weights (several GB).

## What the notebook does

1. Checks the GPU (name, VRAM, compute capability).
2. Installs `diffusers`, `transformers`, `accelerate` and friends.
3. Loads SDXL-Lightning (default) or FLUX.1-schnell (optional).
4. Generates every prompt in `PROMPTS` at the chosen aspect ratio with
   deterministic per-image seeds.
5. Prints per-image statistics (mean, std, blank detection) and shows a contact
   sheet.
6. Saves PNGs to `outputs/` named `<prompt-slug>-<seed>.png`, with `prompt`,
   `seed`, `model`, `steps`, `guidance` and `size` embedded as PNG `tEXt`
   metadata.
7. Zips the results (`generated_images.zip`) and has a commented cell to copy
   them to Google Drive.

## Settings

| Setting | Default | Notes |
| --- | --- | --- |
| `MODEL` | `sdxl-lightning` | Or `flux-schnell`. |
| `PROMPTS` | 4 example prompts | One subject, then setting, style, lighting. |
| `ASPECT` | `1:1` | `4:3`, `3:4`, `16:9`, `9:16` or `W:H`. |
| `SIZE` | `1024` | Target side length; `bucket_size` rounds to multiples of 64. |
| `IMAGES_PER_PROMPT` | `2` | Seeds are derived from `BASE_SEED + prompt index`. |
| `BASE_SEED` | `42` | Same settings reproduce the same images. |
| `NEGATIVE_PROMPT` | blurry/low quality/... | Only used when `GUIDANCE > 1.0` on SDXL. |

## How it works

- **Aspect buckets.** `bucket_size("16:9", target_area=1024*1024, step=64)`
  returns `(1344, 768)`: dimensions stay multiples of 64 and keep roughly one
  megapixel of area.
- **Seeds.** `derive_seeds(42, 3)` spawns deterministic 32-bit seeds from
  NumPy's `SeedSequence`, so each image is reproducible independently.
- **Metadata.** PNG `tEXt` chunks are inserted before `IEND` with a hand-built
  CRC, so no extra dependency is needed. Non-latin-1 characters in prompts are
  replaced rather than crashing the writer.
- **Contact sheet.** `make_grid` lays the generated images out in a padded
  grid for quick inspection.

## Model licenses

- SDXL base: CreativeML OpenRAIL++-M (use restrictions apply).
- SDXL-Lightning LoRA: Apache-2.0.
- FLUX.1-schnell: Apache-2.0.

Always check the model cards on Hugging Face before commercial use.

## Repository layout

```text
colab-image-generation/
  imagegen.py                        pure-NumPy/Python helpers (buckets, seeds, grid, PNG metadata)
  notebooks/image_generation_t4.ipynb the Colab notebook (self-contained)
  tools/build_notebook.py            rebuilds the notebook; embeds imagegen.py verbatim
  tests/test_imagegen.py             unit tests for the helpers
  requirements.txt
```

The notebook embeds `imagegen.py` so it works standalone in Colab. If you edit
`imagegen.py`, rebuild the notebook:

```bash
python tools/build_notebook.py
```

## Local tests

The helpers only need NumPy, so they can be tested without torch or a GPU:

```bash
pip install numpy
python -m unittest discover -s tests -t . -v
python tools/build_notebook.py --check
```

The model cells (pipeline download, generation) are written for Colab and are
not executed by the local test suite.

## License

[MIT](LICENSE)
