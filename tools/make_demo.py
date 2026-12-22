#!/usr/bin/env python3
"""Regenerate the demo images in docs/.

    pip install numpy pillow matplotlib requests
    python tools/make_demo.py

Two parts:

1. External examples. The notebook's default prompts are sent to the public
   Pollinations.ai image API (its free Sana model, no GPU needed) so the
   README can show what these prompts look like. These images are NOT
   produced by the notebook itself -- the notebook runs SDXL-Lightning /
   FLUX.1-schnell on a Colab T4. The free tier allows one image every 45
   seconds and returns 768x768, so the script waits between requests and
   keeps the native size. Each PNG gets the same style of tEXt metadata the
   notebook writes, built with imagegen.png_add_text, and the metadata is
   read back with png_read_text to prove the round trip.

2. docs/aspect-buckets.svg: the sizes imagegen.bucket_size() returns for the
   common aspect ratios at SIZE = 1024, step = 64.

Outputs:

    docs/examples/<slug>.png     four external Sana examples (native size)
    docs/demo-contact-sheet.png  2x2 grid built with imagegen.make_grid
    docs/aspect-buckets.svg      bucket_size() diagram
    docs/metrics.json            stats + embedded metadata
"""
from __future__ import annotations

import io
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from imagegen import bucket_size, image_stats, make_grid, png_add_text, png_read_text, prompt_slug  # noqa: E402

DOCS = ROOT / "docs"
EXAMPLES = DOCS / "examples"
API = "https://image.pollinations.ai/prompt/"
MODEL = "sana"
ASPECT = "1:1"
SIZE = 1024
BASE_SEED = 42
EXTERNAL_SEED = 7
SPACING_SECONDS = 46  # free tier: 1 image every 45 s per network

# Same prompts as tools/build_notebook.py (PROMPTS).
PROMPTS = [
    "a red fox sitting in fresh snow, pine forest at sunrise, soft light, wildlife photograph, shallow depth of field",
    "a cozy reading corner by a rainy window, warm lamp, stacked books, cat on a knitted blanket, photorealistic interior",
    "a futuristic electric motorcycle in a neon-lit city street at night, cinematic lighting, product shot",
    "a bowl of ramen on a wooden table, steam rising, soft window light, food photography, 50mm lens",
]


def fetch(url: str, timeout: int = 180, attempts: int = 6) -> bytes:
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "colab-image-generation-docs/1.0"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            last_error = exc
            body = exc.read().decode("utf-8", "replace")[:160]
            print(f"  attempt {attempt} failed: HTTP {exc.code} {body}", flush=True)
            # 402 FREE_LIMIT clears after ~45 s; other errors get a shorter pause.
            time.sleep(25 if exc.code == 402 else 5 * attempt)
        except Exception as exc:  # noqa: BLE001 - network errors vary
            last_error = exc
            print(f"  attempt {attempt} failed: {exc}", flush=True)
            time.sleep(5 * attempt)
    raise RuntimeError(f"could not fetch {url}: {last_error}")


def aspect_svg(out_path: Path) -> None:
    """Draw the bucket_size() results to scale, one box per aspect ratio."""
    aspects = ["1:1", "4:3", "3:2", "3:4", "16:9", "9:16"]
    target_area = SIZE * SIZE
    entries = []
    for aspect in aspects:
        w, h = bucket_size(aspect, target_area=target_area, step=64)
        entries.append((aspect, w, h))

    width, height = 1280, 420
    font = "Inter, 'Segoe UI', -apple-system, BlinkMacSystemFont, Helvetica, Arial, sans-serif"
    accent = "#db2777"
    margin = 32
    parts = []
    # Scale every box so the largest side is 190 px, then lay out in a row.
    max_side = 190.0
    cursor = margin + 8
    baseline = 290
    for aspect, w, h in entries:
        scale = max_side / max(w, h)
        bw, bh = w * scale, h * scale
        x = cursor
        y = baseline - bh
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="6" fill="#fce7f3" stroke="{accent}" stroke-width="2"/>'
            f'<text x="{x + bw / 2:.1f}" y="{baseline + 24}" text-anchor="middle" font-size="15" font-weight="700" fill="#0b1220">{aspect}</text>'
            f'<text x="{x + bw / 2:.1f}" y="{baseline + 44}" text-anchor="middle" font-size="12.5" fill="#57606a">{w} × {h}</text>'
            f'<text x="{x + bw / 2:.1f}" y="{baseline + 61}" text-anchor="middle" font-size="11.5" fill="#9ca3af">{(w * h) / 1e6:.2f} MP</text>'
        )
        cursor += bw + 30

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="bucket_size aspect ratio diagram" font-family="{font}">
  <rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="18" fill="#ffffff" stroke="#d0d7de" stroke-width="1.5"/>
  <rect x="{margin}" y="28" width="6" height="46" rx="3" fill="{accent}"/>
  <text x="{margin + 20}" y="50" font-size="24" font-weight="800" fill="#0b1220">Aspect ratios → bucket_size(aspect, 1024 × 1024, step=64)</text>
  <text x="{margin + 20}" y="74" font-size="14" fill="#57606a">Every size is a multiple of 64 and keeps the area close to 1 megapixel — valid SDXL / FLUX inputs.</text>
  {''.join(parts)}
  <line x1="{margin}" y1="378" x2="{width - margin}" y2="378" stroke="#e5e7eb" stroke-width="1"/>
  <text x="{width / 2}" y="400" text-anchor="middle" font-size="13" fill="#57606a">Sizes computed live by imagegen.bucket_size() · change ASPECT and SIZE in the notebook to get any other shape</text>
</svg>
'''
    out_path.write_text(svg, encoding="utf-8", newline="\n")
    print("wrote", out_path.relative_to(ROOT), flush=True)
    return entries


def main() -> None:
    DOCS.mkdir(exist_ok=True)
    EXAMPLES.mkdir(exist_ok=True)
    width, height = bucket_size(ASPECT, target_area=SIZE * SIZE, step=64)
    print(f"size: {width}x{height}", flush=True)

    arrays = []
    records = []
    for index, prompt in enumerate(PROMPTS):
        slug = prompt_slug(prompt)
        seed = EXTERNAL_SEED + index
        params = urllib.parse.urlencode({"width": width, "height": height, "seed": seed, "model": MODEL, "nologo": "true"})
        url = f"{API}{urllib.parse.quote(prompt)}{'?' + params}"
        print(f"[{index + 1}/{len(PROMPTS)}] {slug} (seed {seed})", flush=True)
        if index:
            time.sleep(SPACING_SECONDS)
        t0 = time.perf_counter()
        raw = fetch(url)
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        if image.size != (width, height):
            print(f"  service returned {image.size[0]}x{image.size[1]} (native size kept; bucket_size asked for {width}x{height})", flush=True)
        rgb = np.asarray(image)
        stats = image_stats(rgb)

        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        png_bytes = png_add_text(buffer.getvalue(), "prompt", prompt)
        png_bytes = png_add_text(png_bytes, "seed", str(seed))
        png_bytes = png_add_text(png_bytes, "model", f"pollinations.ai {MODEL} (external example)")
        png_bytes = png_add_text(png_bytes, "note", "External FLUX example for the README; the notebook generates its own images on a Colab T4")
        embedded = png_read_text(png_bytes)
        out_file = EXAMPLES / f"{slug}.png"
        out_file.write_bytes(png_bytes)
        arrays.append(rgb)
        records.append(
            {
                "file": f"docs/examples/{slug}.png",
                "prompt": prompt,
                "seed": seed,
                "size": [int(image.size[0]), int(image.size[1])],
                "service": f"pollinations.ai ({MODEL})",
                "seconds": round(time.perf_counter() - t0, 1),
                "bytes": len(png_bytes),
                "mean": [round(v, 1) for v in stats["mean"]],
                "std": [round(v, 1) for v in stats["std"]],
                "constant": stats["constant"],
                "embedded_keys": sorted(embedded.keys()),
                "embedded_model": embedded.get("model"),
            }
        )
        print(f"  wrote {out_file.relative_to(ROOT)} ({len(png_bytes) / 1e3:.0f} kB, {time.perf_counter() - t0:.1f}s, std {stats['std'][0]:.0f})", flush=True)

    # --- contact sheet built with imagegen.make_grid ---------------------------
    grid = make_grid(arrays, cols=2, pad=14, background=(255, 255, 255))
    fig = plt.figure(figsize=(11.5, 12.3), facecolor="white")
    ax = fig.add_axes([0.02, 0.075, 0.96, 0.86])
    ax.imshow(grid)
    ax.set_axis_off()
    labels = ["1 · red fox in snow", "2 · reading corner", "3 · electric motorcycle", "4 · bowl of ramen"]
    cell = (grid.shape[0] - 3 * 14) / 2
    for i, label in enumerate(labels):
        row, col = divmod(i, 2)
        x = 14 + col * (cell + 14)
        y = 14 + row * (cell + 14)
        ax.text(x + 12, y + 26, label, fontsize=12.5, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.32", facecolor="#111827", edgecolor="none", alpha=0.82))
    fig.text(0.5, 0.965, "The four default prompts, rendered by an external text-to-image service (Pollinations.ai · Sana)",
             ha="center", fontsize=15, fontweight="bold", color="#0b1220")
    fig.text(0.5, 0.935, "External examples, not notebook output: in Colab the same prompts are generated by SDXL-Lightning on a T4 GPU at 1024 × 1024.",
             ha="center", fontsize=10.5, color="#57606a")
    fig.text(0.5, 0.045, "make_grid(images, cols=2) from imagegen.py · each PNG carries prompt / seed / model in tEXt metadata (png_add_text)",
             ha="center", fontsize=10, color="#57606a")
    fig.text(0.5, 0.018, "The free endpoint returns 768 × 768 images; the notebook sizes its own output with bucket_size('1:1', 1024 × 1024, 64) → 1024 × 1024",
             ha="center", fontsize=9.5, color="#9ca3af")
    fig.savefig(DOCS / "demo-contact-sheet.png", dpi=130, facecolor="white")
    plt.close(fig)
    print("wrote docs/demo-contact-sheet.png", flush=True)

    entries = aspect_svg(DOCS / "aspect-buckets.svg")

    summary = {
        "external_service": f"pollinations.ai ({MODEL})",
        "note": "README examples only; the notebook produces its own images with SDXL-Lightning / FLUX.1-schnell on a Colab T4 at bucket_size('1:1', 1024*1024, 64) = 1024x1024",
        "size": [width, height],
        "images": records,
        "bucket_sizes": [{"aspect": a, "width": w, "height": h, "megapixels": round(w * h / 1e6, 3)} for a, w, h in entries],
    }
    (DOCS / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("wrote docs/metrics.json", flush=True)


if __name__ == "__main__":
    main()
