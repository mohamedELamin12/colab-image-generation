"""Pure-NumPy/Python helpers for the image generation notebook.

The notebook loads a diffusion pipeline (SDXL-Lightning or FLUX.1-schnell),
generates images on the T4 GPU, and calls these helpers for aspect-ratio
sizing, deterministic seeds, contact sheets and PNG prompt metadata. Keeping
this module free of torch/diffusers means it can be unit-tested anywhere.
"""

from __future__ import annotations

import re
import struct
import zlib

import numpy as np

__all__ = [
    "bucket_size",
    "derive_seeds",
    "prompt_slug",
    "make_grid",
    "image_stats",
    "png_add_text",
    "png_read_text",
]

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def bucket_size(aspect="1:1", target_area=1024 * 1024, step=64):
    """Return ``(width, height)`` with roughly ``target_area`` pixels at ``aspect``.

    Width and height are rounded to multiples of ``step`` (64 is friendly to
    SDXL and FLUX) so the dimensions stay valid model inputs.
    """
    if isinstance(aspect, str):
        parts = aspect.split(":")
        if len(parts) != 2:
            raise ValueError(f"aspect must look like '16:9', got {aspect!r}")
        try:
            w_ratio, h_ratio = float(parts[0]), float(parts[1])
        except ValueError as exc:
            raise ValueError(f"aspect must look like '16:9', got {aspect!r}") from exc
    else:
        try:
            w_ratio, h_ratio = float(aspect[0]), float(aspect[1])
        except (TypeError, IndexError, ValueError) as exc:
            raise ValueError("aspect must be 'W:H' or a pair of positive numbers") from exc
    if w_ratio <= 0 or h_ratio <= 0:
        raise ValueError("aspect ratio values must be positive")
    if target_area <= 0:
        raise ValueError("target_area must be positive")
    step = int(step)
    if step < 1:
        raise ValueError("step must be >= 1")

    ratio = w_ratio / h_ratio
    width = float(np.sqrt(float(target_area) * ratio))
    height = width / ratio
    w = max(step, int(round(width / step)) * step)
    h = max(step, int(round(height / step)) * step)
    return int(w), int(h)


def derive_seeds(seed, count):
    """Return ``count`` deterministic 32-bit seeds derived from ``seed``."""
    count = int(count)
    if count < 0:
        raise ValueError("count must be >= 0")
    if count == 0:
        return []
    sequence = np.random.SeedSequence(int(seed))
    seeds = []
    for child in sequence.spawn(count):
        value = int(child.generate_state(1, dtype=np.uint32)[0])
        seeds.append(value)
    return seeds


def prompt_slug(prompt, max_len=40):
    """Turn a prompt into a short lowercase filename-safe slug."""
    max_len = int(max_len)
    if max_len < 1:
        raise ValueError("max_len must be >= 1")
    slug = re.sub(r"[^a-z0-9]+", "-", str(prompt).lower()).strip("-")
    if not slug:
        return "image"
    return slug[:max_len].rstrip("-") or "image"


def make_grid(images, cols=None, pad=8, background=(255, 255, 255)):
    """Arrange equal-sized images into a single contact-sheet array."""
    arrays = []
    for image in images:
        arr = np.asarray(image)
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=2)
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise ValueError("each image must be HxW, HxWx3 or HxWx4")
        arrays.append(np.clip(arr[..., :3], 0, 255).astype(np.uint8))
    if not arrays:
        raise ValueError("need at least one image")
    shapes = {arr.shape for arr in arrays}
    if len(shapes) != 1:
        raise ValueError("all images must have the same shape")
    pad = int(pad)
    if pad < 0:
        raise ValueError("pad must be >= 0")

    count = len(arrays)
    height, width = arrays[0].shape[:2]
    cols = int(cols) if cols else int(np.ceil(np.sqrt(count)))
    cols = max(1, min(cols, count))
    rows = int(np.ceil(count / cols))

    canvas = np.empty(
        (rows * height + (rows + 1) * pad, cols * width + (cols + 1) * pad, 3),
        dtype=np.uint8,
    )
    canvas[:] = np.asarray(background, dtype=np.uint8).reshape(1, 1, 3)
    for index, arr in enumerate(arrays):
        row, col = divmod(index, cols)
        y = pad + row * (height + pad)
        x = pad + col * (width + pad)
        canvas[y:y + height, x:x + width] = arr
    return canvas


def image_stats(rgb):
    """Summary statistics used to spot blank or broken generations."""
    arr = np.asarray(rgb)
    if arr.ndim == 2:
        arr = arr[..., None]
    if arr.ndim != 3 or arr.shape[2] not in (1, 3, 4):
        raise ValueError("expected an HxW, HxWx3 or HxWx4 image")
    if arr.size == 0:
        raise ValueError("image is empty")
    pixels = arr[..., :3].astype(np.float32).reshape(-1, arr.shape[2] if arr.shape[2] < 3 else 3)
    return {
        "shape": tuple(int(v) for v in arr.shape),
        "mean": [float(v) for v in pixels.mean(axis=0)],
        "std": [float(v) for v in pixels.std(axis=0)],
        "min": float(pixels.min()),
        "max": float(pixels.max()),
        "constant": bool(float(pixels.std()) < 1e-3),
    }


def _chunk(kind, data):
    return (
        struct.pack(">I", len(data))
        + kind
        + data
        + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    )


def _iter_chunks(png_bytes):
    position = len(PNG_SIGNATURE)
    while position + 8 <= len(png_bytes):
        (length,) = struct.unpack(">I", png_bytes[position:position + 4])
        kind = png_bytes[position + 4:position + 8]
        end = position + 12 + length
        if end > len(png_bytes):
            raise ValueError("truncated PNG chunk")
        yield kind, png_bytes[position + 8:position + 8 + length], position, end
        position = end


def png_add_text(png_bytes, key, value):
    """Insert a ``tEXt`` metadata chunk into PNG bytes and return the new bytes.

    The keyword must be 1..79 latin-1 characters. Non-latin-1 characters in
    the value are replaced so arbitrary prompts never crash the writer.
    """
    png_bytes = bytes(png_bytes)
    if png_bytes[:8] != PNG_SIGNATURE:
        raise ValueError("not a PNG file")
    key_bytes = str(key).encode("latin-1")
    if not 1 <= len(key_bytes) <= 79:
        raise ValueError("PNG text keyword must be 1..79 latin-1 bytes")
    if b"\x00" in key_bytes:
        raise ValueError("PNG text keyword may not contain NUL")
    value_bytes = str(value).encode("latin-1", "replace")
    if b"\x00" in value_bytes:
        value_bytes = value_bytes.replace(b"\x00", b" ")
    for kind, _, start, _ in _iter_chunks(png_bytes):
        if kind == b"IEND":
            chunk = _chunk(b"tEXt", key_bytes + b"\x00" + value_bytes)
            return png_bytes[:start] + chunk + png_bytes[start:]
    raise ValueError("PNG has no IEND chunk")


def png_read_text(png_bytes):
    """Return ``{keyword: text}`` for every ``tEXt`` chunk in PNG bytes."""
    png_bytes = bytes(png_bytes)
    if png_bytes[:8] != PNG_SIGNATURE:
        raise ValueError("not a PNG file")
    out = {}
    for kind, data, _, _ in _iter_chunks(png_bytes):
        if kind == b"tEXt" and b"\x00" in data:
            key, value = data.split(b"\x00", 1)
            out[key.decode("latin-1")] = value.decode("latin-1")
    return out
