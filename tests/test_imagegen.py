import struct
import unittest
import zlib

import numpy as np

from imagegen import (
    bucket_size,
    derive_seeds,
    image_stats,
    make_grid,
    png_add_text,
    png_read_text,
    prompt_slug,
)


def tiny_png(width=1, height=1):
    """Build a valid 8-bit RGB PNG without PIL."""
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * width for _ in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)

    def chunk(kind, data):
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


class BucketTests(unittest.TestCase):
    def test_square(self):
        self.assertEqual(bucket_size("1:1"), (1024, 1024))

    def test_common_ratios_are_multiples_of_64_and_close_to_requested(self):
        for aspect, w_ratio, h_ratio in [("16:9", 16, 9), ("9:16", 9, 16), ("4:3", 4, 3), ("3:4", 3, 4)]:
            width, height = bucket_size(aspect)
            self.assertEqual(width % 64, 0)
            self.assertEqual(height % 64, 0)
            requested = w_ratio / h_ratio
            actual = width / height
            self.assertLess(abs(actual - requested) / requested, 0.08, aspect)
            self.assertLess(abs(width * height - 1024 * 1024) / (1024 * 1024), 0.12, aspect)

    def test_pair_input_and_custom_area(self):
        self.assertEqual(bucket_size((2, 1), target_area=512 * 512), (704, 384))
        self.assertEqual(bucket_size("1:1", target_area=512 * 512, step=32), (512, 512))

    def test_invalid_inputs(self):
        for bad in ["wide", "16", "0:9", "-1:2", "a:b"]:
            with self.assertRaises(ValueError):
                bucket_size(bad)
        with self.assertRaises(ValueError):
            bucket_size("1:1", target_area=0)
        with self.assertRaises(ValueError):
            bucket_size("1:1", step=0)


class SeedTests(unittest.TestCase):
    def test_seeds_are_deterministic_unique_and_32_bit(self):
        first = derive_seeds(42, 5)
        second = derive_seeds(42, 5)
        other = derive_seeds(43, 5)
        self.assertEqual(first, second)
        self.assertNotEqual(first, other)
        self.assertEqual(len(set(first)), 5)
        self.assertTrue(all(0 <= value < 2**32 for value in first))

    def test_zero_and_negative_count(self):
        self.assertEqual(derive_seeds(1, 0), [])
        with self.assertRaises(ValueError):
            derive_seeds(1, -1)


class SlugTests(unittest.TestCase):
    def test_slug(self):
        self.assertEqual(prompt_slug("A red fox, in the snow!"), "a-red-fox-in-the-snow")
        self.assertEqual(prompt_slug("   "), "image")
        self.assertEqual(prompt_slug("!!!", max_len=10), "image")
        self.assertEqual(len(prompt_slug("word " * 50, max_len=12)), 12)
        self.assertFalse(prompt_slug("hello world", max_len=6).endswith("-"))
        with self.assertRaises(ValueError):
            prompt_slug("x", max_len=0)


class GridTests(unittest.TestCase):
    def test_grid_layout_and_padding(self):
        red = np.full((4, 6, 3), (255, 0, 0), dtype=np.uint8)
        green = np.full((4, 6, 3), (0, 255, 0), dtype=np.uint8)
        blue = np.full((4, 6, 3), (0, 0, 255), dtype=np.uint8)

        grid = make_grid([red, green, blue], cols=2, pad=2, background=(10, 20, 30))

        self.assertEqual(grid.shape, (2 * 4 + 3 * 2, 2 * 6 + 3 * 2, 3))
        self.assertEqual(tuple(grid[0, 0]), (10, 20, 30))  # padding
        np.testing.assert_array_equal(grid[2:6, 2:8], red)
        np.testing.assert_array_equal(grid[2:6, 10:16], green)
        np.testing.assert_array_equal(grid[8:12, 2:8], blue)
        np.testing.assert_array_equal(grid[8:12, 10:16], np.full((4, 6, 3), (10, 20, 30)))  # empty cell

    def test_default_columns_and_grayscale_and_rgba(self):
        gray = np.full((2, 2), 100, dtype=np.uint8)
        rgba = np.full((2, 2, 4), (1, 2, 3, 4), dtype=np.uint8)
        grid = make_grid([gray, rgba], pad=0)
        self.assertEqual(grid.shape, (2, 4, 3))  # default cols = ceil(sqrt(2)) = 2
        np.testing.assert_array_equal(grid[0, 0], (100, 100, 100))
        np.testing.assert_array_equal(grid[0, 2], (1, 2, 3))

    def test_errors(self):
        with self.assertRaises(ValueError):
            make_grid([])
        with self.assertRaises(ValueError):
            make_grid([np.zeros((2, 2, 3)), np.zeros((3, 3, 3))])
        with self.assertRaises(ValueError):
            make_grid([np.zeros((2, 2, 3))], pad=-1)
        with self.assertRaises(ValueError):
            make_grid([np.zeros((2, 2, 2))])
        with self.assertRaises(ValueError):
            make_grid([np.zeros((4,))])


class StatsTests(unittest.TestCase):
    def test_constant_image_is_flagged(self):
        stats = image_stats(np.full((8, 8, 3), 128, dtype=np.uint8))
        self.assertTrue(stats["constant"])
        self.assertEqual(stats["shape"], (8, 8, 3))
        self.assertEqual(stats["min"], 128.0)
        self.assertEqual(stats["max"], 128.0)
        self.assertEqual(stats["mean"], [128.0, 128.0, 128.0])

    def test_gradient_is_not_constant(self):
        ramp = np.tile(np.arange(16, dtype=np.uint8), (8, 1))[..., None]
        rgb = np.repeat(ramp, 3, axis=2)
        stats = image_stats(rgb)
        self.assertFalse(stats["constant"])
        self.assertGreater(stats["std"][0], 4.0)
        self.assertEqual(stats["mean"][0], float(np.arange(16).mean()))

    def test_errors(self):
        with self.assertRaises(ValueError):
            image_stats(np.zeros((0, 0, 3)))
        with self.assertRaises(ValueError):
            image_stats(np.zeros((4, 4, 2)))


class PngMetadataTests(unittest.TestCase):
    def test_round_trip(self):
        png = tiny_png(2, 2)
        updated = png_add_text(png, "prompt", "a red fox, 4-step SDXL")
        updated = png_add_text(updated, "seed", "12345")
        self.assertNotEqual(updated, png)
        self.assertTrue(updated.startswith(b"\x89PNG\r\n\x1a\n"))

        meta = png_read_text(updated)
        self.assertEqual(meta["prompt"], "a red fox, 4-step SDXL")
        self.assertEqual(meta["seed"], "12345")
        self.assertEqual(png_read_text(png), {})
        # The original chunks are still intact: the PNG still ends with IEND.
        self.assertTrue(updated.endswith(b"\x00\x00\x00\x00IEND\xaeB`\x82"))

    def test_non_latin1_value_is_replaced_not_crashing(self):
        png = png_add_text(tiny_png(), "prompt", "caf\u00e9 \u2603")
        self.assertEqual(png_read_text(png)["prompt"], "caf\u00e9 ?")

    def test_nul_in_value_is_sanitised(self):
        png = png_add_text(tiny_png(), "note", "a\x00b")
        self.assertEqual(png_read_text(png)["note"], "a b")

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            png_add_text(b"not a png", "k", "v")
        with self.assertRaises(ValueError):
            png_read_text(b"not a png")
        with self.assertRaises(ValueError):
            png_add_text(tiny_png(), "", "v")
        with self.assertRaises(ValueError):
            png_add_text(tiny_png(), "k" * 80, "v")
        with self.assertRaises(ValueError):
            png_add_text(tiny_png(), "bad\x00key", "v")
        # PNG with no IEND chunk
        with self.assertRaises(ValueError):
            png_add_text(tiny_png()[:-12], "k", "v")
        # Truncated chunk
        with self.assertRaises(ValueError):
            png_read_text(tiny_png()[:-20])


if __name__ == "__main__":
    unittest.main()
