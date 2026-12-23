"""Visible neutral alpha pixels retain the existing preview-composited metric."""
import io
import unittest
import numpy as np
from PIL import Image, ImageDraw
import matcher


class AlphaImageXProfileTests(unittest.TestCase):
    def test_visible_monochrome_alpha_uses_preview_pixels_without_hidden_or_colour_leakage(self):
        def encode(image, **options):
            output = io.BytesIO()
            image.save(output, 'PNG', **options)
            return output.getvalue()

        image = Image.new('L', (640, 240), 25)
        draw = ImageDraw.Draw(image)
        for i in range(32):
            x, y = 10 + 20 * i, 35 + i * 4
            draw.line((x, y - 12, x, y + 12), fill=220)
            draw.rectangle((x - 2, y - 3, x + 2, y + 3), fill=220)
        pixels = np.asarray(image)
        rgba = image.convert('RGBA')
        rgba.putalpha(Image.fromarray(np.where(pixels == 25, 0, 255).astype('uint8')))
        transparent_raw = encode(rgba)
        evidence = matcher.image_x_profile(transparent_raw, [0, 0, 640, 240])
        self.assertIn('source_achromatic_alpha', evidence['mask_basis'])
        self.assertIsNone(evidence['query_candle_count'])
        self.assertIsNone(evidence['query_ohlc'])
        # Exact preview pixels, then the same retained vertical-run operation;
        # source RGB/hidden alpha never supplies y positions or counts.
        with matcher._screenshot_image(transparent_raw) as preview:
            actual = np.asarray(preview)
            self.assertEqual(preview.getpixel((0, 0)), (8, 16, 29))
        self.assertFalse(np.all(actual[..., 0] == actual[..., 1]))
        background = np.median(actual, axis=(0, 1))
        mask = np.max(np.abs(actual.astype(float) - background), axis=2) >= 60
        mask = matcher._vertical_profile_mask(mask)
        ys, xs = np.nonzero(mask)
        for i, count, mean_y in zip(evidence['observed_bins'], evidence['pixel_counts'], evidence['y_px']):
            selected = (xs >= i * 20) & (xs < (i + 1) * 20)
            self.assertEqual(count, int(selected.sum()))
            self.assertEqual(mean_y, float(ys[selected].mean()))
        palette = image.convert('P')
        transparent_palette = encode(palette, transparency=25)
        variants = [transparent_palette]
        hidden = np.asarray(rgba).copy()
        hidden[hidden[..., 3] == 0, :3] = [0, 55, 200]
        variants.append(encode(Image.fromarray(hidden)))
        for raw in variants:
            with self.subTest(format='indexed or hidden RGB'):
                other = matcher.image_x_profile(raw, [0, 0, 640, 240])
                for field in ('observed_bins', 'x_px', 'x_fraction', 'y_px', 'pixel_counts'):
                    self.assertEqual(other[field], evidence[field])
                with matcher._screenshot_image(raw) as preview:
                    np.testing.assert_array_equal(np.asarray(preview), actual)
        half = np.asarray(rgba).copy()
        half[half[..., 3] > 0, 3] = 128
        half_raw = encode(Image.fromarray(half))
        half_evidence = matcher.image_x_profile(half_raw, [0, 0, 640, 240])
        self.assertEqual(half_evidence['pixel_counts'], evidence['pixel_counts'])
        self.assertEqual(half_evidence['y_px'], evidence['y_px'])
        with matcher._screenshot_image(half_raw) as preview:
            self.assertEqual(preview.getpixel((10, 35)),
                tuple((220 * 128 + b * 127 + 127) // 255 for b in (8, 16, 29)))
        invisible = rgba.copy()
        invisible.putalpha(0)
        coloured = np.asarray(rgba).copy()
        coloured[coloured[..., 3] > 0, :3] = [0, 220, 220]
        for raw in (encode(invisible), encode(Image.fromarray(coloured))):
            with self.subTest(format='invisible or genuinely coloured'):
                with self.assertRaises(ValueError):
                    matcher.image_x_profile(raw, [0, 0, 640, 240])
        # The old opaque route remains byte-for-byte descriptor-equivalent
        # except its literal image digest to the same opaque RGB image.
        opaque = image.convert('RGBA')
        rgb = matcher.image_x_profile(encode(image.convert('RGB')), [0, 0, 640, 240])
        old_opaque = matcher.image_x_profile(encode(opaque), [0, 0, 640, 240])
        rgb.pop('source_image_sha256'); old_opaque.pop('source_image_sha256')
        self.assertEqual(rgb, old_opaque)


if __name__ == '__main__':
    unittest.main()
