"""Deterministic screenshot variants; expected coordinates come from drawing inputs.

Run ``python3 -m unittest -v test_image_variants``.  No API, chart attachments or
external fixtures are needed.  Raster tolerances below are chosen for JPEG
compression / pixel resampling, never fitted to the extractor's output.
"""
import io
import unittest

from PIL import Image, ImageDraw

from matcher import extract_candles


COUNT = 24


def make_chart(*, theme='dark', palette='red_green', scale=1, image_format='PNG',
               body_width=13, hollow=False, doji=False, clutter=True, jpeg_subsampling=0):
    """Return encoded pixels and independently known native-pixel OHLC locations."""
    background, grid, text = (('#171b24', '#303745', '#a5afc0') if theme == 'dark'
                              else ('#ffffff', '#e2e6eb', '#5b6471'))
    image = Image.new('RGB', (1024, 600), background)
    draw = ImageDraw.Draw(image)
    up, down = {'red_green': ('#e9434b', '#13a678'),
                'green_red': ('#13a678', '#e9434b'),
                'blue_orange': ('#276ef1', '#f28c28')}[palette]
    options = {'up_color': 'green' if palette == 'green_red' else 'red'}
    if palette == 'blue_orange':
        options['candle_colors'] = {'up': up, 'down': down}
    if clutter:
        for y in range(65, 410, 55):
            draw.line((12, y, 965, y), fill=grid)
            draw.text((972, y - 4), str(2000 - y), fill=text)
        draw.text((18, 10), 'EXAMPLE DAILY CANDLES  MA5  MA10', fill=up)
        draw.text((16, 446), 'VOLUME', fill=text)
        # Distinct moving-average colours, with candles painted over the lines.
        for color, first, last in [('#dc4386', 330, 270), ('#a37be9', 115, 355),
                                    ('#ba9b10', 235, 90), ('#00b9d3', 355, 195)]:
            draw.line((18, first, 952, last), fill=color, width=2)
        draw.line((12, 430, 1008, 430), fill=grid)
    expected = []
    for i in range(COUNT):
        x = 40 + i * 38
        top = 110 + abs(i - 7) * 7
        bottom = top if doji and i in (4, 11, 18) else top + 24 + (i % 5) * 4
        high, low = top - 16 - i % 3, bottom + 18 + i % 4
        is_up = i % 2 == 0
        color = up if is_up else down
        draw.line((x, high, x, low), fill=color)
        half = (body_width - 1) // 2
        draw.rectangle((x - half, top, x + half, bottom), outline=color,
                       fill=None if hollow else color)
        expected.append({'x': x, 'high_y': high, 'low_y': low,
                         'open_y': bottom if is_up else top,
                         'close_y': top if is_up else bottom})
        if clutter:
            draw.rectangle((x - half, 550 - 35 - i % 5 * 7, x + half, 550), fill=color)
    if scale != 1:
        image = image.resize((round(image.width * scale), round(image.height * scale)),
                             Image.Resampling.LANCZOS)
    x_scale, y_scale = image.width / 1024, image.height / 600
    for row in expected:
        for key, value in row.items():
            # Pixel centres transform this way under Pillow's resampling.
            row[key] = (value + .5) * (x_scale if key == 'x' else y_scale) - .5
    output = io.BytesIO()
    if image_format == 'JPEG':
        image.save(output, format='JPEG', quality=90, subsampling=jpeg_subsampling)
    else:
        image.save(output, format='PNG')
    tolerance = 2.5 if scale != 1 or image_format == 'JPEG' else 1
    return output.getvalue(), image.size, expected, options, tolerance


def variants():
    # Cross the common encodings, backgrounds and red/green conventions.
    for theme in ('dark', 'light'):
        for image_format in ('PNG', 'JPEG'):
            for palette in ('red_green', 'green_red', 'blue_orange'):
                yield dict(theme=theme, image_format=image_format, palette=palette)
    # Common JPEG 4:2:0 colour subsampling should not silently lose thin wicks.
    for theme in ('dark', 'light'):
        for palette in ('red_green', 'blue_orange'):
            yield dict(theme=theme, image_format='JPEG', palette=palette, jpeg_subsampling=2)
    # Scaling is checked against resampled coordinates, not the original size.
    for theme in ('dark', 'light'):
        for image_format in ('PNG', 'JPEG'):
            for scale in (.6, 2):
                yield dict(theme=theme, image_format=image_format, scale=scale)
    for theme in ('dark', 'light'):
        for body_width in (3, 7, 17):
            yield dict(theme=theme, body_width=body_width)
        yield dict(theme=theme, hollow=True)
        yield dict(theme=theme, doji=True)
        yield dict(theme=theme, hollow=True, doji=True, image_format='JPEG')


class ImageVariantTests(unittest.TestCase):
    def test_known_candles_across_screenshot_styles(self):
        for spec in variants():
            with self.subTest(**spec):
                data, (width, height), expected, options, tolerance = make_chart(**spec)
                result = extract_candles(data, **options)
                self.assertNotIn('error', result, result.get('error'))
                self.assertEqual(len(result['candles']), COUNT, 'one result per real candle')
                for index, (actual, wanted) in enumerate(zip(result['candles'], expected)):
                    with self.subTest(candle=index):
                        self.assertAlmostEqual(actual['x'] * width, wanted['x'], delta=tolerance)
                        for field in ('high_y', 'low_y', 'open_y', 'close_y'):
                            self.assertAlmostEqual(actual['pixel'][field] * height, wanted[field],
                                                   delta=tolerance, msg=f'{index}: {field}')
                        self.assertGreaterEqual(actual['high'], max(actual['open'], actual['close']))
                        self.assertLessEqual(actual['low'], min(actual['open'], actual['close']))


if __name__ == '__main__':
    unittest.main()
