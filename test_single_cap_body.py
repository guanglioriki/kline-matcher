"""Literal finite regression; semantic replies below are offline test stubs."""
import io
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import matcher
import server


def drawn_raw(stem_width, antialias, origin):
    rgb = np.full((130, 430, 3), 25, np.uint8)
    for i in range(20):
        x, top = 15 + 20*i, 60 + i % 3
        bottom = top + i % 3
        colour = (250, 48, 48) if i % 2 == 0 else (0, 189, 128)
        if antialias:
            # A body fringe in the short-body origin; a mark fringe in the
            # long-body origin. Their actual composited pixels are identical.
            rgb[top-3:bottom+4, x-1:x+stem_width] = np.rint(.7*25 + .3*np.asarray(colour)).astype(np.uint8)
        if origin == 'short_body':
            for y in range(20, 111):
                rgb[y, x:x+stem_width] = (colour[0], colour[1] + y % 2, colour[2])
            rgb[top:bottom+1, x-1:x+stem_width] = colour
        elif origin == 'long_body_with_mark':
            for y in range(20, 111):
                rgb[y, x:x+stem_width] = (colour[0], colour[1] + y % 2, colour[2])
            # Filled long body plus an independent same-colour local mark.
            rgb[top:bottom+1, x-1:x+stem_width] = colour
        else:
            raise AssertionError('undefined drawing origin')
    output = io.BytesIO()
    Image.fromarray(rgb).save(output, 'PNG')
    return output.getvalue()


class SingleCapBodyTests(unittest.TestCase):
    def test_same_rgb_single_internal_cap_cannot_authorize_an_entire_axis_as_body(self):
        palette = {'up': '#fa3030', 'down': '#00bd80'}
        reading = {'is_candlestick': True, 'start_to_end': 'flat',
                   'trend': 'OFFLINE受控主图语义，非真实API', 'plot_bounds': [0, 0, 1, 1],
                   'candle_colors': palette, 'price_anchors': [], 'price_scale': 'linear'}
        for antialias in (False, True):
            raw = drawn_raw(3, antialias, 'short_body')
            self.assertEqual(raw, drawn_raw(3, antialias, 'long_body_with_mark'))
            for mode in ('strict', 'partial', 'body'):
                with self.subTest(antialias=antialias, ambiguous_mode=mode):
                    layout = {}
                    result = matcher.extract_candles(raw, candle_colors=palette,
                        allow_partial=mode != 'strict', body_only=mode == 'body', grid_provenance=layout)
                    self.assertTrue(result.get('error'))
                    self.assertFalse(result.get('pixel_verified'))
                    self.assertFalse(any(result.get('candles', [])))
                    if mode != 'body':
                        self.assertEqual(layout.get('kind'), 'supported_candle_layout_v1')
                        self.assertEqual(layout.get('length'), 20)
                        self.assertEqual(layout.get('captured_before'), 'late_ohlc_uncertainty_and_ambiguity_pruning')
            with self.subTest(antialias=antialias, route='existing_image_reference'), \
                 patch('server.deepseek_key', return_value='offline-placeholder'), \
                 patch('server.deepseek_read', return_value=reading) as semantic, \
                 patch('server.api_price_calibration', side_effect=server.APIError('no readable numbers', 422)):
                analysis = server.deepseek_extract(raw, None, 'red', palette)
                self.assertEqual(semantic.call_count, 1)
                self.assertEqual(analysis.get('analysis_kind'), 'pixel_ink_v1')
                self.assertEqual(analysis['field_mode'], 'pixel_ink')
                self.assertEqual(analysis['price_basis'], 'shape_only')
                self.assertIsNone(analysis.get('price_calibration'))
                self.assertEqual(analysis['candles'], [None]*20)
                self.assertEqual(analysis['pixel_evidence']['query_length'], 20)
                self.assertEqual(analysis['pixel_evidence']['positions'], list(range(20)))
                self.assertIsNone(analysis['pixel_evidence'].get('query_ohlc'))
                self.assertEqual(analysis['body_direction_verification'], 'unverified')
                self.assertEqual(analysis['source_identity']['status'], 'unknown')
                server.validate_image_analysis(analysis)

            # Original two-column positive controls must keep their literal OC;
            # no drawing truth or inferred values are given to the extractor.
            raw = drawn_raw(2, antialias, 'short_body')
            for mode in ('strict', 'partial', 'body'):
                with self.subTest(antialias=antialias, positive_mode=mode):
                    result = matcher.extract_candles(raw, candle_colors=palette,
                        allow_partial=mode != 'strict', body_only=mode == 'body')
                    self.assertTrue(result.get('pixel_verified'), result.get('error'))
                    self.assertEqual(len(result['candles']), 20)
                    self.assertGreaterEqual(sum(c is not None for c in result['candles']), 8)
                    if mode != 'body':
                        self.assertTrue(all(result['candles']))
                    for i, candle in enumerate(result['candles']):
                        if candle is None:
                            continue
                        top, bottom = 60+i % 3, 60+2*(i % 3)
                        op, cl = (bottom, top) if i % 2 == 0 else (top, bottom)
                        self.assertAlmostEqual(candle['pixel']['open_y']*130, op)
                        self.assertAlmostEqual(candle['pixel']['close_y']*130, cl)
                        if mode == 'body':
                            self.assertIsNone(candle['high']); self.assertIsNone(candle['low'])
                            self.assertIsNone(candle['pixel']['high_y']); self.assertIsNone(candle['pixel']['low_y'])
                        else:
                            self.assertAlmostEqual(candle['pixel']['high_y']*130, 20)
                            self.assertAlmostEqual(candle['pixel']['low_y']*130, 110)


if __name__ == '__main__':
    unittest.main()
