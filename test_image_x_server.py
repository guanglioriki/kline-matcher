"""Unknown-count image reference must preserve API, cache and old-caller authority."""
import base64
import copy
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from PIL import Image, ImageDraw
import server


class ImageXServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parent
        cls.raw = (root / 'tests/fixtures/kline/long-upper-wick-native.png').read_bytes()
        output = io.BytesIO()
        with Image.open(io.BytesIO(cls.raw)) as image:
            cls.width, cls.height = image.size
            image.convert('L').convert('RGB').save(output, 'PNG')
        cls.gray = output.getvalue()
        cls.reading = {'is_candlestick': True, 'start_to_end': 'down', 'trend': '主图下跌',
                       'plot_bounds': [0, 0, 1, 1]}

    def setUp(self):
        server._ANALYSES.clear()

    def tearDown(self):
        server._ANALYSES.clear()

    def test_actual_unknown_count_keeps_nulls_and_server_token_source_authority(self):
        with patch.object(server, 'deepseek_key', return_value='offline-test'), \
             patch.object(server, 'deepseek_read', return_value=self.reading) as api, \
             patch.object(server, 'title_source', return_value={'status': 'matched', 'symbol': '000001'}), \
             patch.object(server, 'api_price_calibration', side_effect=AssertionError('no price API')):
            result = server.deepseek_extract(self.gray, None, 'red')
        self.assertEqual(api.call_count, 1)
        self.assertEqual(result['analysis_kind'], 'image_x_profile_v1')
        for key in ('candles', 'query_candle_count', 'query_length', 'query_positions', 'query_ohlc',
                    'query_dates', 'query_returns', 'query_range_change_pct', 'date', 'price',
                    'price_calibration', 'range_change_pct', 'coverage'):
            self.assertIn(key, result)
            self.assertIsNone(result[key], key)
        self.assertFalse(result['time_grid_verified'])
        self.assertEqual(result['image_profile']['image_feature_bin_count'], 32)
        expected = copy.deepcopy(result)
        saved = server.remember_analysis(result)
        result['source_identity']['symbol'] = 'forged'
        saved['image_profile']['y_px'][0] += 10
        self.assertEqual(server.verified_analysis(saved['analysis_id']), expected)
        forged = copy.deepcopy(expected)
        forged['candles'] = [None] * 32
        with self.assertRaises(server.APIError):
            server.remember_analysis(forged)
        def post(payload):
            body = json.dumps(payload).encode()
            responses = []
            handler = SimpleNamespace(headers={'Content-Length': str(len(body))}, path='/api/search',
                rfile=io.BytesIO(body), send_json=lambda value, status=200: responses.append((status, value)))
            server.Handler.do_POST(handler)
            return responses[0]
        with patch.object(server, 'search_image_x_profiles', return_value={'warnings': [], 'results': []}) as search:
            status, _ = post({'analysis_kind': 'image_x_profile_v1', 'image_profile': expected['image_profile']})
            self.assertEqual(status, 422)
            search.assert_not_called()
            status, _ = post({'analysis_id': saved['analysis_id'], 'source_symbol': 'forged',
                              'image_profile': {'forged': True}})
            self.assertEqual(status, 200)
            self.assertEqual(search.call_args.args[1], expected['image_profile'])
            self.assertEqual(search.call_args.kwargs['source_symbol'], '000001')
            self.assertEqual(search.call_args.kwargs['candidate_window_lengths'], (48, 64, 90, 128))

    def test_deferred_X_preserves_original_second_API_scalar_success_and_failure(self):
        layout = {}
        physical = server.extract_candles(self.raw, allow_partial=True, grid_provenance=layout)
        self.assertTrue(physical['pixel_verified'])
        def extract(*args, **kwargs):
            if kwargs.get('allow_partial') and kwargs.get('primary_plot_bounds') is None:
                if kwargs.get('grid_provenance') is not None:
                    kwargs['grid_provenance'].update(copy.deepcopy(layout))
                return copy.deepcopy(physical)
            return {'error': 'original outer retry required', 'candles': [],
                    'width': physical['width'], 'height': physical['height']}
        with patch.object(server, 'deepseek_key', return_value='offline-test'), \
             patch.object(server, 'deepseek_read', return_value=self.reading) as api, \
             patch.object(server, 'extract_candles', side_effect=extract), \
             patch.object(server, 'api_price_calibration', side_effect=server.APIError('offline axis', 422)), \
             patch.object(server, 'title_source', return_value={'status': 'unknown'}), \
             patch.object(server, 'read_image_x_reference', side_effect=AssertionError('do not preempt old success')):
            result = server.deepseek_extract(self.raw, None, 'red')
        self.assertEqual(api.call_count, 2)
        self.assertNotIn('analysis_kind', result)
        self.assertTrue(result['pixel_verified'])
        with patch.object(server, 'deepseek_key', return_value='offline-test'), \
             patch.object(server, 'deepseek_read', side_effect=[self.reading, server.APIError('second API offline', 502)]), \
             patch.object(server, 'extract_candles', side_effect=extract), \
             patch.object(server, 'read_image_x_reference', side_effect=AssertionError('second API failure is final')):
            with self.assertRaises(server.APIError) as caught:
                server.deepseek_extract(self.raw, None, 'red')
        self.assertEqual(caught.exception.status, 502)

    def test_API_semantic_failure_or_any_supported_grid_blocks_new_reference(self):
        with patch.object(server, 'deepseek_key', return_value='offline-test'), \
             patch.object(server, 'deepseek_read', side_effect=server.APIError('offline transport', 502)), \
             patch.object(server, 'image_x_profile', side_effect=AssertionError('no API authority')):
            with self.assertRaises(server.APIError) as caught:
                server.deepseek_extract(self.gray, None, 'red')
        self.assertEqual(caught.exception.status, 502)
        for override in ({'start_to_end': 'sideways'}, {'is_candlestick': False}):
            with self.subTest(override=override), \
                 patch.object(server, 'deepseek_key', return_value='offline-test'), \
                 patch.object(server, 'deepseek_read', return_value={**self.reading, **override}) as api:
                with self.assertRaises(server.APIError):
                    server.deepseek_extract(self.gray, None, 'red')
                self.assertEqual(api.call_count, 1)
        failed = {'error': 'unmeasured', 'candles': [], 'width': self.width, 'height': self.height}
        def extract(*args, **kwargs):
            if kwargs.get('grid_provenance') is not None:
                kwargs['grid_provenance'].update(kind='supported_candle_layout_v1')
            return copy.deepcopy(failed)
        with patch.object(server, 'extract_candles', side_effect=extract), \
             patch.object(server, 'image_evidence_from_layout', side_effect=ValueError('not enough old ink')), \
             patch.object(server, 'read_image_x_reference', side_effect=AssertionError('known grid is not unknown')):
            with self.assertRaises(server.APIError):
                server.measure_reading(self.gray, None, 'red', failed, self.reading)


    @staticmethod
    def flat_ink_png():
        image = Image.new('RGB', (1000, 420), (25, 25, 25))
        pen = ImageDraw.Draw(image)
        for x in range(30, 971, 20):
            pen.line((x, 50, x, 150), fill=(127, 127, 127))
            pen.rectangle((x-3, 90, x+3, 110), fill=(127, 127, 127))
        output = io.BytesIO();image.save(output, 'PNG')
        return output.getvalue()

    def test_image_only_boundary_review_recovers_exact_pixels_without_query_values(self):
        raw = self.flat_ink_png()
        first = {'is_candlestick': True, 'start_to_end': 'uncertain', 'trend': 'OFFLINE原主图',
                 'plot_bounds': [.025, .09, .975, .31]}
        second = {**first, 'panel_kind': 'price_candlestick', 'plot_bounds': [0, 0, 1, 1]}
        with patch.object(server, 'deepseek_key', return_value='offline-test'), \
             patch.object(server, 'deepseek_read', side_effect=[first, second]) as api, \
             patch.object(server, 'title_source', return_value={'status': 'unknown'}), \
             patch.object(server, 'api_price_calibration', side_effect=AssertionError('no query OHLC')):
            result = server.deepseek_extract(raw, None, 'red')
        self.assertEqual(api.call_count, 2)
        self.assertEqual(result['scope_status'], 'recovered')
        profile = result['image_profile']
        self.assertEqual(profile['primary_plot_bounds_px'], [25, 38, 975, 152])
        self.assertNotIn('boundary_clip', profile)
        self.assertEqual(sum(profile['pixel_counts']), 10896)
        self.assertEqual(len(profile['observed_bins']), 32)  # Spatial bins, not candles.
        for key in ('candles', 'query_candle_count', 'query_length', 'query_positions', 'query_ohlc',
                    'query_dates', 'query_returns', 'query_range_change_pct', 'date', 'price',
                    'price_calibration', 'range_change_pct', 'coverage'):
            self.assertIsNone(result[key], key)
        self.assertEqual(result['body_direction_verification'], 'unverified')
        self.assertIsNone(result['body_direction_evidence'])
        wire = base64.b64decode(api.call_args_list[1].args[1][0].split(',', 1)[1])
        self.assertEqual(hashlib.sha256(wire).hexdigest(), result['scope_review']['submitted_png_sha256'])
        with Image.open(io.BytesIO(wire)) as submitted, Image.open(io.BytesIO(raw)) as source:
            self.assertEqual(submitted.size, (950, 114))
            self.assertEqual(submitted.tobytes(), source.crop((25, 38, 975, 152)).tobytes())
        expected = copy.deepcopy(result);saved = server.remember_analysis(result)
        saved['image_profile']['y_px'][0] += 1
        self.assertEqual(server.verified_analysis(saved['analysis_id']), expected)
        # Exact integer crops must not acquire a row through13/396 roundtrip.
        output = io.BytesIO();Image.new('RGB', (100, 396)).save(output, 'PNG')
        wire = base64.b64decode(server._deepseek_image_url(output.getvalue(), pixel_crop=[0, 0, 100, 13]).split(',', 1)[1])
        with Image.open(io.BytesIO(wire)) as submitted:self.assertEqual(submitted.size, (100, 13))

    def test_uncertain_panel_cut_and_user_edge_keep_partial_but_transport_is_fatal(self):
        raw = self.flat_ink_png()
        first = {'is_candlestick': True, 'start_to_end': 'uncertain', 'trend': 'OFFLINE原主图',
                 'plot_bounds': [.025, .09, .975, .31]}
        second = {**first, 'panel_kind': 'price_candlestick', 'plot_bounds': [0, 0, 1, 1]}
        def recognize(readings, crop=None):
            with patch.object(server, 'deepseek_key', return_value='offline-test'), \
                 patch.object(server, 'deepseek_read', side_effect=readings) as api, \
                 patch.object(server, 'title_source', return_value={'status': 'unknown'}), \
                 patch.object(server, 'api_price_calibration', side_effect=AssertionError('no query OHLC')):
                result = server.deepseek_extract(raw, crop, 'red')
            return result, api.call_count
        for answer in ({**second, 'panel_kind': 'uncertain'},
                       {**second, 'plot_bounds': [0, 0, 1, 93/114]}):
            result, calls = recognize([first, answer])
            self.assertEqual(calls, 2)
            self.assertEqual(result['scope_status'], 'partial')
            self.assertEqual(result['image_profile']['primary_plot_bounds_px'], [25, 37.8, 975, 130.2])
            self.assertEqual(sum(result['image_profile']['pixel_counts']), 9936)
            self.assertNotIn('neutral_cap_geometry', result['image_profile'])
            self.assertIsNone(result['candles']);self.assertIsNone(result['query_candle_count'])
            server.validate_image_x_analysis(result)
        result, calls = recognize([{**first, 'plot_bounds': [0, 0, 1, 1]}],
                                  [.025, 38/420, .975, 131/420])
        self.assertEqual(calls, 1)
        clip = result['image_profile']['boundary_clip']
        self.assertEqual(clip['allowed_crop_bounds_px'], [25, 38, 975, 131])
        self.assertIsNone(clip['proposal_bounds_px'])
        self.assertEqual(clip['crossings'], [])
        self.assertEqual(len(clip['touch_unresolved']), 48)
        self.assertNotIn('neutral_cap_geometry', result['image_profile'])
        for code in (401, 502):
            with self.assertRaises(server.APIError) as caught:
                recognize([first, server.APIError('offline review failure', code)])
            self.assertEqual(caught.exception.status, code)

if __name__ == '__main__':
    unittest.main()
