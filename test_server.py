"""Regression: generated or stale readings must never enter historical search."""
import io
import copy
import json
import math
import tempfile
import unittest
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError
from unittest.mock import patch
from PIL import Image, ImageDraw
import server


def measured(direction=-1):
    bars = []
    for i in range(12):
        price = 100 + direction * i * 3
        bars.append({'open': price, 'close': price + 1, 'high': price + 2, 'low': price - 2})
    return {'candles': bars, 'pixel_verified': True}


class VerificationTests(unittest.TestCase):
    def test_foreign_web_page_cannot_start_an_api_call(self):
        from unittest.mock import Mock
        handler = Mock(headers={'Origin': 'https://example.org', 'Host': '127.0.0.1:8765'})
        server.Handler.do_POST(handler)
        self.assertEqual(handler.send_json.call_args.args[1], 403)
        handler.rfile.read.assert_not_called()


    def test_preview_uses_the_recognition_decoder_without_ai_or_resampling(self):
        for mode, fmt in (("RGB", "TIFF"), ("RGBA", "PNG"), ("RGB", "PNG")):
            with self.subTest(mode=mode, fmt=fmt):
                image = Image.new(mode, (17, 11), (25, 25, 25, 0) if mode == "RGBA" else (25, 25, 25))
                ImageDraw.Draw(image).rectangle((3, 2, 7, 8), fill=(0, 192, 128, 255) if mode == "RGBA" else (0, 192, 128))
                stream = io.BytesIO(); image.save(stream, fmt); raw = stream.getvalue()
                with patch('server.deepseek_key', side_effect=AssertionError('preview must stay local')):
                    result = server.image_preview(raw)
                with server._screenshot_image(raw) as expected, Image.open(io.BytesIO(server.read_data_url(result['image']))) as preview:
                    self.assertEqual((result['width'], result['height']), expected.size)
                    self.assertEqual(preview.size, expected.size)
                    self.assertEqual(preview.mode, 'RGB')
                    self.assertEqual(preview.tobytes(), expected.tobytes())
                    self.assertNotIn('icc_profile', preview.info)
        with self.assertRaises(server.APIError) as raised:
            server.image_preview(b'not an image')
        self.assertEqual(raised.exception.status, 422)

    def test_partial_advice_uses_cached_original_positions_without_api(self):
        candles = [None] * 127
        for i in [23, 51, 61, 62, 69, 71, 79, 102, 105, 107, 116, 122, 123]:
            candles[i] = {}
        with patch('server.verified_analysis', return_value={'candles': candles, 'field_mode': 'body'}) as cache, \
             patch('server.deepseek_key', side_effect=AssertionError('partial must not read a key')):
            result = server.deepseek_advice({'analysis_id': 'cached', 'best_score': 84.5, 'candles': [{}] * 1024})
        cache.assert_called_once_with('cached')
        self.assertEqual((result['source'], result['verified_count'], result['query_length']), ('verified', 13, 127))
        self.assertIn('第24–124个时间位置', result['advice'])
        self.assertIn('保留全部13个已核实位置', result['advice'])
        self.assertIn('其中仍有88个空缺', result['advice'])
        self.assertIn('价格轴至少两个可读刻度', result['advice'])
        self.assertNotIn('suggestions', result)

    def test_advice_never_trusts_legacy_or_invalid_client_candles(self):
        with patch('server.deepseek_key', side_effect=AssertionError('must not read a key')):
            result = server.deepseek_advice({'candles': [{}] * 127})
            self.assertEqual((result['source'], result['verified_count']), ('local', 0))
            with patch('server.verified_analysis', side_effect=server.APIError('expired', 422)):
                with self.assertRaises(server.APIError) as raised:
                    server.deepseek_advice({'analysis_id': 'expired', 'candles': [{}] * 127})
            self.assertEqual(raised.exception.status, 422)

    def test_advice_retains_real_time_gaps_and_minimum_evidence(self):
        candles = [None] * 200
        for i in range(1, 200, 20):
            candles[i] = {}
        advice = server.local_advice(candles)['advice']
        self.assertIn('第2–182个时间位置', advice)  # Preserve all ten verified points and their time gaps.
        self.assertIn('171个空缺', advice)
        too_few = server.local_advice([{}] * 7 + [None])['advice']
        self.assertIn('至少8个已核实', too_few)
        self.assertNotIn('第', too_few)

    def test_partial_advice_keeps_all_clear_events(self):
        candles = [{} for _ in range(130)]
        candles[64] = None
        advice = server.local_advice(candles)['advice']
        self.assertIn('第1–130个时间位置', advice)
        self.assertIn('全部129个已核实位置', advice)
        self.assertIn('首尾已有核实证据，请保留整段', advice)
        self.assertIn('1个空缺', advice)

    def test_neighbor_palette_never_replaces_physical_reading_to_agree_with_vision(self):
        failed = {'error': 'no physical bodies', 'candles': []}
        reading = {'is_candlestick': True, 'start_to_end': 'down', 'trend': '下跌'}
        for body_only in (False, True):
            with self.subTest(body_only=body_only):
                data = measured(direction=1)
                if body_only:
                    data['field_mode'] = 'body'
                    for candle in data['candles']:
                        candle['high'] = candle['low'] = None
                def extract(raw, **kwargs):
                    return data if body_only and kwargs.get('body_only') else failed
                with patch('server.extract_candles', side_effect=extract) as retry:
                    with self.assertRaises(server.APIError):
                        server.measure_reading(b'input', None, 'red', failed if body_only else data, reading)
                self.assertFalse(any(call.kwargs.get('palette_neighbours') for call in retry.call_args_list))
                if not body_only:
                    self.assertFalse(any(call.kwargs.get('body_only') for call in retry.call_args_list))

    def test_long_screenshot_keeps_all_260_slots_through_verified_search(self):
        image = Image.new('RGB', (3680, 500), '#191919')
        draw = ImageDraw.Draw(image)
        expected = []
        for i in range(260):
            x, top = 20 + i * 14, 90 + abs(i % 37 - 18) * 5
            bottom = top + 25 + i % 5
            up = i % 2 == 0
            color = '#ff3232' if up else '#00bd80'
            draw.line((x, top - 12, x, bottom + 14), fill=color)
            draw.rectangle((x - 4, top, x + 4, bottom), fill=color)
            ys = (bottom if up else top, top - 12, bottom + 14, top if up else bottom)
            expected.append(tuple((500 - y) / 10 for y in ys))
        raw = io.BytesIO(); image.save(raw, 'PNG')
        bad_box = {'is_candlestick': True, 'start_to_end': 'flat', 'trend': '震荡',
                   'plot_bounds': [0, .08, 1, .35]}
        good_box = {**bad_box, 'plot_bounds': [0, 0, 1, 1]}
        with patch('server.deepseek_key', return_value='test-key'), \
             patch('server.deepseek_read', side_effect=[bad_box, good_box]) as api, \
             patch('server.api_price_calibration', side_effect=server.APIError('no price labels', 422)) as price_api:
            reading = server.remember_analysis(server.deepseek_extract(raw.getvalue(), None, 'red'))
        self.assertEqual(api.call_count, 2, 'a clipped API plot needs another independent reading')
        self.assertIn('auto_crop', reading)
        self.assertEqual(price_api.call_args.args[1], good_box)
        self.assertEqual(price_api.call_args.args[3], reading['auto_crop'], 'price coordinates use the re-verified crop')
        self.assertEqual(reading['coverage'], {'verified_count': 260, 'total_count': 260, 'missing_indices': []})
        self.assertEqual(reading['price_basis'], 'shape_only')
        for actual, values in zip(reading['candles'], expected):
            for key, value in zip(('open', 'high', 'low', 'close'), values):
                self.assertAlmostEqual(actual['pixel'][key + '_y'] * 500, 500 - value * 10)
                self.assertIsNone(actual[key])
        with tempfile.TemporaryDirectory() as directory:
            db_path = server.Path(directory) / 'test.sqlite'
            with server.sqlite3.connect(db_path) as db:
                db.executescript('CREATE TABLE stocks(symbol TEXT,name TEXT,industry TEXT,subindustry TEXT,exchange TEXT);'
                    "INSERT INTO stocks VALUES('000001','test','industry','sub','SZ');"
                    'CREATE TABLE bars(symbol TEXT,date TEXT,open REAL,high REAL,low REAL,close REAL,volume REAL);')
                for i, values in enumerate(expected + [expected[-1]] * 20):
                    date = str(server.np.datetime64('2020-01-01') + server.np.timedelta64(i, 'D'))
                    db.execute('INSERT INTO bars VALUES(?,?,?,?,?,?,?)', ('000001', date, *values, 100))
            db.close()
            with patch('server.DB', db_path):
                result = server.search_analysis(server.verified_analysis(reading['analysis_id']), {})
        self.assertEqual((result['query_length'], result['verified_query_bars']), (260, 260))
        hit = result['results'][0]
        self.assertEqual((hit['match_start'], hit['match_end'], hit['followup_bars'], hit['score']), (0, 259, 20, 100))
        for failure in (server.APIError('unavailable', 502), {'is_candlestick': False}):
            with self.subTest(retry_failure=type(failure).__name__), \
                 patch('server.deepseek_key', return_value='test-key'), \
                 patch('server.deepseek_read', side_effect=[bad_box, failure]) as api:
                with self.assertRaises(server.APIError):
                    server.deepseek_extract(raw.getvalue(), None, 'red')
            self.assertEqual(api.call_count, 2, 'failed re-verification must not accept pixels alone')
            self.assertEqual(len(server._ANALYSES), 1, 'failed readings must not issue matching IDs')

    def test_crop_advice_preserves_prices(self):
        text, source = server.checked_crop_advice('建议裁剪掉右侧价格轴及顶部图标，仅保留K线主图区域。')
        self.assertEqual(source, 'local')
        self.assertIn('两个可读价格刻度', text)
        good = '建议保留最近30根主图K线和价格刻度，裁掉成交量。'
        self.assertEqual(server.checked_crop_advice(good), (good, 'deepseek'))

    def tearDown(self):
        server._ANALYSES.clear()

    def test_only_agreeing_reading_can_be_remembered(self):
        data = measured()
        with self.assertRaises(server.APIError):
            server.verify_reading(data, {'is_candlestick': True, 'start_to_end': 'up', 'trend': '上涨'})
        with self.assertRaises(server.APIError):
            server.verify_reading({**data, 'pixel_verified': False}, {'is_candlestick': True})
        with self.assertRaises(server.APIError):
            server.remember_analysis({'source': 'deepseek', 'verified': True, 'candles': data['candles']})
        result = server.remember_analysis(server.verify_reading(data, {
            'is_candlestick': True, 'start_to_end': 'down', 'trend': '下跌'}))
        self.assertEqual(server.verified_candles(result['analysis_id']), data['candles'])
        with self.assertRaises(server.APIError):
            server.verified_candles('invented-id')
        with patch('server.time.monotonic', return_value=10**12):
            with self.assertRaises(server.APIError):
                server.verified_candles(result['analysis_id'])

    def test_vision_crop_mapping_and_bounded_palette_retry(self):
        crop = [.25, .1, .75, .9]
        mapped = server.vision_crop([.1, .2, .9, .8], crop)
        for actual, expected in zip(mapped, [.2925, .248, .7075, .752]):
            self.assertAlmostEqual(actual, expected)
        self.assertIsNone(server.vision_crop([0, 0, float('nan'), 1], None))
        reading = {'is_candlestick': True, 'start_to_end': 'down', 'trend': '下跌',
                   'candle_colors': {'up': '#276ef1', 'down': '#f28c28'}}
        # The failed normal-colour reading cannot simply be accepted; retry
        # must measure pixels with the supplied palette before issuing an ID.
        failed = {'error': 'no red/green bodies', 'candles': []}
        with patch('server.extract_candles', return_value=measured()) as extract:
            result = server.measure_reading(b'input', None, 'red', failed, reading)
            extract.assert_called_once_with(b'input', crop=None, up_color='red',
                                            candle_colors=reading['candle_colors'], allow_partial=False,
                                            primary_plot_bounds=None)
        self.assertTrue(result['verified'])
        with patch('server.extract_candles', return_value=failed):
            with self.assertRaises(server.APIError):
                server.measure_reading(b'input', None, 'red', failed, reading)
        self.assertFalse(server._ANALYSES)

    def test_primary_plot_authority_uses_actual_submitted_crop_without_padding(self):
        image = Image.new('RGB', (425, 145), '#191919')
        pen = ImageDraw.Draw(image)
        colors = {'up': '#752727', 'down': '#00bd80'}
        for slot in range(20):
            x = 20 + slot * 20
            pen.line((x, 30, x, 110), fill=colors['up'], width=2)
            pen.rectangle((x-4, 50, x+5, 90), outline=colors['up'])
            pen.rectangle((x-3, 51, x+4, 89), fill='#191919')
        pen.line((10, 70, 413, 70), fill='white')
        output = io.BytesIO(); image.save(output, 'PNG'); raw = output.getvalue()
        crop = [0, .99 / image.height, 1, 1]
        # floor(.99) leaves the submitted raster uncropped. Continuous crop
        # mapping would wrongly extend 109.9 to 110.14 and authorize low110.
        self.assertEqual(server._crop_box(crop, *image.size), (0, 0, 425, 145))
        for bottom, body_only in ((109.9, True), (111, False)):
            reading = {'is_candlestick': True, 'start_to_end': 'flat', 'trend': '横盘',
                       'plot_bounds': [0, 29 / 145, 1, bottom / 145]}
            for dimensions in (True, False):
                with self.subTest(bottom=bottom, dimensions=dimensions):
                    initial = server.extract_candles(raw, crop=crop, candle_colors=colors)
                    if not dimensions:
                        initial.pop('width', None); initial.pop('height', None)
                    result = server.measure_reading(raw, crop, 'red', initial, reading, colors)
                    self.assertTrue(result['verified'])
                    self.assertEqual(result.get('field_mode') == 'body', body_only)
                    self.assertEqual(len(result['candles']), 20)
                    for candle in result['candles']:
                        for field, y in (('open', 90), ('close', 50), ('high', 30), ('low', 110)):
                            if body_only and field in ('high', 'low'):
                                self.assertIsNone(candle[field])
                                self.assertIsNone(candle['pixel'][field + '_y'])
                            else:
                                self.assertAlmostEqual(candle['pixel'][field + '_y'] * 145, y)
        for bounds in (None, [False, 0, 1, 1], [0, 0, 1, 10**1000]):
            with self.subTest(invalid_or_insufficient_bounds=bounds), self.assertRaises(server.APIError):
                server.measure_reading(raw, crop, 'red', initial, {**reading, 'plot_bounds': bounds}, colors)
        # The cropped strokes alone cannot establish the time grid.
        clipped = {**reading, 'plot_bounds': [0, 29/145, 1, 70/145]}
        with self.assertRaises(server.ImageXFallback) as deferred:
            server.measure_reading(raw, crop, 'red', initial, clipped, colors)
        scope = deferred.exception.primary_plot
        self.assertEqual(scope, clipped['plot_bounds'])
        profile = server.read_image_x_reference(raw, scope, clipped, colors, submission_crop=crop)
        self.assertFalse(profile['time_grid_verified'])
        self.assertIsNone(profile['candles'])
        self.assertIsNone(profile['query_ohlc'])
        self.assertEqual(profile['image_profile']['primary_plot_bounds_px'], [0, 29, 425, 70])

        # With an independently measured grid, the clipped view supplies only ink.
        layout = {}
        server.extract_candles(raw, crop=crop, candle_colors=colors, grid_provenance=layout,
                               primary_plot_bounds=[0, 29/145, 1, 111/145])
        evidence = server.image_evidence_from_layout(raw, scope, layout, colors, submission_crop=crop)
        reference = server.verify_image_evidence(evidence, clipped)
        self.assertEqual(reference['analysis_kind'], 'pixel_ink_v1')
        self.assertFalse(reference['pixel_verified'])
        self.assertTrue(reference['partial'])
        self.assertEqual(len(reference['candles']), 20)
        self.assertEqual(reference['candles'], [None] * 20)
        self.assertIsNone(reference['price_calibration'])
        self.assertIsNone(reference['range_change_pct'])
        self.assertEqual(reference['pixel_evidence']['forward_statistics'], 'gaussian_w2_v1')
        self.assertEqual(reference['pixel_evidence']['image_proof']['primary_plot_bounds_px'],
                         [0, 29, 424, 70])

    def test_explicit_palette_is_not_silently_reversed(self):
        colors = {'up': '#276ef1', 'down': '#f28c28'}
        reading = {'is_candlestick': True, 'start_to_end': 'down', 'trend': '下跌',
                   'candle_colors': {'up': '#f28c28', 'down': '#276ef1'}}
        data = measured()
        with patch('server.extract_candles') as extract:
            result = server.measure_reading(b'input', None, 'red', data, reading, colors)
        extract.assert_not_called()
        self.assertEqual(result['candle_colors'], colors)
        with self.assertRaises(server.APIError):
            server.deepseek_extract(b'input', None, 'red', {'up':'#ffffff', 'down':'#ffffff'})

    def test_api_failure_does_not_fallback_to_pixels_alone(self):
        with patch('server.extract_candles', return_value=measured()), \
             patch('server.deepseek_key', return_value='test-key'), \
             patch('server._deepseek_image_url', return_value='data:image/png;base64,test'), \
             patch('server.urllib.request.urlopen', side_effect=TimeoutError):
            with self.assertRaises(server.APIError) as error:
                server.deepseek_extract(b'not-an-image', None, 'red')
            self.assertEqual(error.exception.status, 502)
        self.assertEqual(len(server._ANALYSES), 0)

    def test_verified_shape_only_keeps_missing_prices_and_time_slots_empty(self):
        data = measured()
        data['height'] = 1000
        for i, bar in enumerate(data['candles']):
            bar['x'] = (i + 1) / 14
            bar['pixel'] = {key + '_y': (110 - bar[key]) / 100 for key in ('open', 'high', 'low', 'close')}
        data['candles'][4] = None
        reading = {'is_candlestick': True, 'start_to_end': 'down', 'trend': '下跌'}
        with patch('server.extract_candles', return_value=data), \
             patch('server.deepseek_key', return_value='test-key'), \
             patch('server._deepseek_image_url', return_value='data:image/png;base64,test'), \
             patch('server.deepseek_read', return_value=reading), \
             patch('server.api_price_calibration', side_effect=server.APIError('no readable prices', 422)):
            result = server.deepseek_extract(b'input', None, 'red')
        self.assertEqual(result['price_basis'], 'shape_only')
        self.assertIsNone(result['price_calibration'])
        self.assertIsNone(result['candles'][4])
        self.assertEqual(result['coverage'], {'verified_count': 11, 'total_count': 12, 'missing_indices': [4]})
        for bar in filter(None, result['candles']):
            self.assertTrue(all(bar[key] is None for key in ('open', 'high', 'low', 'close', 'day_change_pct', 'body_change_pct')))
            self.assertIn('pixel', bar)
        saved = server.remember_analysis(result)
        with patch('server.search', return_value={'warnings': []}) as search:
            server.search_analysis(server.verified_analysis(saved['analysis_id']), {'match_mode': 'strict', 'query_tolerance': 999})
        args, options = search.call_args
        self.assertEqual(len(args[1]), 11)
        self.assertEqual(options['query_positions'], [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11])
        self.assertEqual(options['query_length'], 12)
        self.assertEqual(options['price_basis'], 'relative')
        self.assertEqual(options['match_mode'], 'visual')
        span = max(c['pixel']['low_y'] for c in data['candles'] if c) - min(c['pixel']['high_y'] for c in data['candles'] if c)
        self.assertAlmostEqual(options['query_tolerance'], 1 / (1000 * span))
        self.assertAlmostEqual(args[1][0]['close'], 1 - data['candles'][0]['pixel']['close_y'])
        with self.assertRaises(server.APIError):
            server.search_analysis({**result, 'price_basis': 'relative'}, {})
        # Only a price-stage outage may retain independently verified shape;
        # its cause stays explicit and no money values are invented.
        with patch('server.extract_candles', return_value=data), \
             patch('server.deepseek_key', return_value='test-key'), \
             patch('server._deepseek_image_url', return_value='data:image/png;base64,test'), \
             patch('server.deepseek_read', return_value=reading), \
             patch('server.api_price_calibration', side_effect=server.APIError('unavailable', 502)):
            limited = server.deepseek_extract(b'input', None, 'red')
            self.assertEqual(limited['price_basis'], 'shape_only')
            self.assertIn('unavailable', limited['calibration_warning'])
            self.assertIsNone(limited['candles'][0]['close'])

    def test_partial_price_calibration_never_computes_a_daily_return_across_a_gap(self):
        data = measured()
        for bar in data['candles']:
            bar['pixel'] = {key + '_y': (110 - bar[key]) / 100 for key in ('open', 'high', 'low', 'close')}
        data['candles'][4] = None
        data = server.verify_reading(data, {'is_candlestick': True, 'start_to_end': 'down', 'trend': '下跌'})
        result = server.calibrate_prices(data, [{'price': 100, 'y': .1}, {'price': 20, 'y': .9}], source='test')
        self.assertIsNone(result['candles'][4])
        self.assertIsNone(result['candles'][5]['day_change_pct'])
        self.assertIsNotNone(result['candles'][5]['body_change_pct'])
        self.assertIsNotNone(result['candles'][6]['day_change_pct'])

    def test_api_keepalive_cannot_wait_forever(self):
        envelope = {'choices': [{'finish_reason': 'stop', 'message': {'content': '{"ok":true}'}}]}
        with patch('server.deepseek_key', return_value='test-key'), \
             patch('server.urllib.request.urlopen', return_value=io.BytesIO(json.dumps(envelope).encode())), \
             patch('server.time.monotonic', return_value=0):
            self.assertEqual(server.deepseek_read('read', []), {'ok': True})
        # The API may send whitespace while queued. That keeps the socket
        # alive but must not bypass the complete-response deadline.
        with patch('server.deepseek_key', return_value='test-key'), \
             patch('server.urllib.request.urlopen', return_value=io.BytesIO(b' \n')), \
             patch('server.time.monotonic', side_effect=[0, 0, 1, 46, 46]):
            with self.assertRaises(server.APIError) as error:
                server.deepseek_read('read', [])
            self.assertEqual(error.exception.status, 502)
            self.assertIn('响应超时', error.exception.message)
        self.assertEqual(len(server._ANALYSES), 0)

    def test_transport_retry_is_bounded_and_does_not_accept_invalid_readings(self):
        def response(content='{"ok":true}', reason='stop'):
            return io.BytesIO(json.dumps({'choices': [{'finish_reason': reason,
                'message': {'content': content}}]}).encode())

        with patch('server.deepseek_key', return_value='test-key'), \
             patch('server.time.sleep'), patch('server.time.monotonic', return_value=0):
            for error in (HTTPError('https://api.deepseek.com', 503, 'busy', {}, None),
                          ConnectionResetError(), IncompleteRead(b'partial'), URLError(TimeoutError())):
                with self.subTest(recovered=type(error).__name__), \
                     patch('server.urllib.request.urlopen', side_effect=[error, response()]) as request:
                    self.assertEqual(server.deepseek_read('read', []), {'ok': True})
                    self.assertEqual(request.call_count, 2)
            class BrokenBody(io.BytesIO):
                def read1(self, size):
                    if self.tell():
                        raise IncompleteRead(b'partial')
                    return super().read1(size)
            broken = BrokenBody(b'{"unfinished":')
            with patch('server.urllib.request.urlopen', side_effect=[broken, response()]) as request:
                self.assertEqual(server.deepseek_read('read', []), {'ok': True})
                self.assertTrue(broken.closed)
                self.assertEqual(request.call_count, 2, 'retry must discard the interrupted body')
            for code, text in ((401, '认证失败'), (402, '余额不足'), (403, '访问被拒绝'), (422, '读图未完成')):
                with self.subTest(permanent=code), patch('server.urllib.request.urlopen',
                        side_effect=HTTPError('https://api.deepseek.com', code, 'error', {}, None)) as request:
                    with self.assertRaises(server.APIError) as error:
                        server.deepseek_read('read', [])
                    self.assertIn(text, error.exception.message)
                    self.assertEqual(request.call_count, 1)
            for body in (response('{"ok":'), response(reason='length')):
                with self.subTest(invalid_response=True), \
                     patch('server.urllib.request.urlopen', return_value=body) as request:
                    with self.assertRaises(server.APIError):
                        server.deepseek_read('read', [])
                    self.assertEqual(request.call_count, 1)
            for failure, text in ((URLError(TimeoutError()), '响应超时'),
                                  (HTTPError('https://api.deepseek.com', 429, 'busy', {}, None), '请求暂时受限')):
                with self.subTest(exhausted=type(failure).__name__), \
                     patch('server.urllib.request.urlopen', side_effect=failure) as request:
                    with self.assertRaises(server.APIError) as error:
                        server.deepseek_read('read', [])
                    self.assertIn(text, error.exception.message)
                    self.assertEqual(request.call_count, 2)
        self.assertFalse(server._ANALYSES, 'failed API readings must not create matching IDs')

        clock = [0]
        class DelayedEOF(io.BytesIO):
            def read1(self, size):
                chunk = super().read1(size)
                if not chunk:
                    clock[0] = 46
                return chunk
        with patch('server.deepseek_key', return_value='test-key'), \
             patch('server.time.monotonic', side_effect=lambda: clock[0]), \
             patch('server.urllib.request.urlopen', return_value=DelayedEOF(response().getvalue())) as request:
            with self.assertRaises(server.APIError):
                server.deepseek_read('read', [])
            self.assertEqual(request.call_count, 1, 'late EOF must not accept or retry an expired reading')

    def test_calibration_recovers_prices_and_does_not_invent_first_daily_return(self):
        data = server.verify_reading(measured(), {'is_candlestick':True, 'start_to_end':'down', 'trend':'下跌'})
        data.update(width=1000, height=1000, bounds=[.1, .01, .9, .6])
        for candle in data['candles']:
            candle['pixel'] = {key+'_y': (110-candle[key])/100 for key in ('open','high','low','close')}
        anchors = [{'price':100, 'y':.1}, {'price':20, 'y':.9}]
        result = server.calibrate_prices(data, anchors, source="test")
        for original, calibrated in zip(data['candles'], result['candles']):
            for key in ('open','high','low','close'):
                self.assertAlmostEqual(original[key], calibrated[key])
        self.assertIsNone(result['candles'][0]['day_change_pct'])
        self.assertAlmostEqual(result['candles'][1]['day_change_pct'], (98/101-1)*100)
        self.assertAlmostEqual(result['candles'][0]['body_change_pct'], 1)
        self.assertEqual(data['price_basis'], 'relative')
        saved = server.remember_analysis(result)
        scaled = server.calibrate_prices(saved, [{'price':200,'y':.1},{'price':40,'y':.9}], source='test')
        self.assertAlmostEqual(scaled['candles'][0]['close'], 202)
        self.assertAlmostEqual(scaled['range_change_pct'], result['range_change_pct'])
        self.assertAlmostEqual(server.verified_analysis(saved['analysis_id'])['candles'][0]['close'], 101)
        for invalid in ([{'price':100,'y':.1},{'price':20,'y':.1}],
                        [{'price':20,'y':.1},{'price':100,'y':.9}],
                        [{'price':0,'y':.1},{'price':20,'y':.9}],
                        [{'price':float('nan'),'y':.1},{'price':20,'y':.9}]):
            with self.assertRaises(server.APIError):
                server.calibrate_prices(data, invalid, source="test")
        for candle in data['candles']:
            candle['pixel'] = {key+'_y': .1 + .8*math.log(100/candle[key])/math.log(4)
                               for key in ('open','high','low','close')}
        logarithmic = server.calibrate_prices(data, [{'price':100,'y':.1},{'price':25,'y':.9}], 'log', source='test')
        self.assertAlmostEqual(logarithmic['candles'][0]['close'], 101)

    def test_api_price_ocr_uses_physical_grid_rows_and_rejects_price_chips(self):
        data=server.verify_reading(measured(),{'is_candlestick':True,'start_to_end':'down','trend':'下跌'})
        data.update(width=1000,height=1000,bounds=[.1,.01,.9,.95])
        for i,candle in enumerate(data['candles']):
            candle['x']=.15+i*.055
            candle['pixel']={key+'_y':(110-candle[key])/100 for key in ('open','high','low','close')}
        image=Image.new('RGB',(1000,1000),'#191919');draw=ImageDraw.Draw(image)
        for y in (100,300,500,700,900):
            draw.line((100,y,900,y),fill='#273449')
        raw=io.BytesIO();image.save(raw,'PNG')
        # Numeric OCR uses API row identifiers, never its approximate y values.
        answer={'prices':[{'row':i,'price':p} for i,p in enumerate((100,80,58.5,40,20))]}
        with patch('server.deepseek_read',return_value=answer) as api:
            result=server.api_price_calibration(data,{'price_scale':'linear'},raw.getvalue())
        self.assertEqual(api.call_count,1)
        self.assertEqual(result['price_calibration']['value_source'],'deepseek_api')
        self.assertEqual([a['price'] for a in result['price_calibration']['rejected_anchors']],[58.5])
        self.assertAlmostEqual(result['candles'][0]['close'],101)
        self.assertEqual([a['y'] for a in result['price_calibration']['anchors']],[.1,.3,.7,.9])
        with patch('server.deepseek_read',return_value={'prices':[],'high':None,'low':None}) as api:
            with self.assertRaises(server.APIError):
                server.api_price_calibration(data,{},raw.getvalue())
        self.assertEqual(api.call_count,3,'automatic colour and extremum ROI retries are bounded')
        with patch('server.deepseek_read',side_effect=server.APIError('API unavailable',502)) as api:
            with self.assertRaises(server.APIError):
                server.api_price_calibration(data,{},raw.getvalue())
        self.assertEqual(api.call_count,1,'an API outage must not trigger repeated requests')


def pixel_analysis():
    return {'verified': True, 'source': 'deepseek+pixels', 'price_basis': 'shape_only', 'height': 1000,
            'candles': [
                {'open': None, 'high': None, 'low': None, 'close': None,
                 'pixel': {'high_y': .2, 'low_y': .5, 'open_y': .3, 'close_y': .4}},
                None,
                {'open': None, 'high': None, 'low': None, 'close': None,
                 'pixel': {'high_y': .4, 'low_y': .8, 'open_y': .5, 'close_y': .7}},
                *[{'open': None, 'high': None, 'low': None, 'close': None,
                   'pixel': {'high_y': .3, 'low_y': .7, 'open_y': .4, 'close_y': .6}} for _ in range(6)]]}


class PixelToleranceTests(unittest.TestCase):
    def test_shape_only_uses_original_height_and_never_adds_prices_or_slots(self):
        analysis = pixel_analysis()
        before = copy.deepcopy(analysis)
        self.assertAlmostEqual(server.query_pixel_tolerance(analysis), 1 / 600)
        self.assertEqual(analysis, before)
        analysis['height'] = 2000
        self.assertAlmostEqual(server.query_pixel_tolerance(analysis), 1 / 1200)

    def test_linear_uses_real_calibration_price_per_pixel_and_query_price_range(self):
        analysis = server.calibrate_prices(pixel_analysis(), [{'price': 200, 'y': 0}, {'price': 100, 'y': 1}], source='test')
        self.assertAlmostEqual(analysis['price_calibration']['price_per_pixel'], .1)
        self.assertAlmostEqual(server.query_pixel_tolerance(analysis), .1 / (180 - 120))
        self.assertIsNone(analysis['candles'][1])
        # A numerical price scale does not change normalized geometry tolerance.
        scaled = server.calibrate_prices(pixel_analysis(), [{'price': 1400, 'y': 0}, {'price': 700, 'y': 1}], source='test')
        self.assertAlmostEqual(server.query_pixel_tolerance(scaled), server.query_pixel_tolerance(analysis))

    def test_log_uses_api_anchor_log_slope_and_maximum_one_pixel_price_change(self):
        analysis = server.calibrate_prices(pixel_analysis(), [{'price': 1000, 'y': 0}, {'price': 1, 'y': 1}], 'log', source='test')
        self.assertIsNone(analysis['price_calibration']['price_per_pixel'])
        highest, lowest = 1000 ** .8, 1000 ** .2
        expected = highest * (1000 ** .001 - 1) / (highest - lowest)
        self.assertAlmostEqual(server.query_pixel_tolerance(analysis), expected)
        self.assertGreater(expected, 3 * server.query_pixel_tolerance(pixel_analysis()))
        # A scalar linear price-per-pixel field cannot replace a log slope.
        misleading = copy.deepcopy(analysis)
        misleading['price_calibration']['price_per_pixel'] = 999
        self.assertAlmostEqual(server.query_pixel_tolerance(misleading), expected)
        scaled = server.calibrate_prices(pixel_analysis(), [{'price': 7000, 'y': 0}, {'price': 7, 'y': 1}], 'log', source='test')
        self.assertAlmostEqual(server.query_pixel_tolerance(scaled), expected)
        self.assertIsNone(analysis['candles'][1])

    def test_legacy_no_height_keeps_zero_but_explicit_bad_height_rejects(self):
        legacy = {'price_basis': 'calibrated', 'candles': [{'open': 100, 'high': 102, 'low': 98, 'close': 101}]}
        self.assertEqual(server.query_pixel_tolerance(legacy), 0)
        for value in (None, 0, -1, True, 1.5, math.nan, math.inf):
            with self.subTest(height=value), self.assertRaises(server.APIError) as error:
                server.query_pixel_tolerance({**pixel_analysis(), 'height': value})
            self.assertEqual(error.exception.status, 422)

    def test_missing_modern_pixel_or_calibration_evidence_rejects(self):
        missing_pixel = pixel_analysis()
        del missing_pixel['candles'][0]['pixel']['high_y']
        linear = server.calibrate_prices(pixel_analysis(), [{'price': 200, 'y': 0}, {'price': 100, 'y': 1}], source='test')
        del linear['price_calibration']['price_per_pixel']
        log = server.calibrate_prices(pixel_analysis(), [{'price': 1000, 'y': 0}, {'price': 1, 'y': 1}], 'log', source='test')
        del log['price_calibration']['anchors']
        repeated = copy.deepcopy(log)
        repeated['price_calibration']['anchors'] = [{'price': 1000, 'y': .1}, {'price': 1, 'y': .1}]
        for analysis in (missing_pixel, linear, log, repeated):
            with self.subTest(analysis=analysis), self.assertRaises(server.APIError) as error:
                server.query_pixel_tolerance(analysis)
            self.assertEqual(error.exception.status, 422)

    def test_flat_valid_ohlc_uses_the_same_normalization_floor(self):
        flat = pixel_analysis()
        for c in flat['candles']:
            if c is not None:
                c['pixel'] = dict.fromkeys(('open_y', 'high_y', 'low_y', 'close_y'), .5)
        self.assertEqual(server.query_pixel_tolerance(flat), (1 / 1000) / 1e-12)
        calibrated = server.calibrate_prices(flat, [{'price': 200, 'y': 0}, {'price': 100, 'y': 1}], source='test')
        self.assertEqual(server.query_pixel_tolerance(calibrated), .1 / 1e-12)


if __name__ == '__main__':
    unittest.main()
