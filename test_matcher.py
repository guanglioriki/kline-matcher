import io
import os
import sqlite3
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

from matcher import _best_window, _normalised_query, _return_errors, _return_penalty, _score, _shape_distances, extract_candles, search


class MatcherTests(unittest.TestCase):
    def test_old_nonpositive_history_keeps_later_valid_price_windows(self):
        from contextlib import closing
        from datetime import date, timedelta
        # Adversarial fixture, not market prices or a trading calendar.
        values = np.array([[10, 11, 9, 10.5], [10.5, 12, 10, 11.5],
                           [11, 11.5, 9.5, 10], [10, 11, 9, 10.7],
                           [10.7, 13, 10, 12], [12, 12.5, 10, 11],
                           [11, 13, 10.5, 12.5], [12.5, 14, 12, 13.5]])
        query = [dict(zip(("open", "high", "low", "close"), row)) for row in values]
        history = np.vstack(([0, 1, -1, 0], [-1, 0, -2, -1], values,
                             np.repeat([[20, 21, 19, 20]], 20, axis=0)))
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "signed.sqlite")
            with closing(sqlite3.connect(path)) as db, db:
                db.executescript("CREATE TABLE stocks(symbol TEXT,name TEXT,industry TEXT,subindustry TEXT,exchange TEXT);"
                                 "CREATE TABLE bars(symbol TEXT,date TEXT,open REAL,high REAL,low REAL,close REAL,volume REAL);")
                db.execute("INSERT INTO stocks VALUES('000001','fixture','','','SZSE')")
                db.executemany("INSERT INTO bars VALUES(?,?,?,?,?,?,?)",
                    [("000001", (date(2020, 1, 1) + timedelta(days=i)).isoformat(), *row, None)
                     for i, row in enumerate(history)])
            for mode in ("visual", "strict"):
                for followup in (0, 20):
                    with self.subTest(mode=mode, followup=followup):
                        result = search(path, query, price_basis="calibrated", match_mode=mode,
                                        min_followup_bars=followup)
                        hit = result["results"][0]
                        self.assertEqual((hit["symbol"], hit["start_date"], hit["score"]),
                                         ("000001", "2020-01-03", 100))
                        self.assertEqual(result["searched_windows"], 21 if not followup else 1)
                        self.assertEqual(result["skipped_nonpositive_windows"], 2)
                        self.assertEqual(hit["bars"][0]["open"], 0)
                        self.assertEqual(hit["bars"][1]["close"], -1)
                        for bar in hit["bars"][:3]:
                            self.assertIsNone(bar["day_change_pct"])
                        for bar in hit["bars"][:2]:
                            self.assertIsNone(bar["body_change_pct"])

    def test_sparse_fixed_scale_pointwise_worse_shapes_do_not_gain_from_reselecting_peaks(self):
        from matcher import _shape_weights
        slots = np.array([0, 4, 5, 6, 7, 10, 11, 13, 20, 22, 23, 24, 29])
        close = np.array([.735647079699169, .6501037112943233, .02,
                          .3860174829356241, .40038147816011516, .31004023536566644,
                          .5528550813521576, .98, .7552552753690253, .7487585340539333,
                          .6508414730693772, .31901667471579986, .3951233159559224])
        delta = np.array([0, -.315809079687368, 0, -.3660174829356241,
                          .5796185218398848, -.10233611394665745, -.13149875682528808,
                          0, -.34782678816282314, .23124146594606665, .32915852693062275,
                          .06714154595931986, .12210155814613527])
        query = np.column_stack((close, close + .02, close - .02, close))
        candidates = [query + factor * delta[:, None] for factor in (.715, .72)]
        # Same global extrema and first close: every changed endpoint moves
        # farther in the same direction. The rejected interval mass candidate
        # scored the worse chart 59.47 versus 59.20 by reselecting its peaks.
        for candidate in candidates:
            self.assertEqual((candidate[:, 2].min(), candidate[:, 1].max()), (0, 1))
            self.assertEqual(candidate[0, 3], query[0, 3])
        self.assertTrue(np.all(abs(candidates[1] - query) >= abs(candidates[0] - query)))
        for body_only in (False, True):
            with self.subTest(body_only=body_only):
                norm = _normalised_query(query, body_only=body_only)
                windows = np.stack([_normalised_query(v, body_only=body_only) for v in candidates])
                parts = _shape_distances(norm, windows, slots, 30,
                                         query_tolerance=.0006945424735325207, body_only=body_only)
                distances = _shape_weights(slots, 30) @ parts
                self.assertLess(distances[0], distances[1])

    def test_sparse_subpixel_extrema_noise_cannot_outweigh_visible_displacement(self):
        from matcher import _shape_weights
        # Eight observed positions of an independently drawn 90-bar source.
        # Each row is real OHLC; rounding the jitter produces identical pixels.
        slots = np.array([1, 38, 44, 51, 57, 66, 78, 84])
        query = np.array([[360, 418, 355, 409], [494, 532, 465, 481],
                          [349, 378, 314, 372], [181, 195, 100, 100],
                          [198, 206, 150, 154], [362, 370, 339, 360],
                          [388, 403, 369, 383], [469, 506, 458, 487]], dtype=float)
        jitter = np.array([-.151, .366, .394, -.412, .405, -.417, .153, -.379])
        near = query + jitter[:, None]
        two_pixels = near.copy(); two_pixels[3] -= 2
        four_pixels = query.copy(); four_pixels[3] -= 4
        np.testing.assert_array_equal(np.rint(near), query)
        np.testing.assert_array_equal(np.rint(two_pixels), np.rint(query +
                                      np.where(np.arange(8)[:, None] == 3, -2, 0)))
        for body_only in (False, True):
            with self.subTest(body_only=body_only):
                observed = query.copy()
                if body_only:
                    observed[:, 1:3] = np.nan
                span = (np.ptp(observed[:, [0, 3]]) if body_only else
                        observed[:, 1].max() - observed[:, 2].min())
                norm = _normalised_query(observed, body_only=body_only)
                windows = np.stack([_normalised_query(values, body_only=body_only)
                                    for values in (near, two_pixels, four_pixels)])
                parts = _shape_distances(norm, windows, slots, 90,
                                         query_tolerance=1 / span, body_only=body_only)
                distances = _shape_weights(slots, 90) @ parts
                self.assertEqual(_score(distances[0]), 100)
                self.assertLess(distances[0], distances[2])
                self.assertLess(distances[1], distances[2])

    def test_partial_and_long_endpoint_noise_keeps_visible_displacement_and_real_slots(self):
        sparse = np.array([23, 51, 61, 62, 69, 71, 79, 102, 105, 107, 116, 122, 123])
        for n, slots in ((127, sparse), (1024, np.arange(1024))):
            t = np.linspace(0, 1, n)
            close = np.rint(20 + 135 * (.45 * t + .08 * np.sin(4 * np.pi * t)))
            opening = close + np.where(np.arange(n) % 2, 2, -3)
            query = np.column_stack((opening, np.maximum(opening, close) + 8,
                                     np.minimum(opening, close) - 5, close)) + 10
            # Every coordinate rounds back to the same integer drawing; no
            # special treatment of the first/last bars or compressed time.
            near = query + np.random.default_rng(73).uniform(-.49, .49, query.shape)
            np.testing.assert_array_equal(np.rint(near), query)
            bad = query.copy(); bad[slots[len(slots) // 3]] += 2
            for body_only in (False, True):
                with self.subTest(length=n, observed=len(slots), body_only=body_only):
                    observed = query[slots].copy()
                    if body_only:
                        observed[:, 1:3] = np.nan  # H/L cannot supply a min or scale.
                    norm = _normalised_query(observed, body_only=body_only)
                    before = norm.copy()
                    span = (np.ptp(observed[:, [0, 3]]) if body_only else
                            observed[:, 1].max() - observed[:, 2].min())
                    options = dict(query_positions=slots, query_length=n,
                                   query_tolerance=1 / span, body_only=body_only)
                    positive = _best_window(norm, near, **options)[0]
                    negative = _best_window(norm, bad, **options)[0]
                    self.assertLess(positive, negative)
                    changed = near.copy()
                    hidden = np.setdiff1d(np.arange(n), slots)
                    changed[hidden] = [9000, 10000, 8000, 9500]
                    if body_only:
                        changed[:, 1], changed[:, 2] = 1e6, 1
                    self.assertEqual(_best_window(norm, changed, **options)[0], positive)
                    np.testing.assert_array_equal(norm, before)

    def test_extracted_integer_edges_rank_same_pixels_above_visible_displacement(self):
        n, height = 64, 200
        t = np.linspace(0, 1, n)
        close = np.rint(20 + 135 * (.45 * t + .08 * np.sin(4 * np.pi * t)))
        def draw(values):
            image = Image.new('RGB', (n * 9 + 12, height), '#191919')
            pen = ImageDraw.Draw(image)
            for i, (op, hi, lo, cl) in enumerate(values):
                x = 8 + i * 9
                yo, yh, yl, yc = [int(round(height - v)) for v in (op, hi, lo, cl)]
                color = '#ff3d3b' if cl >= op else '#43bc7c'
                pen.line((x, yh, x, yl), fill=color)
                pen.rectangle((x - 2, min(yo, yc), x + 2, max(yo, yc)), fill=color)
            return image
        # Independent endpoint noise and both sides of the full-field doji boundary.
        for op, cl, high, low in ((2.49, -.49, 8, -5), (1.49, -.49, 15, -15),
                                  (1.51, .49, 15, -15), (-.49, 1.49, 15, -15)):
            near = np.column_stack((close + op, close + high, close + low, close + cl)) + 10
            image = draw(near)
            raw = io.BytesIO(); image.save(raw, 'PNG')
            extracted = extract_candles(raw.getvalue())
            self.assertTrue(extracted.get('pixel_verified'), extracted.get('error'))
            self.assertEqual(len(extracted['candles']), n)
            query = np.array([[c[k] for k in ('open', 'high', 'low', 'close')]
                              for c in extracted['candles']])
            np.testing.assert_array_equal(np.asarray(draw(query)), np.asarray(image))
            bad = query.copy(); bad[n // 3] += 2
            self.assertFalse(np.array_equal(np.asarray(draw(query)), np.asarray(draw(bad))))
            for body_only in (False, True):
                with self.subTest(op=op, cl=cl, body_only=body_only):
                    span = np.ptp(query[:, [0, 3]]) if body_only else query[:, 1].max() - query[:, 2].min()
                    norm = _normalised_query(query, body_only=body_only)
                    positive = _best_window(norm, near, query_tolerance=1 / span, body_only=body_only)[0]
                    negative = _best_window(norm, bad, query_tolerance=1 / span, body_only=body_only)[0]
                    self.assertLess(positive, negative)
                    self.assertEqual(_score(positive), 100)

    def test_unknown_direction_keeps_visible_body_and_opposite_direction_penalties(self):
        from matcher import _shape_weights
        close = np.linspace(100, 120, 64)
        query = np.column_stack((close, close + 10, close - 10, close))
        for sign in (-1, 1):
            visible = query.copy(); visible[:, 0] += sign * 10
            for body_only in (False, True):
                with self.subTest(sign=sign, body_only=body_only):
                    span = np.ptp(query[:, [0, 3]]) if body_only else 40
                    errors = _shape_distances(_normalised_query(query, body_only=body_only),
                        _normalised_query(visible, body_only=body_only)[None],
                        query_tolerance=1 / span, body_only=body_only)[:, 0]
                    self.assertEqual(errors[3], 0)  # Neutral is unknown, not a directional match.
                    self.assertGreater(errors[0], 0)
                    self.assertGreater(errors[2], .1)
                    self.assertLess(_score(_shape_weights(np.arange(64), 64) @ errors), 99)
        flat = np.tile([.5, np.nan, np.nan, .5], (64, 1))
        long_body = np.tile([.4, np.nan, np.nan, .5], (64, 1))
        errors = _shape_distances(_normalised_query(flat, body_only=True),
            _normalised_query(long_body, body_only=True)[None],
            query_tolerance=(1 / 150) / 1e-12, body_only=True)[:, 0]
        self.assertEqual(errors[2], 1)
        self.assertEqual(_score(_shape_weights(np.arange(64), 64) @ errors), 95)
        flat = np.zeros((64, 4))
        visible = np.tile([100., 105., 90., 95.], (64, 1))
        errors = _shape_distances(_normalised_query(flat), _normalised_query(visible)[None],
                                 query_tolerance=1e12)[:, 0]
        self.assertEqual(errors[2], 1)
        self.assertEqual(errors[3], .5, 'zero-span input must retain the original direction penalty')
        query = np.tile([100., 110., 90., 105.], (64, 1))
        reversed_body = query.copy(); reversed_body[:, 0] = 105; reversed_body[:, 3] = 100
        for body_only in (False, True):
            errors = _shape_distances(_normalised_query(query, body_only=body_only),
                _normalised_query(reversed_body, body_only=body_only)[None],
                query_tolerance=1 / (5 if body_only else 20), body_only=body_only)[:, 0]
            self.assertEqual(errors[3], 1)

    def test_identical_raster_outranks_a_visible_candle_displacement(self):
        height = 150
        for n in (64, 1024):
            t = np.arange(n)
            close = np.rint(20 + 110 * t / (n - 1) + 8 * np.sin(t * 8 * np.pi / (n - 1)))
            opening = close + np.where(t % 2, 2, -2)
            query = np.column_stack((opening, np.maximum(opening, close) + 2,
                                     np.minimum(opening, close) - 2, close))
            query[0, 2], query[-1, 1] = 0, height
            near = query + (.49 * (-1.) ** t)[:, None]
            near[[0, -1]] = query[[0, -1]]
            displaced = query.copy(); displaced[n // 2] += 2
            images = []
            for values in (query, near, displaced):
                image = Image.new('RGB', (n * 8 + 20, height + 20), (25, 25, 25))
                draw = ImageDraw.Draw(image)
                def y(value):
                    return 10 + height - int(round(value))
                for i, (op, high, low, cl) in enumerate(values):
                    x = 10 + i * 8
                    color = (255, 61, 59) if cl >= op else (0, 192, 128)
                    draw.line((x, y(high), x, y(low)), fill=color)
                    draw.rectangle((x - 2, min(y(op), y(cl)), x + 2,
                                    max(y(op), y(cl))), fill=color)
                images.append(image)
            np.testing.assert_array_equal(np.asarray(images[0]), np.asarray(images[1]))
            self.assertFalse(np.array_equal(np.asarray(images[0]), np.asarray(images[2])))
            norm = _normalised_query(query)
            if n == 64:
                raw = io.BytesIO(); images[0].save(raw, 'PNG')
                extracted = extract_candles(raw.getvalue())
                self.assertNotIn('error', extracted)
                measured = np.array([[c[k] for k in ('open', 'high', 'low', 'close')]
                                     for c in extracted['candles']])
                np.testing.assert_allclose(_normalised_query(measured), norm, atol=1e-14)
                norm = _normalised_query(measured)
            with self.subTest(candles=n):
                positive = _best_window(norm, near, query_tolerance=1/height)[0]
                negative = _best_window(norm, displaced, query_tolerance=1/height)[0]
                self.assertLess(positive, negative)

    def test_flat_query_cannot_hide_a_visible_candidate_turn(self):
        n, height = 127, 150
        t = np.arange(n)
        flat = np.full(n, 21.); flat[0], flat[-1] = 20, 22
        valley = np.rint(20 + 52 * t / (n - 1)
                         - 12 * np.maximum(0, 1 - abs(t - n // 2) / 12))
        def candles(close):
            values = np.column_stack((close - 2, close + 2, close - 4, close))
            values[0, 2], values[-1, 1] = 0, height
            return values
        self.assertGreater(min(valley[51], valley[75]) - valley[63], 6)
        error = _shape_distances(_normalised_query(candles(flat)),
                                 _normalised_query(candles(valley))[None],
                                 query_tolerance=1/height)[4, 0]
        self.assertGreater(error, 0, 'a tiny query span must not erase a visible candidate valley')

    def test_visible_local_event_survives_dense_small_jitter_at_fixed_pixel_heights(self):
        for n, sign, partial in ((512, -1, False), (1024, -1, False), (1024, 1, True)):
            t = np.arange(n)
            trend = 100 + 20 * t / (n - 1)
            close = trend + sign * 4 * np.maximum(0, 1 - abs(t - n // 2) / 12)
            def bars(c):
                opening = c - np.where(t % 3 == 0, .2, -.15)
                return np.column_stack((opening, np.maximum(opening, c) + .2,
                                        np.minimum(opening, c) - .2, c))
            query = bars(close)
            near = query + (.3 * (-1.) ** t)[:, None]
            erased = bars(trend)
            slots = np.array([i for i in t if not partial or i % 7 != 2
                              or abs(i - n // 2) <= 13 or i in (0, n - 1)])
            for height in (150, 600):
                with self.subTest(n=n, sign=sign, partial=partial, height=height):
                    # Actual integer OHLC coordinates; no price calibration or interpolation.
                    observed = query[slots]
                    pixels = -np.rint((observed[:, 1].max() - observed)
                                       / (observed[:, 1].max() - observed[:, 2].min()) * height)
                    norm = _normalised_query(pixels)
                    positive = _best_window(norm, near, query_positions=slots, query_length=n,
                                            query_tolerance=1/height)[0]
                    negative = _best_window(norm, erased, query_positions=slots, query_length=n,
                                            query_tolerance=1/height)[0]
                    self.assertLess(positive, negative)

    def test_flat_close_subpixel_motion_is_continuous_in_visible_candle_units(self):
        n = 64
        t = np.arange(n)
        query = np.tile([100., 105., 95., 100.], (n, 1))
        query[:, 0] = 100 + np.where(t % 2 == 0, -1., 1.)
        norm = _normalised_query(query)
        scores = []
        for amount in np.unique(np.r_[0., 1e-8, 1e-6, np.linspace(0., .01, 101)]):
            candidate = query + (amount * np.sin(t * 1.7))[:, None]
            scores.append(_score(_best_window(norm, candidate, query_tolerance=1/150)[0]))
        self.assertGreater(min(scores), 99.8)
        self.assertLess(max(abs(np.diff(scores))), .02)
        # A clearly visible oscillation or reversed trend still loses to
        # the nearly identical drawing; these are measured coordinates.
        material = query + (1 * np.sin(t * 1.7))[:, None]
        self.assertGreater(scores[-1], _score(_best_window(norm, material, query_tolerance=1/150)[0]) + 30)
        rise = query + np.linspace(0, 5, n)[:, None]
        fall = query + np.linspace(5, 0, n)[:, None]
        self.assertLess(_score(_best_window(_normalised_query(rise), fall, query_tolerance=1/150)[0]), 25)

    def test_pixel_identical_flat_close_charts_have_high_shape_agreement(self):
        n = 64
        t = np.arange(n)
        query = np.tile([100., 105., 95., 100.], (n, 1))
        query[:, 0] = 100 + np.where(t % 2 == 0, -1., 1.)
        near = query + (.01 * np.sin(t * 1.7))[:, None]
        images, extracted = [], []
        for values in (query, near):
            image = Image.new('RGB', (680, 230), '#171b24')
            draw = ImageDraw.Draw(image)
            lo, hi = values[:, 2].min(), values[:, 1].max()
            def y(v):
                return round(180 - (v - lo) / (hi - lo) * 150)
            for i, (op, high, low, close) in enumerate(values):
                x = 20 + i * 10
                color = '#ef5350' if close >= op else '#26a69a'
                draw.line((x, y(high), x, y(low)), fill=color)
                draw.rectangle((x - 3, min(y(op), y(close)), x + 3,
                                max(y(op), y(close))), fill=color)
            raw = io.BytesIO()
            image.save(raw, format='PNG')
            result = extract_candles(raw.getvalue())
            self.assertNotIn('error', result)
            self.assertEqual(len(result['candles']), n)
            images.append(image)
            extracted.append(result['candles'])
        np.testing.assert_array_equal(np.asarray(images[0]), np.asarray(images[1]))
        measured = np.array([[c[k] for k in ('open', 'high', 'low', 'close')]
                             for c in extracted[0]])
        self.assertEqual(np.ptp(measured[:, 3]), 0)
        self.assertGreater(_score(_best_window(_normalised_query(measured), near, query_tolerance=1/150)[0]), 99.8)

    def test_search_rank_and_display_share_server_derived_query_tolerance(self):
        from matcher import _SHAPE_NAMES, _SHAPE_WEIGHTS
        n = 64
        t = np.arange(n)
        query = np.tile([100., 105., 95., 100.], (n, 1))
        query[:, 0] = 100 + np.where(t % 2 == 0, -1., 1.)
        near = query + (.01 * np.sin(t * 1.7))[:, None]
        material = query + np.sin(t * 1.7)[:, None]
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'synthetic-coordinate-truth.sqlite')
            with sqlite3.connect(path) as db:
                db.executescript(
                    'CREATE TABLE stocks(symbol TEXT,name TEXT,industry TEXT,subindustry TEXT,exchange TEXT);'
                    'CREATE TABLE bars(symbol TEXT,date TEXT,open REAL,high REAL,low REAL,close REAL,volume REAL);')
                for symbol, values in (('near', near), ('material', material)):
                    db.execute('INSERT INTO stocks VALUES(?,?,?,?,?)',
                               (symbol, symbol, 'coordinate_truth', 'coordinate_truth', 'SZ'))
                    for i, row in enumerate(values):
                        date = str(np.datetime64('2020-01-01') + np.timedelta64(i, 'D'))
                        db.execute('INSERT INTO bars VALUES(?,?,?,?,?,?,?)', (symbol, date, *row, 100))
            candles = [dict(zip(('open', 'high', 'low', 'close'), row)) for row in query]
            for basis in ('relative', 'calibrated'):
                with self.subTest(price_basis=basis):
                    result = search(path, candles, price_basis=basis, min_followup_bars=0,
                                    query_tolerance=1/150)
                    self.assertEqual(result['query_tolerance'], 1/150)
                    hit = result['results'][0]
                    self.assertEqual(hit['symbol'], 'near')
                    self.assertGreater(hit['score'], 99.8)
                    errors = _shape_distances(_normalised_query(query), _normalised_query(near)[None],
                                              query_tolerance=1/150)[:, 0]
                    self.assertEqual(hit['shape_components'],
                                     dict(zip(_SHAPE_NAMES, [_score(e) for e in errors])))
                    self.assertEqual(hit['score'], _score(hit['distance']))
                    if basis == 'calibrated':
                        self.assertEqual(hit['score_components']['shape'],
                                         _score(_SHAPE_WEIGHTS @ errors))
                    else:
                        self.assertAlmostEqual(hit['distance'], _SHAPE_WEIGHTS @ errors)

    def test_query_tolerance_keeps_hidden_slots_unobserved(self):
        n = 64
        t = np.arange(n)
        query = np.tile([100., 105., 95., 100.], (n, 1))
        candidate = query + (.01 * np.sin(t * 1.7))[:, None]
        slots = np.array([i for i in range(n) if i not in (11, 12, 17, 39)])
        norm = _normalised_query(query[slots])
        expected = _best_window(norm, candidate, query_positions=slots, query_length=n,
                                query_tolerance=1/150)
        candidate[np.setdiff1d(t, slots)] = [100000., 100001., 99999., 100000.]
        self.assertEqual(_best_window(norm, candidate, query_positions=slots, query_length=n,
                                     query_tolerance=1/150), expected)
        self.assertGreater(_score(expected[0]), 99.8)

    def test_invalid_query_tolerance_is_rejected_before_database_io(self):
        candles = [dict(open=100, high=105, low=95, close=100) for _ in range(8)]
        with tempfile.TemporaryDirectory() as folder:
            missing = os.path.join(folder, 'uncreated-parent', 'never-created.sqlite')
            for value in (-1, float('nan'), float('inf'), True, None, 1e200):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    search(missing, candles, query_tolerance=value)

    def test_local_dip_and_peak_survive_noise_and_real_missing_slots(self):
        for n in (256, 512):
            t = np.arange(n)
            trend = 100 + 20 * t / (n - 1)
            for sign in (-1, 1):
                close = trend + sign * 4 * np.maximum(0, 1 - abs(t - n // 2) / 3)
                def bars(cl):
                    op = cl - np.where(t % 3 == 0, .2, -.15)
                    return np.column_stack((op, np.maximum(op, cl) + .2,
                                            np.minimum(op, cl) - .2, cl))
                query = bars(close)
                near = query + (.3 * (-1.) ** t)[:, None]
                erased = bars(trend)
                slots = np.array([i for i in range(n) if i % 7 != 2
                                  or abs(i - n // 2) <= 4 or i in (0, n - 1)])
                for partial in (False, True):
                    with self.subTest(n=n, sign=sign, partial=partial):
                        options = {'query_positions': slots, 'query_length': n} if partial else {}
                        norm = _normalised_query(query[slots] if partial else query)
                        positive = _best_window(norm, near, **options)
                        self.assertLess(positive[0], _best_window(norm, erased, **options)[0])
                        if partial:
                            changed = near.copy()
                            changed[np.setdiff1d(t, slots)] = [100000., 100001., 99999., 100000.]
                            self.assertEqual(_best_window(norm, changed, **options), positive)

    def test_monotone_plateau_does_not_turn_tiny_noise_into_a_feature_penalty(self):
        for n in (53, 130, 512, 1024):
            t = np.arange(n)
            close = np.interp(t, [0, n // 4, n // 2, n - 1], [100, 110, 110, 130])
            for sign in (-1, 1):
                cl = 115 + sign * (close - 115)
                query = np.column_stack((cl - .2, cl + .3, cl - .4, cl))
                norm = _normalised_query(query)
                for amount in (1e-6, .001):
                    with self.subTest(n=n, sign=sign, amount=amount):
                        near = query + (amount * (-1.) ** t)[:, None]
                        self.assertGreater(_score(_best_window(norm, near)[0]), 99.5)

    def test_extract_candles_and_crop(self):
        image = Image.new("RGB", (480, 260), "white")
        draw = ImageDraw.Draw(image)
        for i in range(18):
            x = 25 + i * 24
            top, bottom = 45 + (i % 3) * 5, 150 - (i % 4) * 3
            color = "red" if i % 2 == 0 else "#18a957"
            draw.line((x, top - 12, x, bottom + 10), fill=color, width=2)
            draw.rectangle((x - 6, top, x + 6, bottom), fill=color)
        # A lower coloured band simulates volume; it must not become candles.
        for i in range(18):
            x = 25 + i * 24
            draw.rectangle((x - 5, 224 - i % 4, x + 5, 242), fill="#cc2222")
        data = io.BytesIO()
        image.save(data, format="PNG")
        result = extract_candles(data.getvalue(), crop=[0, 0, 1, 0.9])
        self.assertNotIn("error", result)
        self.assertGreaterEqual(len(result["candles"]), 8)
        self.assertTrue(all(0 <= c["x"] <= 1 for c in result["candles"]))
        self.assertTrue(all(len(c["bounds"]) == 4 for c in result["candles"]))

    def test_search_scale_invariance_scope_and_self_exclusion(self):
        query = []
        for i in range(10):
            op = 100 + i
            cl = op + (2 if i % 2 == 0 else -1)
            query.append({"open": op, "high": max(op, cl) + 3, "low": min(op, cl) - 2, "close": cl})
        handle, db_path = tempfile.mkstemp(suffix=".sqlite")
        os.close(handle)
        try:
            db = sqlite3.connect(db_path)
            db.executescript(
                "CREATE TABLE stocks(symbol TEXT PRIMARY KEY,name TEXT,industry TEXT,subindustry TEXT,exchange TEXT);"
                "CREATE TABLE bars(symbol TEXT,date TEXT,open REAL,high REAL,low REAL,close REAL,volume REAL,"
                "PRIMARY KEY(symbol,date));"
            )
            for symbol, sub in (("000001", "software"), ("000002", "software"), ("000003", "bank")):
                db.execute("INSERT INTO stocks VALUES(?,?,?,?,?)", (symbol, symbol, "industry", sub, "SZ"))
                for i, candle in enumerate(query):
                    values = [candle[k] for k in ("open", "high", "low", "close")]
                    if symbol == "000002":
                        values = [2 * value + 50 for value in values]
                    db.execute(
                        "INSERT INTO bars VALUES(?,?,?,?,?,?,?)",
                        (symbol, f"2020-01-{i + 1:02d}", *values, 100 + i),
                    )
            db.commit()
            db.close()
            result = search(db_path, query, scope="subindustry", source_symbol="000001", min_followup_bars=0)
            self.assertEqual([row["symbol"] for row in result["results"]], ["000002"])
            self.assertEqual(result["results"][0]["score"], 100.0)
            self.assertEqual(result["score_method"], "ohlc-shape-v11")
            self.assertEqual(result["match_mode"], "visual")
            self.assertEqual(result["price_basis"], "relative")
            self.assertIsNone(result["query_returns"])
            self.assertIsNone(result["query_range_change_pct"])
            self.assertEqual(set(result["results"][0]["score_components"]),
                             {"path", "rhythm", "candles", "direction", "turning_points", "tail"})
            self.assertTrue(all(v == 100 for v in result["results"][0]["score_components"].values()))
            self.assertEqual(result["results"][0]["match_end"], 9)
            all_scope = search(db_path, query, source_symbol="000001", min_followup_bars=0)
            self.assertNotIn("000001", [row["symbol"] for row in all_scope["results"]])
            with self.assertRaises(ValueError):
                search(db_path, query, scope="subindustry", subindustry="missing")
        finally:
            os.unlink(db_path)

    def test_shape_ranking_rhythm_anatomy_and_flat_degeneracy(self):
        # An independent turning path with alternating bodies and variable
        # wicks: a same-endpoint straight line is visibly a different pattern.
        n = 48
        t = np.arange(n)
        closes = 100 + np.interp(t, [0, 8, 16, 25, 34, 47], [0, 12, 5, 23, 13, 32]) + .8 * (-1.) ** t
        bodies = np.where(t % 3 == 0, 1.6, -.7)
        opens = closes - bodies
        highs = np.maximum(opens, closes) + .4 + (t % 4) * .25
        lows = np.minimum(opens, closes) - .5 - (t % 5) * .2
        query = np.column_stack((opens, highs, lows, closes))
        norm = _normalised_query(query)

        smooth = query + (np.linspace(closes[0], closes[-1], n) - closes)[:, None]
        shifted = query + (np.interp(t - 7, t, closes) - closes)[:, None]
        wrong_wicks = query.copy()
        wrong_wicks[:, 1] = np.maximum(opens, closes) + 8
        wrong_wicks[:, 2] = np.minimum(opens, closes) - 8
        reversed_path = query[::-1].copy()
        reversed_path[:, [0, 3]] = reversed_path[:, [3, 0]]
        noisy = query + (.03 * np.sin(t))[:, None]
        variants = {"exact": query * 2 + 83, "small_noise": noisy, "straight": smooth,
                    "wrong_turns": shifted, "wrong_wicks": wrong_wicks, "reversed": reversed_path,
                    "flat": np.full_like(query, 100)}
        scores = {name: _score(_best_window(norm, bars)[0]) for name, bars in variants.items()}
        self.assertEqual(scores["exact"], 100)
        self.assertGreater(scores["small_noise"], 95)
        self.assertGreater(scores["small_noise"], max(scores[k] for k in ("straight", "wrong_turns", "wrong_wicks")))
        self.assertLess(scores["straight"], 85)
        self.assertLess(scores["wrong_turns"], 85)
        self.assertLess(scores["wrong_wicks"], 90)
        self.assertLess(scores["reversed"], 20)
        self.assertLess(scores["flat"], 10)
        flat = np.full_like(query, 100)
        self.assertEqual(_score(_best_window(_normalised_query(flat), flat * 2 + 50)[0]), 100)
        self.assertLess(_score(_best_window(_normalised_query(flat), query)[0]), 10)

        # Scan every window: the exact hit remains discoverable late in the
        # same stock, with different prices and both larger/smaller chunks.
        history = np.vstack((smooth, np.full_like(query, 200), variants["exact"]))
        for chunk in (7, 2048):
            distance, start, count = _best_window(norm, history, chunk_size=chunk)
            self.assertEqual(start, n * 2)
            self.assertEqual(count, len(history) - n + 1)
            self.assertEqual(_score(distance), 100)

    def test_date_gap_excludes_spliced_perfect_hit_but_keeps_both_sides(self):
        closes = np.array([100, 103, 101, 107, 104, 109, 106, 113.])
        opens = closes - np.array([1, -2, 2, -1, 1.5, -.8, 2.2, -1.3])
        values = np.column_stack((opens, np.maximum(opens, closes) + .7,
                                  np.minimum(opens, closes) - .6, closes))
        query = [dict(zip(("open", "high", "low", "close"), row)) for row in values]
        noisy = values + (.3 * np.sin(np.arange(8)))[:, None]
        later_noise = values + (.5 * np.cos(np.arange(8)))[:, None]
        spacer = np.full_like(values, 200)
        histories = {"000001": values,  # Only a perfect window across a 93-day gap.
                     "000002": np.vstack((noisy, spacer, values * 2 + 50)),
                     "000003": np.vstack((values * 3 + 70, spacer, later_noise)),
                     "000004": np.vstack((noisy, values, later_noise))}
        handle, db_path = tempfile.mkstemp(suffix=".sqlite")
        os.close(handle)
        try:
            with sqlite3.connect(db_path) as db:
                db.executescript(
                    "CREATE TABLE stocks(symbol TEXT PRIMARY KEY,name TEXT,industry TEXT,subindustry TEXT,exchange TEXT);"
                    "CREATE TABLE bars(symbol TEXT,date TEXT,open REAL,high REAL,low REAL,close REAL,volume REAL,"
                    "PRIMARY KEY(symbol,date));"
                )
                for symbol, history in histories.items():
                    db.execute("INSERT INTO stocks VALUES(?,?,?,?,?)", (symbol, symbol, "industry", "sub", "SZ"))
                    split = 4 if len(history) == 8 else 12
                    for i, row in enumerate(history):
                        date = f"2020-01-{i + 1:02d}" if i < split else f"2020-10-{i - split + 1:02d}"
                        db.execute("INSERT INTO bars VALUES(?,?,?,?,?,?,?)", (symbol, date, *row, 100))
            db.close()
            result = search(db_path, query, min_followup_bars=0)
            hits = {hit["symbol"]: hit for hit in result["results"]}
            self.assertNotIn("000001", hits)
            self.assertEqual(hits["000002"]["match_start"], 16)
            self.assertEqual(hits["000003"]["match_start"], 0)
            self.assertEqual(hits["000002"]["score"], 100)
            self.assertEqual(hits["000003"]["score"], 100)
            self.assertLess(hits["000004"]["score"], 100)
            self.assertEqual(result["skipped_windows"], 22)
            self.assertEqual(result["searched_windows"], 30)
            self.assertEqual(result["skipped_gap_stocks"], 4)
            self.assertTrue(any("超过31自然日" in warning for warning in result["warnings"]))
            for hit in hits.values():
                dates = np.asarray([bar["date"] for bar in hit["bars"]], dtype="datetime64[D]")
                matched = dates[hit["match_start"]:hit["match_end"] + 1]
                self.assertTrue(np.all(np.diff(matched) <= np.timedelta64(31, "D")))
                for gap_index in np.flatnonzero(np.diff(dates) > np.timedelta64(31, "D")):
                    self.assertIsNone(hit["bars"][gap_index + 1]["day_change_pct"])

            # Strictly greater than 31, not >=31. Only one window is legal at
            # the boundary; an all-invalid mask returns no fabricated hit.
            for gap_days in (31, 32):
                with sqlite3.connect(db_path) as db:
                    db.execute("DELETE FROM bars WHERE symbol='000001' AND date>'2020-01-04'")
                    for i in range(4):
                        date = str(np.datetime64("2020-01-04") + np.timedelta64(gap_days + i, "D"))
                        db.execute("INSERT INTO bars VALUES(?,?,?,?,?,?,?)", ("000001", date, *values[i + 4], 100))
                db.close()
                boundary = search(db_path, query, top_k=8, min_followup_bars=0)
                symbols = {hit["symbol"] for hit in boundary["results"]}
                self.assertEqual("000001" in symbols, gap_days == 31)
            for chunk in (3, 2048):
                mask = np.zeros(len(histories["000002"]) - len(values) + 1, dtype=bool)
                mask[16] = True
                distance, start, count = _best_window(_normalised_query(values), histories["000002"],
                                                      chunk_size=chunk, valid_windows=mask)
                self.assertEqual((start, count, _score(distance)), (16, 1, 100))
                distance, start, count = _best_window(_normalised_query(values), values,
                                                      valid_windows=np.array([False]))
                self.assertEqual((start, count, _score(distance)), (-1, 0, 0))
        finally:
            os.unlink(db_path)

    def test_macro_turns_tail_and_wick_outlier(self):
        n = 53
        t = np.arange(n)
        points = [0, 7, 17, 24, 27, 35, 45, 52]
        closes = 100 + np.interp(t, points, [10, 0, 17, 12, 18, 15, 24, 14]) + .15 * np.sin(t)

        def bars(cl):
            opening = cl - np.where(t % 3 == 0, .9, -.5)
            return np.column_stack((opening, np.maximum(opening, cl) + .7,
                                    np.minimum(opening, cl) - .6, cl))

        query = bars(closes)
        original = query.copy()
        norm = _normalised_query(query)
        wrong_peak = bars(100 + np.interp(t, points, [10, 0, 24, 12, 18, 15, 17, 14]) + .15 * np.sin(t))
        wrong_tail = closes.copy()
        first = n - int(round(n * .2))
        wrong_tail[first:] = 2 * wrong_tail[first] - wrong_tail[first:]
        wrong_tail = bars(wrong_tail)
        spike = query.copy()
        spike[14, 1] += 35  # A single tall wick must not relocate a macro peak.
        cases = {"exact": query * 2 + 60, "noise": query + (.02 * np.sin(t * 1.1))[:, None],
                 "wrong_peak": wrong_peak, "wrong_tail": wrong_tail,
                 "wick_spike": spike, "flat": np.full_like(query, 100.)}
        errors = {name: _shape_distances(norm, _normalised_query(value)[None])[:, 0]
                  for name, value in cases.items()}
        scores = {name: _score(_best_window(norm, value)[0]) for name, value in cases.items()}
        self.assertEqual(scores["exact"], 100)
        self.assertGreater(scores["noise"], 98)
        self.assertLess(scores["wrong_peak"], 80)
        self.assertLess(scores["wrong_tail"], 80)
        self.assertEqual(errors["wrong_peak"][4], 1)
        self.assertEqual(errors["wrong_tail"][5], 1)
        self.assertEqual(errors["wick_spike"][4], 0)
        self.assertEqual(errors["flat"][4], 1)
        self.assertEqual(errors["flat"][5], 1)
        self.assertTrue(np.all(errors["exact"] < 1e-10))
        np.testing.assert_array_equal(query, original)

    def test_flat_top_and_bottom_turning_time_survives_tiny_noise(self):
        t = np.arange(53)
        plateau = np.interp(t, [0, 7, 19, 43, 52], [110, 100, 120, 120, 110])
        for closes in (plateau, 220 - plateau):
            query = np.column_stack((closes - .8, closes + .6, closes - 1.5, closes))
            norm = _normalised_query(query)
            for amount in (1e-6, .01):
                with self.subTest(flat_top=closes[25] > closes[0], noise=amount):
                    offsets = np.zeros(53)
                    offsets[19:44] = np.linspace(-amount, amount, 25)
                    candidate = query + offsets[:, None]
                    errors = _shape_distances(norm, _normalised_query(candidate)[None])[:, 0]
                    self.assertLess(errors[4], .01)
                    self.assertGreater(_score(_best_window(norm, candidate)[0]), 99)
            self.assertEqual(_score(_best_window(norm, query * 2 + 60)[0]), 100)

    def test_calibrated_returns_rank_amplitude_and_keep_price_scale_invariance(self):
        query = []
        for i in range(10):
            op, cl = 100 + i, 100 + i + (2 if i % 2 == 0 else -1)
            query.append({"open": op, "high": max(op, cl) + 3,
                          "low": min(op, cl) - 2, "close": cl})
        values = np.asarray([[c[k] for k in ("open", "high", "low", "close")] for c in query], dtype=float)
        amplified = 100 + 3 * (values - 100)
        scaled = values * 2
        handle, db_path = tempfile.mkstemp(suffix=".sqlite")
        os.close(handle)
        try:
            with sqlite3.connect(db_path) as db:
                db.executescript(
                    "CREATE TABLE stocks(symbol TEXT PRIMARY KEY,name TEXT,industry TEXT,subindustry TEXT,exchange TEXT);"
                    "CREATE TABLE bars(symbol TEXT,date TEXT,open REAL,high REAL,low REAL,close REAL,volume REAL,"
                    "PRIMARY KEY(symbol,date));"
                )
                histories = {"000001": amplified,
                             "000002": np.vstack(([30, 31, 29, 30], scaled)),
                             "000003": np.zeros_like(values),
                             "000004": -np.ones_like(values)}
                for symbol, bars in histories.items():
                    db.execute("INSERT INTO stocks VALUES(?,?,?,?,?)", (symbol, symbol, "industry", "sub", "SZ"))
                    for i, row in enumerate(bars):
                        db.execute("INSERT INTO bars VALUES(?,?,?,?,?,?,?)",
                                   (symbol, f"2020-01-{i + 1:02d}", *row, 100))
            db.close()
            shape_only = search(db_path, query, min_followup_bars=0)
            shape_hits = {hit["symbol"]: hit for hit in shape_only["results"]}
            self.assertEqual(shape_hits["000001"]["score"], 100)
            self.assertEqual(shape_hits["000002"]["score"], 100)
            for symbol in ("000003", "000004"):
                self.assertTrue(all(bar["day_change_pct"] is None and bar["body_change_pct"] is None
                                    for bar in shape_hits[symbol]["bars"]))

            result = search(db_path, query, price_basis="calibrated", match_mode="strict", min_followup_bars=0)
            self.assertEqual(result["price_basis"], "calibrated")
            self.assertEqual(result["score_method"], "ohlc-shape-returns-v11")
            self.assertEqual(result["match_mode"], "strict")
            self.assertEqual(result["score_weights"], {"shape": .60, "daily_return": .25, "body_return": .15})
            self.assertEqual(result["return_error_scale_pct_points"], 3)
            self.assertEqual([hit["symbol"] for hit in result["results"]], ["000002", "000001"])
            exact, changed = result["results"]
            self.assertEqual(exact["score"], 100)
            self.assertLess(changed["score"], 90)
            self.assertEqual(exact["score_components"], {"shape": 100, "daily_return": 100, "body_return": 100})
            self.assertEqual(changed["score_components"]["shape"], 100)
            expected_day_error = np.sqrt(np.mean(((amplified[1:, 3] / amplified[:-1, 3] - 1)
                                                  - (values[1:, 3] / values[:-1, 3] - 1)) ** 2)) * 100
            self.assertAlmostEqual(changed["return_error_pct_points"]["daily_return"], expected_day_error)
            self.assertAlmostEqual(changed["score"], sum(result["score_weights"][key] * value
                                                         for key, value in changed["score_components"].items()), delta=.01)
            self.assertAlmostEqual(result["query_range_change_pct"], (values[-1, 3] / values[0, 3] - 1) * 100)
            self.assertIsNone(result["query_returns"][0]["day_change_pct"])
            self.assertAlmostEqual(result["query_returns"][0]["body_change_pct"], 2)
            self.assertAlmostEqual(result["query_returns"][1]["day_change_pct"], (100 / 102 - 1) * 100)
            self.assertEqual(exact["match_start"], 1)
            first_match = exact["bars"][exact["match_start"]]
            self.assertAlmostEqual(first_match["day_change_pct"], (scaled[0, 3] / 30 - 1) * 100)
            self.assertIsNone(changed["bars"][0]["day_change_pct"])
            self.assertTrue(any("000003" in warning for warning in result["warnings"]))
            self.assertTrue(any("000004" in warning for warning in result["warnings"]))
            visual = search(db_path, query, price_basis="calibrated", min_followup_bars=0)
            self.assertEqual(visual["match_mode"], "visual")
            self.assertEqual(visual["score_weights"], {"shape": .85, "daily_return": .10, "body_return": .05})
            self.assertEqual(visual["results"][0]["score"], 100)
            self.assertGreater(visual["results"][1]["score"], changed["score"])
            for hit in visual["results"]:
                self.assertAlmostEqual(hit["score"], sum(visual["score_weights"][key] * value
                                                         for key, value in hit["score_components"].items()), delta=.01)
            for price in (0, -1):
                invalid = [dict.fromkeys(("open", "high", "low", "close"), price) for _ in query]
                with self.assertRaisesRegex(ValueError, "strictly positive"):
                    search(db_path, invalid, price_basis="calibrated")
            with self.assertRaisesRegex(ValueError, "price_basis"):
                search(db_path, query, price_basis="invalid")
            with self.assertRaisesRegex(ValueError, "match_mode"):
                search(db_path, query, match_mode="invalid")

            # Within one stock, the return-aware scan must choose the actual
            # percent match, even when an earlier window has identical shape.
            history = np.vstack((amplified, np.full_like(values, 400), scaled))
            for chunk in (3, 2048):
                for mode in ("visual", "strict"):
                    distance, start, _ = _best_window(_normalised_query(values), history,
                                                     chunk_size=chunk, query_prices=values, match_mode=mode)
                    self.assertEqual(start, len(values) * 2)
                    self.assertEqual(_score(distance), 100)

            # The fixed 3pp scale is a half-agreement point, not a cutoff.
            # Large but different return errors must remain strictly ordered
            # even when the raw shapes are exactly the same.
            self.assertEqual(_score(_return_penalty(0.)), 100)
            self.assertEqual(_score(_return_penalty(.03)), 50)
            self.assertEqual(_score(_return_penalty(float("inf"))), 0)
            with sqlite3.connect(db_path) as db:
                for symbol, amplitude in (("000005", 7), ("000006", 12)):
                    db.execute("INSERT INTO stocks VALUES(?,?,?,?,?)", (symbol, symbol, "industry", "sub", "SZ"))
                    for i, row in enumerate(100 + amplitude * (values - 100)):
                        db.execute("INSERT INTO bars VALUES(?,?,?,?,?,?,?)",
                                   (symbol, f"2020-01-{i + 1:02d}", *row, 100))
            db.close()
            large = search(db_path, query, price_basis="calibrated", top_k=8, min_followup_bars=0)
            hits = {hit["symbol"]: hit for hit in large["results"]}
            self.assertGreater(hits["000001"]["score"], hits["000005"]["score"])
            self.assertGreater(hits["000005"]["score"], hits["000006"]["score"])
            for key in ("daily_return", "body_return"):
                closer, farther = hits["000005"], hits["000006"]
                self.assertGreater(closer["return_error_pct_points"][key], 3)
                self.assertGreater(farther["return_error_pct_points"][key], closer["return_error_pct_points"][key])
                self.assertGreater(closer["score_components"][key], farther["score_components"][key])
                self.assertGreater(farther["score_components"][key], 0)
                self.assertLess(closer["score_components"][key], 50)
                for hit in (closer, farther):
                    expected = 100 * 3 / (hit["return_error_pct_points"][key] + 3)
                    self.assertAlmostEqual(hit["score_components"][key], expected, delta=.005)
            for hit in (hits["000005"], hits["000006"]):
                self.assertEqual(hit["score_components"]["shape"], 100)
                expected = sum(large["score_weights"][key] * value for key, value in hit["score_components"].items())
                self.assertAlmostEqual(hit["score"], expected, delta=.01)
        finally:
            os.unlink(db_path)

    def test_followup_filters_before_ranking_and_never_scores_future_returns(self):
        closes = np.array([100, 103, 101, 107, 104, 109, 106, 113.])
        opening = closes - np.array([1, -2, 2, -1, 1.5, -.8, 2.2, -1.3])
        values = np.column_stack((opening, np.maximum(opening, closes) + .7,
                                  np.minimum(opening, closes) - .6, closes))
        query = [dict(zip(("open", "high", "low", "close"), row)) for row in values]
        old = values + (.03 * np.sin(np.arange(8)))[:, None]
        follow = np.repeat((200 + .7 * np.arange(24))[:, None], 4, axis=1)
        histories = {"000001": np.vstack((old, follow, values)),
                     "000002": np.vstack((values, follow[:20]))}
        handle, db_path = tempfile.mkstemp(suffix=".sqlite")
        os.close(handle)
        try:
            with sqlite3.connect(db_path) as db:
                db.executescript(
                    "CREATE TABLE stocks(symbol TEXT PRIMARY KEY,name TEXT,industry TEXT,subindustry TEXT,exchange TEXT);"
                    "CREATE TABLE bars(symbol TEXT,date TEXT,open REAL,high REAL,low REAL,close REAL,volume REAL,"
                    "PRIMARY KEY(symbol,date));"
                )
                for symbol, history in histories.items():
                    db.execute("INSERT INTO stocks VALUES(?,?,?,?,?)", (symbol, symbol, "industry", "sub", "SZ"))
                    for i, row in enumerate(history):
                        # Stock 2's match is complete, but its follow-up has a
                        # long gap. It must not masquerade as 20 adjacent days.
                        offset = i + (100 if symbol == "000002" and i >= 11 else 0)
                        date = str(np.datetime64("2020-01-01") + np.timedelta64(offset, "D"))
                        db.execute("INSERT INTO bars VALUES(?,?,?,?,?,?,?)", (symbol, date, *row, 100))
            db.close()
            historical = search(db_path, query)
            self.assertEqual(historical["min_followup_bars"], 20)
            self.assertEqual([hit["symbol"] for hit in historical["results"]], ["000001"])
            hit = historical["results"][0]
            self.assertEqual(hit["match_start"], 0)
            self.assertLess(hit["score"], 100)  # Latest is exact but lacks future bars.
            self.assertEqual(hit["followup_bars"], 32)
            self.assertEqual(hit["followup_horizon"], 20)
            self.assertEqual(hit["end_of_followup_date"], "2020-01-28")
            self.assertAlmostEqual(hit["followup_return_pct"], (follow[19, 3] / old[-1, 3] - 1) * 100)
            self.assertGreater(historical["skipped_followup_windows"], 0)
            self.assertEqual(historical["skipped_followup_gap_windows"], 1)
            self.assertEqual(hit["score"], _score(_best_window(_normalised_query(values), old)[0]))

            unlimited = search(db_path, query, min_followup_bars=0)
            latest = next(hit for hit in unlimited["results"] if hit["symbol"] == "000001")
            self.assertEqual((latest["match_start"], latest["score"], latest["followup_bars"]), (32, 100, 0))
            self.assertEqual(latest["followup_horizon"], 0)
            self.assertIsNone(latest["end_of_followup_date"])
            self.assertIsNone(latest["followup_return_pct"])
            self.assertEqual(unlimited["skipped_followup_windows"], 0)
            empty = search(db_path, query, source_symbol="000001")
            self.assertEqual(empty["results"], [])
            self.assertTrue(any("没有生成匹配结果" in warning for warning in empty["warnings"]))

            # Change only future prices from a gain to a loss: eligibility,
            # matched prices, score and selected window must stay identical.
            with sqlite3.connect(db_path) as db:
                db.execute("UPDATE bars SET open=open*.3,high=high*.3,low=low*.3,close=close*.3 "
                           "WHERE symbol='000001' AND date BETWEEN '2020-01-09' AND '2020-02-01'")
            db.close()
            changed = search(db_path, query)["results"][0]
            self.assertEqual((changed["start_date"], changed["end_date"], changed["score"]),
                             (hit["start_date"], hit["end_date"], hit["score"]))
            self.assertLess(changed["followup_return_pct"], 0)
            self.assertGreater(hit["followup_return_pct"], 0)

            # Exactly n+20 real bars is sufficient once the date gap is fixed.
            with sqlite3.connect(db_path) as db:
                db.execute("DELETE FROM bars WHERE symbol='000002'")
                for i, row in enumerate(histories["000002"]):
                    date = str(np.datetime64("2020-01-01") + np.timedelta64(i, "D"))
                    db.execute("INSERT INTO bars VALUES(?,?,?,?,?,?,?)", ("000002", date, *row, 100))
            db.close()
            boundary = search(db_path, query, source_symbol="000001")["results"][0]
            self.assertEqual((boundary["score"], boundary["followup_bars"], boundary["followup_horizon"]), (100, 20, 20))
            self.assertEqual(boundary["end_of_followup_date"], "2020-01-28")
            for invalid in (-1, 121, 1.5, "20", True, None):
                with self.assertRaisesRegex(ValueError, "min_followup_bars"):
                    search(db_path, query, min_followup_bars=invalid)
        finally:
            os.unlink(db_path)

    def test_partial_query_keeps_full_window_and_ignores_hidden_prices(self):
        rng = np.random.default_rng(73)

        def random_bars(n):
            close = 100 + np.cumsum(rng.normal(0, 2, n))
            opening = close + rng.normal(0, .8, n)
            return np.column_stack((opening, np.maximum(opening, close) + rng.uniform(.2, 1.5, n),
                                    np.minimum(opening, close) - rng.uniform(.2, 1.5, n), close))

        values = random_bars(24)
        positions = [i for i in range(24) if i not in (5, 6, 7, 8)]
        observed = values[positions]
        history = np.vstack((random_bars(17), values * 2, random_bars(25)))
        changed = history.copy()
        changed[17 + np.array([5, 6, 7, 8])] = [9000, 10000, 8000, 9500]
        for chunk in (7, 2048):
            complete = _best_window(_normalised_query(values), history, chunk_size=chunk)
            self.assertEqual((complete[1], _score(complete[0])), (17, 100))
            for candidate in (history, changed):
                for calibrated in (False, True):
                    distance, start, count = _best_window(
                        _normalised_query(observed), candidate, chunk_size=chunk,
                        query_positions=positions, query_length=24,
                        query_prices=observed if calibrated else None)
                    self.assertEqual((start, count, _score(distance)), (17, len(history) - 24 + 1, 100))

        handle, db_path = tempfile.mkstemp(suffix=".sqlite")
        os.close(handle)
        try:
            with sqlite3.connect(db_path) as db:
                db.executescript(
                    "CREATE TABLE stocks(symbol TEXT PRIMARY KEY,name TEXT,industry TEXT,subindustry TEXT,exchange TEXT);"
                    "CREATE TABLE bars(symbol TEXT,date TEXT,open REAL,high REAL,low REAL,close REAL,volume REAL);"
                )
                histories = {"000001": changed, "000002": np.vstack((values, random_bars(19))),
                             "000003": np.vstack((values, random_bars(20)))}
                for symbol, bars in histories.items():
                    db.execute("INSERT INTO stocks VALUES(?,?,?,?,?)", (symbol, symbol, "industry", "sub", "SZ"))
                    for i, row in enumerate(bars):
                        # The gap falls between hidden positions: it still
                        # invalidates the full historical window.
                        offset = i + (100 if symbol == "000003" and i >= 7 else 0)
                        date = str(np.datetime64("2020-01-01") + np.timedelta64(offset, "D"))
                        db.execute("INSERT INTO bars VALUES(?,?,?,?,?,?,?)", (symbol, date, *row, 100))
            query = [dict(zip(("open", "high", "low", "close"), row)) for row in observed]
            result = search(db_path, query, query_positions=positions, query_length=24)
            self.assertEqual((result["query_length"], result["verified_query_bars"], result["missing_query_bars"]),
                             (24, 20, 4))
            self.assertEqual(result["score_weights"], {"shape": 1., "daily_return": 0., "body_return": 0.})
            self.assertIsNone(result["query_returns"])
            self.assertIsNone(result["query_range_change_pct"])
            self.assertEqual([hit["symbol"] for hit in result["results"]], ["000001"])
            hit = result["results"][0]
            self.assertEqual((hit["match_start"], hit["match_end"], hit["score"]), (17, 40, 100))
            self.assertEqual((hit["start_date"], hit["end_date"], hit["end_of_followup_date"]),
                             ("2020-01-18", "2020-02-10", "2020-03-01"))
            self.assertEqual(hit["followup_bars"], 25)
            self.assertIsNone(hit["return_error_pct_points"])
            for invalid in ([0] * 20, positions[::-1], [-1] + positions[1:], positions[:-1] + [24],
                            positions[:-1] + [23.0], positions[:-1] + [True], positions[:-1],
                            positions[:-1] + [10 ** 100], np.array(0)):
                with self.subTest(positions=invalid), self.assertRaisesRegex(ValueError, "query_positions"):
                    search(db_path, query, query_positions=invalid, query_length=24)
            for invalid in (19, 1025, True, "24", 24.0):
                with self.subTest(length=invalid), self.assertRaisesRegex(ValueError, "query_length"):
                    search(db_path, query, query_positions=positions, query_length=invalid)
            with self.assertRaisesRegex(ValueError, "query_positions"):
                search(db_path, query, query_length=24)
        finally:
            os.unlink(db_path)

    def test_partial_returns_skip_gaps_and_unverified_tail(self):
        positions = [0, 1, 2, 4, 5, 6, 8, 9]
        close = np.array([100, 101, 102, 150, 153, 155, 200, 199.])
        values = np.column_stack((close * .99, close * 1.02, close * .98, close))
        candidate = values * np.array([2, 2, 2, 3, 3, 3, 4, 4])[:, None]
        errors = _return_errors(values, candidate.T[None], positions, 10)
        np.testing.assert_allclose(errors, 0, atol=1e-15)
        # Compressing time would count both multi-slot jumps as daily returns.
        self.assertGreater(_return_errors(values, candidate.T[None])[0, 0], .1)

        handle, db_path = tempfile.mkstemp(suffix=".sqlite")
        os.close(handle)
        try:
            with sqlite3.connect(db_path) as db:
                db.executescript(
                    "CREATE TABLE stocks(symbol TEXT PRIMARY KEY,name TEXT,industry TEXT,subindustry TEXT,exchange TEXT);"
                    "CREATE TABLE bars(symbol TEXT,date TEXT,open REAL,high REAL,low REAL,close REAL,volume REAL);"
                    "INSERT INTO stocks VALUES('000001','test','industry','sub','SZ');"
                )
                full = np.tile([100., 102., 98., 100.], (20, 1))
                full[positions] = candidate
                for i, row in enumerate(full):
                    db.execute("INSERT INTO bars VALUES(?,?,?,?,?,?,?)",
                               ("000001", str(np.datetime64("2020-01-01") + np.timedelta64(i, "D")), *row, 100))
            query = [dict(zip(("open", "high", "low", "close"), row)) for row in values]
            result = search(db_path, query, query_positions=positions, query_length=10,
                            price_basis="calibrated", min_followup_bars=0)
            self.assertEqual(result["verified_daily_return_pairs"], 5)
            self.assertEqual(len(result["query_returns"]), 10)
            for slot in (0, 3, 4, 7, 8):
                self.assertIsNone(result["query_returns"][slot]["day_change_pct"])
            for slot in (3, 7):
                self.assertIsNone(result["query_returns"][slot]["body_change_pct"])
            self.assertIsNotNone(result["query_returns"][1]["day_change_pct"])

            # With no adjacent observations, daily returns carry zero weight.
            # The full tail has just one measured close, so it is also unknown.
            isolated = [0, 2, 4, 6, 8, 10, 12, 18]
            sparse = search(db_path, query, query_positions=isolated, query_length=20,
                            price_basis="calibrated", min_followup_bars=0)
            self.assertEqual(sparse["verified_daily_return_pairs"], 0)
            self.assertEqual(sparse["score_weights"]["daily_return"], 0)
            self.assertAlmostEqual(sum(sparse["score_weights"].values()), 1)
            self.assertEqual(sparse["shape_component_weights"]["tail"], 0)
            self.assertIsNone(sparse["query_range_change_pct"])
            hit = sparse["results"][0]
            self.assertTrue(np.isfinite(hit["score"]))
            self.assertIsNone(hit["score_components"]["daily_return"])
            self.assertIsNone(hit["return_error_pct_points"]["daily_return"])
            self.assertIsNone(hit["shape_components"]["tail"])
            self.assertAlmostEqual(hit["score"], sum(weight * hit["score_components"][name]
                for name, weight in sparse["score_weights"].items() if weight), delta=.01)
        finally:
            os.unlink(db_path)


    def test_multipeak_noise_ranks_above_erased_valley_with_real_partial_slots(self):
        # The positive moves one peak by .15; the negative erases a 1.5..5
        # unit valley. Reflection supplies independent double-bottom cases.
        for n in (65, 129):
            t, step = np.arange(n), (n - 1) // 4

            def bars(close):
                op = close - np.where(t % 2 == 0, .15, -.12)
                return np.column_stack((op, np.maximum(op, close) + .2,
                                        np.minimum(op, close) - .2, close))

            slots = np.array([i for i in range(n) if i % 7 not in (2, 3)
                              or i in (0, step, 2 * step, 3 * step, n - 1)])
            hidden = np.setdiff1d(np.arange(n), slots)
            for depth in (1.5, 3., 5.):
                close = np.interp(t, [0, step, 2 * step, 3 * step, n - 1],
                                  [100, 110, 110 - depth, 110, 100])
                bump = .15 * np.maximum(0, 1 - abs(t - step) / (step / 2))
                erased = np.interp(t, [0, step, 3 * step, n - 1], [100, 110, 110, 100])
                for sign in (1, -1):
                    query, positive, negative = [bars(110 + sign * (value - 110))
                                                  for value in (close, close + bump, erased)]
                    for partial in (False, True):
                        with self.subTest(n=n, depth=depth, sign=sign, partial=partial):
                            options = {"query_positions": slots, "query_length": n} if partial else {}
                            norm = _normalised_query(query[slots] if partial else query)
                            near = _best_window(norm, positive, **options)
                            wrong = _best_window(norm, negative, **options)
                            self.assertLess(near[0], wrong[0])
                            self.assertEqual(_score(_best_window(norm, query * 2 + 37, **options)[0]), 100)
                            if partial:
                                changed = positive.copy()
                                changed[hidden] = [100000., 100001., 99999., 100000.]
                                for chunk in (3, 2048):
                                    self.assertEqual(_best_window(norm, changed, chunk_size=chunk, **options), near)

    def test_multipeak_score_changes_continuously_across_near_extreme_threshold(self):
        t = np.arange(65)
        close = np.interp(t, [0, 16, 32, 48, 64], [100, 110, 107, 110, 100])
        for sign in (1, -1):
            def bars(value):
                cl = 110 + sign * (value - 110)
                op = cl - np.where(t % 2 == 0, .15, -.12)
                return np.column_stack((op, np.maximum(op, cl) + .2,
                                        np.minimum(op, cl) - .2, cl))

            norm = _normalised_query(bars(close))
            scores = [_score(_best_window(norm, bars(close + amount * np.maximum(0, 1 - abs(t - 16) / 8)))[0])
                      for amount in np.linspace(.075, .175, 201)]
            # A .0005-unit input step previously caused a six-point jump.
            self.assertLess(np.max(abs(np.diff(scores))), .2)


    def test_missing_nominal_context_retains_visible_local_dip(self):
        n = 512
        t = np.arange(n)
        trend = 100 + 20 * t / (n - 1)
        def bars(close):
            opening = close - np.where(t % 3 == 0, .2, -.15)
            return np.column_stack((opening, np.maximum(opening, close) + .2,
                                    np.minimum(opening, close) - .2, close))
        query = bars(trend - 4 * np.maximum(0, 1 - abs(t - n // 2) / 12))
        near = query + (.3 * (-1.) ** t)[:, None]
        slots = t[(abs(t - n // 2) == 0) | (abs(t - n // 2) > 7)]
        observed = query[slots]
        low, high = observed[:, 2].min(), observed[:, 1].max()
        measured = high - np.rint((high - observed) / (high - low) * 150) * (high - low) / 150
        for calibrated in (False, True):
            distances = [_best_window(_normalised_query(measured), values,
                         query_positions=slots, query_length=n, query_tolerance=1/150,
                         query_prices=measured if calibrated else None)[0]
                         for values in (near, bars(trend))]
            self.assertLess(distances[0], distances[1])


    def test_partial_context_requires_two_bounded_actual_endpoints(self):
        from matcher import _local_turn_context
        for radius in (3, 5):
            for left, right, valid in ((radius, 2*radius, True), (2*radius, radius, True),
                                       (2*radius, 2*radius, True), (2*radius+1, radius, False),
                                       (radius, 2*radius+1, False)):
                slots = np.array([0, left, left + right])
                actual = _local_turn_context(np.array([2., 0., 3.]), slots, radius)[:, 1]
                np.testing.assert_array_equal(actual, [-2., 3.] if valid else [0., 0.])


    def test_partial_context_is_actual_delta_with_no_monotone_turn(self):
        from matcher import _local_turn_context
        slots = np.array([0, 4, 10, 16, 21, 30])
        values = slots.astype(float) * 2 + 7
        radius = 5
        actual = _local_turn_context(values, slots, radius)
        expected = np.zeros_like(actual)
        for i, slot in enumerate(slots):
            left = np.flatnonzero((slot - slots >= radius) & (slot - slots <= 2*radius))
            right = np.flatnonzero((slots - slot >= radius) & (slots - slot <= 2*radius))
            if len(left) and len(right):
                expected[:, i] = [values[i] - values[left[-1]], values[right[0]] - values[i]]
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(_local_turn_context(values*3+100, slots, radius), actual*3)
        self.assertFalse(np.any(np.maximum(0, np.minimum(-actual[0], actual[1]))))
        self.assertFalse(np.any(np.maximum(0, np.minimum(actual[0], -actual[1]))))


if __name__ == "__main__":
    unittest.main()
