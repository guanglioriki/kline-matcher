from contextlib import closing
import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np

from matcher import (_MATCH_WEIGHTS, _SHAPE_WEIGHTS, _best_window, _normalised_query,
                     _return_errors, _return_penalty, _score, _shape_distances)
from screen_patterns import (batch_calibrated_distances, batch_return_errors, batch_shape_distances,
                             batch_screening_distances, scalar_screening_distance, screening_match_features,
                             prepare_queries, return_features, run_screen, shape_features, valid_history_windows)


class BatchPatternTests(unittest.TestCase):
    def test_screening_batch_scalar_and_chunked_scores_share_the_same_rule(self):
        rng = np.random.default_rng(209)
        for n in (20, 60, 128):
            raw = []
            for i in range(8):
                close = 100 * np.exp(np.cumsum(rng.normal(0, .02, n)))
                opening = close * np.exp(rng.normal(0, .005, n))
                raw.append(np.column_stack((opening, np.maximum(opening, close) + 1,
                                            np.minimum(opening, close) - 1, close)))
            raw.extend((raw[0] * 3, np.full((n, 4), 100.)))
            raw = np.stack(raw)
            queries, windows = screening_match_features(raw[:3]), screening_match_features(raw)
            actual = batch_screening_distances(queries, windows)
            for qpart, wpart in zip(queries['parts'], windows['parts']):
                previous = batch_calibrated_distances(qpart[0], wpart[0], qpart[1], wpart[1])
                self.assertTrue(np.all(actual >= previous), 'full/tail errors cannot cancel each other')
            expected = np.array([[scalar_screening_distance(q, w) for w in raw] for q in raw[:3]])
            np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=2e-8)
            chunks = np.concatenate([batch_screening_distances(queries, screening_match_features(raw[i:i+2]))
                                     for i in range(0, len(raw), 2)], axis=1)
            np.testing.assert_allclose(actual, chunks, rtol=1e-7, atol=2e-8)
            self.assertLess(actual[0, 0], 2e-8)
            self.assertLess(actual[0, 8], 2e-8)

    def test_screening_rejects_range_disguise_and_opposite_tail_without_future_prices(self):
        t = np.arange(60)
        close = 100 + .6 * t + 2 * np.sin(t / 3)
        opening = close + .2 * (-1.) ** t
        query = np.column_stack((opening, np.maximum(opening, close) + .4,
                                 np.minimum(opening, close) - .4, close))
        weak = 100 + (query - 100) * .2  # Identical normalized path, 1/5 movement.
        reverse_tail = query.copy(); reverse_tail[-20:] = query[-20:][::-1]
        full = batch_calibrated_distances(shape_features(_normalised_query(query)[None]),
                                          shape_features(_normalised_query(weak)[None]),
                                          return_features(query.T[None]), return_features(weak.T[None]))[0, 0]
        self.assertGreater(scalar_screening_distance(query, weak), full + .3)
        self.assertGreater(scalar_screening_distance(query, weak), .7)
        self.assertGreater(scalar_screening_distance(query, reverse_tail), .9)
        # Screening callers slice the complete matching window before feature
        # extraction; mutate all later prices and the score remains identical.
        history = np.concatenate((query, np.tile([100., 101., 99., 100.], (20, 1))))
        before = scalar_screening_distance(query, history[:60])
        history[60:] = np.tile([100., 100000., .001, 100.], (20, 1))
        self.assertEqual(scalar_screening_distance(query, history[:60]), before)
        self.assertLess(before, 2e-8)
        for invalid in (query[None, :19], query[None, :, :3], np.full((1,60,4), np.nan),
                        np.zeros((1,60,4))):
            with self.assertRaises(ValueError):screening_match_features(invalid)

    def test_screening_profiles_keep_close_contour_observable_after_amplitude_matching(self):
        t = np.arange(60)
        close = 100 + .3 * t + 2 * np.sin(t / 3)
        def bars(c):return np.column_stack((c - .2, c + .4, c - .5, c))
        query = bars(close)
        near = bars(close + .05 * np.sin(t))
        unlike = close.copy(); unlike[10:40] = unlike[10:40][::-1]
        weak_contour = bars(unlike)
        raw = np.stack((query, query * 3, near, weak_contour, np.full((60,4),100.)))
        features = screening_match_features(raw)
        actual = batch_screening_distances(features, features)
        self.assertLess(actual[0,1],2e-8)
        self.assertLess(actual[0,2],actual[0,3])
        self.assertEqual(actual[4,4],0.)
        # Two nonflat/flat profile errors plus one amplitude error.
        self.assertEqual(actual[0,4],np.sqrt(3))
        self.assertEqual(actual[4,0],np.sqrt(3))
        profile_errors=[]
        for width in (60,20):
            a,b=close[-width:],unlike[-width:]
            expected=np.sqrt(max(0.,2-2*np.corrcoef(a,b)[0,1]))
            profile_errors.append(expected)
            self.assertGreaterEqual(actual[0,3]+1e-12,expected)
        self.assertGreaterEqual(actual[0,3]+1e-12,np.hypot(*profile_errors),
                                'both contour errors accumulate; one cannot hide the other')
        # A small but repeated contour mismatch in both segments accumulates
        # geometrically, even though neither segment alone has a large error.
        perturbed = bars(close + .7*np.sin(t/2))
        errors=[np.sqrt(max(0.,2-2*np.corrcoef(close[-n:],perturbed[-n:,3])[0,1])) for n in (60,20)]
        joint=np.hypot(*errors)
        self.assertGreater(joint,max(errors))
        self.assertGreaterEqual(scalar_screening_distance(query,perturbed)+1e-12,joint)
        # Good contour cannot conceal a much smaller movement; small contour
        # errors also remain visible when amplitude mismatch is already large.
        weak = 100 + (query-100)*.25 + (.7*np.sin(t/2))[:,None]
        qf,wf=screening_match_features(query[None]),screening_match_features(weak[None])
        qmag,wmag=qf['magnitude'][0],wf['magnitude'][0]
        amplitude=np.minimum(1.,abs(qmag-wmag)/np.maximum(np.maximum(abs(qmag),abs(wmag)),.03)).max()
        contour=np.hypot(*[np.sqrt(max(0.,2-2*np.corrcoef(query[-n:,3],weak[-n:,3])[0,1])) for n in (60,20)])
        combined=scalar_screening_distance(query,weak)
        self.assertGreaterEqual(combined+1e-12,np.hypot(amplitude,contour))
        self.assertGreater(combined,max(amplitude,contour)+.01)

    def test_screening_keeps_weak_raw_distances_distinct_for_winner_pruning(self):
        close = np.linspace(100,120,60)
        query = np.column_stack((close-.2,close+.4,close-.5,close))
        weak = np.stack((np.full((60,4),100.), query[::-1]))
        distances = batch_screening_distances(screening_match_features(query[None]),
                                              screening_match_features(weak))[0]
        self.assertGreater(distances[1],distances[0])
        self.assertGreater(distances[0],1.)
        self.assertEqual([_score(d) for d in distances],[0.,0.])
        # Display clipping keeps its existing0..100 behavior while the raw
        # distances still distinguish weak candidates for exact pruning.
        for d in (*distances,.0,.1,.7,.999,1.):self.assertEqual(_score(d),_score(min(1.,d)))

    def test_local_fourth_power_batch_preserves_identical_and_nearly_identical_vectors(self):
        n = 32
        t = np.arange(n)
        close = 100 + np.random.default_rng(4).normal(size=n).cumsum()
        opening = close + .1
        query = np.column_stack((opening, np.maximum(opening, close) + .2,
                                  np.minimum(opening, close) - .2, close))
        values = [query] + [query + (amount * np.sin(t * 1.7))[:, None]
                            for amount in (1e-14, 1e-12, 1e-10, 1e-8, 1e-6)]
        norms = np.stack([_normalised_query(item) for item in values])
        actual = batch_shape_distances(shape_features(norms[:1]), shape_features(norms),
                                        return_components=True)[4, 0]
        expected = _shape_distances(norms[0], norms)[4]
        self.assertEqual(actual[0], 0.)
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=2e-12)

    def test_flat_close_batch_matches_scalar_across_tiny_and_material_motion(self):
        n = 64
        t = np.arange(n)
        query = np.tile([100., 105., 95., 100.], (n, 1))
        query[:, 0] = 100 + np.where(t % 2 == 0, -1., 1.)
        values = [query] + [query + (amount * np.sin(t * 1.7))[:, None]
                            for amount in (1e-8, .001, .01, .1, 1., 5.)]
        norms = np.stack([_normalised_query(item) for item in values])
        actual = batch_shape_distances(shape_features(norms, query_tolerance=1/150), shape_features(norms),
                                       return_components=True)
        expected = np.stack([_shape_distances(item, norms, query_tolerance=1/150) for item in norms], axis=1)
        np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=2e-8)
        total = batch_shape_distances(shape_features(norms, query_tolerance=1/150), shape_features(norms))
        self.assertLess(total[0, 3], .002)
        self.assertGreater(total[0, -1], total[0, 3] + .2)

    def test_local_energy_long_pattern_batch_matches_scalar_and_keeps_dip(self):
        for n in (256, 512):
            t = np.arange(n)
            trend = 100 + 20 * t / (n - 1)
            close = trend - 4 * np.maximum(0, 1 - abs(t - n // 2) / 3)
            def bars(cl):
                op = cl - np.where(t % 3 == 0, .2, -.15)
                return np.column_stack((op, np.maximum(op, cl) + .2,
                                        np.minimum(op, cl) - .2, cl))
            query = bars(close)
            raw = [query, query + (.3 * (-1.) ** t)[:, None], bars(trend),
                   query * 2 + 37, np.full_like(query, 100)]
            norms = np.stack([_normalised_query(item) for item in raw])
            actual = batch_shape_distances(shape_features(norms), shape_features(norms),
                                           return_components=True)
            expected = np.stack([_shape_distances(item, norms) for item in norms], axis=1)
            np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=2e-8)
            totals = batch_shape_distances(shape_features(norms), shape_features(norms))
            self.assertLess(totals[0, 1], totals[0, 2])
            self.assertEqual(totals[0, 3], 0.)

    def test_every_metric_matches_original_including_doji_flat_and_reversal(self):
        rng = np.random.default_rng(123)
        for n in (8, 60):
            patterns, raw_patterns = [], []
            for i in range(9):
                close = 100 + np.cumsum(rng.normal(size=n))
                op = close - rng.normal(scale=.5, size=n)
                values = np.column_stack((op, np.maximum(op, close) + rng.uniform(.1, 1, n),
                                          np.minimum(op, close) - rng.uniform(.1, 1, n), close))
                if i == 0:
                    values[:] = 100
                if i == 1:
                    values[:, 0] = values[:, 3]  # all doji
                if i == 2:
                    values = values[::-1]
                if i == 3:
                    values[n // 3:2 * n // 3] = values[n // 3]  # plateau
                raw_patterns.append(values)
                patterns.append(_normalised_query(values))
            norms = np.stack(patterns)
            q, w = norms[:4], norms
            actual = batch_shape_distances(shape_features(q), shape_features(w), return_components=True)
            expected = np.stack([_shape_distances(query, w) for query in q], axis=1)
            np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=2e-8)
            totals = batch_shape_distances(shape_features(q), shape_features(w))
            np.testing.assert_allclose(totals, np.einsum("i,iqw->qw", _SHAPE_WEIGHTS, expected), atol=2e-8)
            raw = np.stack(raw_patterns)
            qreturns, wreturns = return_features(raw[:4].transpose(0, 2, 1)), return_features(raw.transpose(0, 2, 1))
            returns = np.stack([_return_errors(query, raw.transpose(0, 2, 1)) for query in raw[:4]], axis=1)
            np.testing.assert_allclose(batch_return_errors(qreturns, wreturns), returns, rtol=1e-7, atol=2e-8)
            weights = _MATCH_WEIGHTS["visual"]
            expected_calibrated = (weights["shape"] * totals + weights["daily_return"] * _return_penalty(returns[0])
                                   + weights["body_return"] * _return_penalty(returns[1]))
            actual_calibrated = batch_calibrated_distances(shape_features(q), shape_features(w), qreturns, wreturns)
            np.testing.assert_allclose(actual_calibrated, expected_calibrated, rtol=1e-7, atol=2e-8)

    def test_same_shape_with_different_raw_returns_uses_original_calibrated_score(self):
        t = np.arange(60)
        close = 100 + .4 * t + .3 * np.sin(t)
        query = np.column_stack((close - .3, close + .6, close - .7, close))
        raw = np.stack((query + 100, query * 3, query))
        norms = np.stack([_normalised_query(values) for values in raw])
        actual = batch_calibrated_distances(shape_features(norms[-1:]), shape_features(norms),
                                            return_features(raw[-1:].transpose(0, 2, 1)),
                                            return_features(raw.transpose(0, 2, 1)))[0]
        expected = [_best_window(norms[-1], values, query_prices=query)[0] for values in raw]
        np.testing.assert_allclose(actual, expected, atol=2e-8)
        self.assertGreater(actual[0], .001)
        self.assertLess(actual[1], 2e-8)
        self.assertLess(actual[2], 2e-8)

    def test_gaps_invalid_prices_and_followup_are_excluded_but_jumps_only_counted(self):
        prices = np.ones((150, 4)) * 100
        dates = np.arange(np.datetime64("2020-01-01"), np.datetime64("2020-01-01") + np.timedelta64(150, "D"))
        valid, counts = valid_history_windows(prices, dates, 60)
        self.assertEqual(len(valid), 71)
        self.assertTrue(valid.all())
        dates[80:] += np.timedelta64(32, "D")
        valid, counts = valid_history_windows(prices, dates, 60)
        self.assertFalse(valid[1:].any())
        self.assertTrue(valid[0])
        self.assertEqual(counts["date_gap"], 70)
        dates[80:] -= np.timedelta64(32, "D")
        prices[80:] *= .5  # price discontinuity lies in observation period
        valid, counts = valid_history_windows(prices, dates, 60)
        self.assertTrue(valid.all())
        self.assertEqual(counts["large_jump"], 70)
        prices[:] = 100
        prices[20, 1] = 90
        valid, counts = valid_history_windows(prices, dates, 60)
        self.assertFalse(valid[:21].any())
        self.assertTrue(valid[21:].all())

    def test_market_session_gap_is_not_mistaken_for_twenty_trading_days(self):
        calendar = np.arange(np.datetime64("2020-01-01"), np.datetime64("2020-01-01") + np.timedelta64(151, "D"))
        dates = np.delete(calendar, 80)
        prices = np.ones((150, 4)) * 100
        valid, counts = valid_history_windows(prices, dates, 60, calendar=calendar)
        self.assertTrue(valid[0])
        self.assertFalse(valid[1:].any())
        self.assertEqual(counts["missing_session"], 70)

    def test_non_trading_volume_excludes_the_entire_eighty_bar_window(self):
        prices = np.ones((150, 4)) * 100
        dates = np.arange(np.datetime64("2020-01-01"), np.datetime64("2020-01-01") + np.timedelta64(150, "D"))
        volumes = np.ones(150)
        valid, counts = valid_history_windows(prices, dates, 60, volumes=volumes)
        self.assertTrue(valid.all())
        self.assertEqual(counts["invalid_volume"], 0)
        for bad_volume in (0., -1., np.nan, np.inf):
            volumes[80] = bad_volume  # In +20 follow-up for starts 1..20, pattern for starts 21..70.
            valid, counts = valid_history_windows(prices, dates, 60, volumes=volumes)
            self.assertTrue(valid[0])
            self.assertFalse(valid[1:].any())
            self.assertEqual(counts["invalid_volume"], 70)
            self.assertEqual(counts["invalid"], 70)

    def test_provider_ma_authority_preserves_display_and_raw_ma_comparison(self):
        calendar = np.busday_offset("2026-07-01", np.arange(60)).astype("datetime64[D]")
        with closing(sqlite3.connect(":memory:")) as conn, conn:
            conn.execute("CREATE TABLE bars(symbol TEXT,date TEXT,open REAL,high REAL,low REAL,close REAL,volume REAL DEFAULT 1)")
            prices = np.column_stack([100 - np.arange(60)] * 4)  # raw MA order is descending
            conn.executemany("INSERT INTO bars(symbol,date,open,high,low,close) VALUES (?,?,?,?,?,?)",
                             [("000001", str(day), *map(float, price)) for day, price in zip(calendar, prices)])
            source = {"symbol": "000001", "ma5": 10., "ma10": 10., "ma20": 9., "ma60": 8., "ma_screen_passed": True}
            queries, rejected = prepare_queries(conn, [source], str(calendar[-1]), 60, calendar)
            self.assertFalse(rejected)
            self.assertEqual(queries[0]["ma5"], 10.)
            self.assertEqual(queries[0]["ma10"], 10.)
            self.assertEqual(queries[0]["eastmoney_ma5"], source["ma5"])
            self.assertEqual(queries[0]["local_raw_ma5"], float(prices[-5:, 3].mean()))
            self.assertFalse(queries[0]["local_raw_ma_order_passed"])
            for flag in (False, None):
                custom = {"symbol": "000001"}
                if flag is not None:
                    custom["ma_screen_passed"] = flag
                queries, rejected = prepare_queries(conn, [custom], str(calendar[-1]), 60, calendar)
                self.assertFalse(queries)
                self.assertEqual(rejected[0]["reason"], "local_ma_order_not_confirmed")

    def test_current_missing_sessions_need_exact_confirmed_suspensions_and_real_bars(self):
        calendar = np.busday_offset("2026-07-01", np.arange(66)).astype("datetime64[D]")
        dates = np.delete(calendar, [30, 45])
        missing = [str(calendar[30]), str(calendar[45])]
        with closing(sqlite3.connect(":memory:")) as conn, conn:
            conn.execute("CREATE TABLE bars(symbol TEXT,date TEXT,open REAL,high REAL,low REAL,close REAL,volume REAL DEFAULT 1)")
            conn.executemany("INSERT INTO bars(symbol,date,open,high,low,close) VALUES (?,?,?,?,?,?)", [("000001", str(day), 100., 100., 100., 100.) for day in dates])
            source = {"symbol": "000001", "ma_screen_passed": True}
            for allow in (None, {"000001": missing[:1]}, {"000002": missing}):
                queries, rejected = prepare_queries(conn, [source], str(calendar[-1]), 60, calendar, allow)
                self.assertFalse(queries)
                self.assertEqual(rejected[0]["reason"], "missing_market_session")
            queries, rejected = prepare_queries(conn, [source], str(calendar[-1]), 60, calendar, {"000001": missing})
            self.assertFalse(rejected)
            self.assertEqual(queries[0]["missing_market_sessions"], missing)
            self.assertEqual(queries[0]["confirmed_suspended_sessions"], missing)
            self.assertEqual(queries[0]["unconfirmed_missing_sessions"], [])
            self.assertEqual(queries[0]["latest_bar_date"], str(calendar[65]))
            self.assertEqual(queries[0]["prices"].shape, (60, 4))
            self.assertEqual(queries[0]["real_bar_count"], 60)
            self.assertEqual(queries[0]["target_market_session_count"], 62)
            # A non-market date remains invalid even if it is on a supplied allowlist.
            conn.execute("UPDATE bars SET date='2026-07-18' WHERE date=?", (str(calendar[30 - 1]),))
            queries, rejected = prepare_queries(conn, [source], str(calendar[-1]), 60, calendar,
                                                {"000001": [*missing, "2026-07-18", str(calendar[29])]})
            self.assertFalse(queries)
            self.assertEqual(rejected[0]["reason"], "non_market_session_bar")

    def test_exact_nearest_is_selected_before_followup_filter(self):
        t = np.arange(60)
        close = 100 + .4 * t + .3 * np.sin(t)
        op = close - np.where(t % 3 == 0, -.5, .8)
        query = np.column_stack((op, np.maximum(op, close) + .6, np.minimum(op, close) - .7, close))
        old_dates = np.busday_offset("2020-01-01", np.arange(80)).astype("datetime64[D]")
        current_dates = np.busday_offset("2026-07-01", np.arange(60)).astype("datetime64[D]")
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "market.sqlite"
            with closing(sqlite3.connect(db)) as conn, conn:
                conn.executescript("CREATE TABLE stocks(symbol TEXT PRIMARY KEY,name TEXT);"
                                   "CREATE TABLE bars(symbol TEXT,date TEXT,open REAL,high REAL,low REAL,close REAL,volume REAL DEFAULT 1,PRIMARY KEY(symbol,date));")
                for symbol, future in (("000001", .1), ("000002", -.2), ("999999", None)):
                    conn.execute("INSERT INTO stocks VALUES (?,?)", (symbol, symbol))
                    if future is None:
                        # Source-stock history is equally similar but excluded.
                        cl = np.ones(20) * query[-1, 3]
                        prices = np.vstack((query, np.column_stack((cl, cl + .5, cl - .5, cl)), query))
                        dates = np.concatenate((old_dates, current_dates))
                    else:
                        # Same normalized shape; the offset changes raw returns.
                        pattern = query + (100 if symbol == "000001" else 0)
                        cl = pattern[-1, 3] * (1 + future * (np.arange(20) + 1) / 20)
                        followup = np.column_stack((cl, cl + .5, cl - .5, cl))
                        prices, dates = np.vstack((pattern, followup)), old_dates
                    conn.executemany("INSERT INTO bars(symbol,date,open,high,low,close) VALUES (?,?,?,?,?,?)",
                                     [(symbol, str(day), *price) for day, price in zip(dates, prices)])
            result = run_screen(db, [{"symbol": "999999", "name": "source"}], str(current_dates[-1]), chunk_size=7)
            self.assertEqual(result["score_method"], "ohlc-shape-returns-v7")
            self.assertEqual(result["score_weights"], _MATCH_WEIGHTS["visual"])
            self.assertEqual(result["price_basis"], "calibrated")
            self.assertFalse(result["large_jump_filter_enabled"])
            self.assertEqual(result["history_volume_rule"], "positive_finite_volume")
            self.assertEqual(result["audit"]["invalid_volume_windows"], 0)
            self.assertEqual(result["measurable_candidates"], 1)
            self.assertEqual(result["rows"][0]["matches"][0]["symbol"], "000002")
            self.assertEqual(result["rows"][0]["matches"][1]["symbol"], "000001")
            self.assertEqual(len(result["rows"][0]["matches"]), 2)
            self.assertEqual(result["rows"][0]["matches"][0]["score"], 100.)
            self.assertLess(result["rows"][0]["matches"][1]["score"], 100.)
            self.assertAlmostEqual(result["rows"][0]["matches"][0]["future_20_pct"], -20)
            self.assertFalse(result["rows"][0]["retained"])
            self.assertEqual(result["audit"]["processed_stocks"], 3)
            self.assertEqual(result["audit"]["pairwise_scored_windows"], 2)


    def test_multipeak_batch_components_and_rank_match_scalar(self):
        for n in (65, 129):
            t, step = np.arange(n), (n - 1) // 4
            raw = []
            for depth in (1.5, 3., 5.):
                close = np.interp(t, [0, step, 2 * step, 3 * step, n - 1],
                                  [100, 110, 110 - depth, 110, 100])
                bump = .15 * np.maximum(0, 1 - abs(t - step) / (step / 2))
                erased = np.interp(t, [0, step, 3 * step, n - 1], [100, 110, 110, 100])
                for sign in (1, -1):
                    for value in (close, close + bump, erased):
                        cl = 110 + sign * (value - 110)
                        op = cl - np.where(t % 2 == 0, .15, -.12)
                        raw.append(np.column_stack((op, np.maximum(op, cl) + .2,
                                                    np.minimum(op, cl) - .2, cl)))
            norms = np.stack([_normalised_query(value) for value in raw])
            features = shape_features(norms)
            actual = batch_shape_distances(features, features, return_components=True)
            expected = np.stack([_shape_distances(query, norms) for query in norms], axis=1)
            np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=2e-8)
            total = batch_shape_distances(features, features)
            np.testing.assert_allclose(total, np.einsum("i,iqw->qw", _SHAPE_WEIGHTS, expected), atol=2e-8)
            for i in range(0, len(raw), 3):
                self.assertLess(total[i, i + 1], total[i, i + 2])

    def test_multipeak_batch_database_winner_and_twenty_bar_gate(self):
        t = np.arange(65)

        def bars(close):
            op = close - np.where(t % 2 == 0, .15, -.12)
            return np.column_stack((op, np.maximum(op, close) + .2,
                                    np.minimum(op, close) - .2, close))

        close = np.interp(t, [0, 16, 32, 48, 64], [100, 110, 107, 110, 100])
        query = bars(close)
        positive = bars(close + .15 * np.maximum(0, 1 - abs(t - 16) / 8))
        negative = bars(np.interp(t, [0, 16, 48, 64], [100, 110, 110, 100]))
        old_dates = np.busday_offset("2020-01-01", np.arange(85))
        current_dates = np.busday_offset("2026-01-01", t)
        with tempfile.TemporaryDirectory() as folder:
            db_path = Path(folder) / "market.sqlite"
            with sqlite3.connect(db_path) as db:
                db.executescript("CREATE TABLE stocks(symbol TEXT PRIMARY KEY,name TEXT);"
                                 "CREATE TABLE bars(symbol TEXT,date TEXT,open REAL,high REAL,low REAL,close REAL,volume REAL);")
                for symbol, pattern, horizon in (("000001", negative, 20), ("000002", positive, 20),
                                                 ("000003", query, 19), ("999999", query, 0)):
                    db.execute("INSERT INTO stocks VALUES(?,?)", (symbol, symbol))
                    prices = np.vstack((pattern, np.tile(pattern[-1], (horizon, 1))))
                    dates = current_dates if symbol == "999999" else old_dates[:len(prices)]
                    db.executemany("INSERT INTO bars VALUES(?,?,?,?,?,?,?)",
                                     [(symbol, str(day), *map(float, row), 1.) for day, row in zip(dates, prices)])
            db.close()
            for chunk in (1, 7, 2048):
                result = run_screen(db_path, [{"symbol": "999999", "ma_screen_passed": True}],
                                    str(current_dates[-1]), length=65, chunk_size=chunk)
                matches = result["rows"][0]["matches"]
                self.assertEqual([hit["symbol"] for hit in matches], ["000002", "000001"])
                self.assertGreater(matches[0]["score"], matches[1]["score"])
                self.assertEqual(result["audit"]["pairwise_scored_windows"], 2)


if __name__ == "__main__":
    unittest.main()
