"""Known O/C fields survive unreadable wicks without invented H/L or time slots."""
import sqlite3
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import matcher


class BodyFieldTests(unittest.TestCase):

    def test_short_closed_rectangle_only_marks_uncertainty_and_keeps_real_doji(self):
        background = np.array([25., 25., 25.])
        row = (100.5, 94, 108, 30, 90, 50, 50, True)
        for kind in ('closed', 'missing_near', 'missing_far', 'wall_gap',
                     'strong_wick', 'weak_red_wick', 'weak_blue_wick',
                     'solid', 'halo', 'adjacent_frame'):
            pixels = np.full((130, 200, 3), 25, np.uint8)
            red = (255, 61, 59)
            pixels[30:50, 100:102] = pixels[56:91, 100:102] = red
            pixels[50:56, 94] = pixels[50:56, 107] = red
            pixels[50, 94:108] = pixels[55, 94:108] = red
            if kind == 'missing_near':
                pixels[50, 95:107] = 25
            elif kind == 'missing_far':
                pixels[55, 94:108] = 25
            elif kind == 'wall_gap':
                pixels[52, 94] = 25
            elif kind in ('strong_wick', 'weak_red_wick', 'weak_blue_wick'):
                pixels[51:55, 100:102] = {'strong_wick': red,
                    'weak_red_wick': (55, 25, 25), 'weak_blue_wick': (25, 25, 55)}[kind]
            elif kind == 'solid':
                pixels[51:55, 95:107] = red
            elif kind == 'halo':
                pixels[51:55, 95:107] = (25, 25, 55)
            elif kind == 'adjacent_frame':
                pixels[:] = 25
                pixels[30:91, 100:102] = red
                pixels[50, 94:108] = red
                pixels[50:56, 108] = pixels[50:56, 121] = red
                pixels[50, 108:122] = pixels[55, 108:122] = red
            masks = matcher._colour_masks(pixels)
            with self.subTest(kind=kind):
                self.assertEqual(matcher._incomplete_hollow_body(row, pixels, masks,
                                                               0, background), kind == 'closed')
                self.assertIsNone(matcher._recover_hollow_body(row, pixels, masks, 0, background))
                self.assertIsNone(matcher._recover_hollow_body(row, pixels, masks, 0,
                                                             background, body_only=True))

    def test_search_uses_real_slots_and_excludes_candidate_wicks(self):
        positions = np.array([0, 2, 3, 7, 9, 13, 18, 19])
        t = np.arange(20)
        cl = 100 + 4 * np.sin(t / 3) + t * .4
        op = cl + np.where(t % 2, -.7, .8)
        base = np.column_stack((op, np.maximum(op, cl) + 1, np.minimum(op, cl) - 1, cl))
        query = [dict(open=float(op[i]), close=float(cl[i]), high=None, low=None) for i in positions]
        altered = base.copy(); altered[:, 1] += 500; altered[:, 2] -= 50
        hidden = np.setdiff1d(t, positions); altered[hidden, 0] += 2; altered[hidden, 3] += 2
        opposite = base.copy(); opposite[:, 0] = 250 - op; opposite[:, 3] = 250 - cl
        opposite[:, 1] = opposite[:, [0, 3]].max(axis=1) + 1
        opposite[:, 2] = opposite[:, [0, 3]].min(axis=1) - 1
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / 'market.sqlite'
            with sqlite3.connect(db) as con:
                con.executescript('CREATE TABLE stocks(symbol TEXT,name TEXT,industry TEXT,subindustry TEXT,exchange TEXT);'
                                  'CREATE TABLE bars(symbol TEXT,date TEXT,open REAL,high REAL,low REAL,close REAL,volume REAL);')
                for symbol, data in [('A', base), ('B', altered), ('C', opposite)]:
                    con.execute('INSERT INTO stocks VALUES(?,?,?,?,?)', (symbol, symbol, 'I', 'S', 'SZ'))
                    con.executemany('INSERT INTO bars VALUES(?,?,?,?,?,?,?)',
                                    [(symbol, str(date(2020, 1, 1) + timedelta(days=i)), *row, 100) for i, row in enumerate(data)])
            con.close()
            result = matcher.search(db, query, body_only=True, query_positions=positions, query_length=20, min_followup_bars=0)
            hits = {r['symbol']: r for r in result['results']}
            self.assertEqual(hits['A']['score'], 100)
            self.assertEqual(hits['B']['score'], 100, 'unknown wicks/slots must have zero influence')
            self.assertLess(hits['C']['score'], 60)
            self.assertEqual(result['score_method'], 'body-shape-v11')
            self.assertEqual(result['query_positions'], positions.tolist())
            self.assertIsNone(result['query_returns'])
            self.assertTrue(all(np.isfinite(r['score']) for r in result['results']))
            self.assertEqual(hits['B']['bars'][0]['high'], altered[0, 1], 'candidate chart keeps its actual prices')
            with self.assertRaises(ValueError):
                matcher.search(db, query, body_only=True, price_basis='calibrated')
            with self.assertRaises(ValueError):
                matcher.search(db, [{**c, 'high': max(c['open'], c['close'])} for c in query], body_only=True)

    def test_hollow_body_fields_survive_unverified_wick_but_require_both_caps(self):
        background = np.array([25., 25., 25.])
        row = (100.5, 96, 106, 30, 110, 50, 50, True)
        for kind in ('painted_tip', 'missing_near_cap', 'missing_far_cap',
                     'blank_wall_gap', 'coloured_interior', 'continuing_walls'):
            pixels = np.full((145, 200, 3), 25, np.uint8)
            pixels[30:111, 100:102] = (255, 61, 59)
            pixels[50:91, 96:106] = 25
            pixels[50:91, 96] = pixels[50:91, 105] = (255, 61, 59)
            pixels[50, 96:106] = pixels[90, 96:106] = (255, 61, 59)
            if kind == 'painted_tip':
                pixels[29, 98:104] = (255, 255, 255)
            elif kind == 'missing_near_cap':
                pixels[50, 97:105] = 25
            elif kind == 'missing_far_cap':
                pixels[90, 96:106] = 25
            elif kind == 'blank_wall_gap':
                pixels[65:70, 96] = pixels[65:70, 105] = 25
            elif kind == 'coloured_interior':
                pixels[52:89, 100:102] = (55, 25, 25)
            else:
                pixels[91:106, 96] = pixels[91:106, 105] = (255, 61, 59)
            masks = matcher._colour_masks(pixels)
            with self.subTest(kind=kind):
                self.assertIsNone(matcher._recover_hollow_body(row, pixels, masks, 0, background))
                restored = matcher._recover_hollow_body(row, pixels, masks, 0,
                                                       background, body_only=True)
                if kind == 'painted_tip':
                    self.assertEqual(restored[5:7], (50, 90))
                    soft = matcher._colour_masks(pixels, antialias=True)
                    self.assertTrue(matcher._partial_endpoints_supported(
                        restored, pixels, masks, soft, 0, background, body_only=True))
                    self.assertTrue(matcher._partial_bar_supported(
                        restored, pixels, masks, soft, 0, background, body_only=True))
                else:
                    self.assertIsNone(restored)
                if kind == 'missing_near_cap':
                    self.assertIs(matcher._recover_hollow_body(
                        row, pixels, masks, 0, background, proof_only=True), True)


if __name__ == '__main__':
    unittest.main()
