"""Typed image evidence may retrieve shapes without inventing query OHLC."""
import copy
import io
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import server
from matcher import image_ink_evidence, search, search_pixel_evidence


class ImageEvidenceTests(unittest.TestCase):
    def tearDown(self):
        server._ANALYSES.clear()

    def test_forward_ink_fixes_long_wick_reversal_without_filling_gaps(self):
        import matcher
        fixtures=server.ROOT/'tests/fixtures/kline'
        controls=json.loads((fixtures/'long-upper-wick-controls.json').read_text())
        source=np.asarray(controls['source_ohlc'],float)
        rival=np.asarray(controls['decoy_ohlc'],float)
        # These frozen geometric controls are not market data or query OHLC.
        raw=(fixtures/'long-upper-wick-native.png').read_bytes()
        for missing in (False,True):
            with self.subTest(missing=missing),tempfile.TemporaryDirectory() as temp:
                sample=raw
                if missing:
                    rgb=np.array(Image.open(io.BytesIO(raw)).convert('RGB'))
                    rgb[:,240:288]=25
                    output=io.BytesIO();Image.fromarray(rgb).save(output,'PNG');sample=output.getvalue()
                layout={}
                measured=matcher.extract_candles(sample,allow_partial=True,grid_provenance=layout)
                evidence=image_ink_evidence(sample,[0,0,767,399],layout)
                self.assertEqual(len(measured['candles']),64)
                self.assertEqual(len(evidence['positions']),60 if missing else 64)
                db=Path(temp)/'controls.sqlite'
                with sqlite3.connect(db) as con:
                    con.executescript('CREATE TABLE stocks(symbol TEXT,name TEXT,industry TEXT,subindustry TEXT,exchange TEXT);CREATE TABLE bars(symbol TEXT,date TEXT,open REAL,high REAL,low REAL,close REAL,volume REAL);')
                    for symbol,values in (('SOURCE',source),('RIVAL',rival)):
                        con.execute('INSERT INTO stocks VALUES (?,?,?,?,?)',(symbol,'offline '+symbol,'I','S','SZ'))
                        history=np.vstack((values,np.tile(values[-1],(20,1))))
                        dates=np.datetime64('2020-01-01')+np.arange(len(history)).astype('timedelta64[D]')
                        con.executemany('INSERT INTO bars VALUES (?,?,?,?,?,?,?)',
                            [(symbol,str(day),*row,1000.) for day,row in zip(dates,history.tolist())])
                con.close()
                result=search_pixel_evidence(db,evidence,top_k=2)
                self.assertEqual(result['results'][0]['symbol'],'SOURCE')
                self.assertEqual(result['score_method'],'ink-forward-w2-reference-v1')
                self.assertEqual(result['score_unit'],'reference_index')
                self.assertEqual(result['searched_windows'],2)
                self.assertEqual(result['query_length'],64)
                self.assertEqual(result['query_positions'],evidence['positions'])
                self.assertEqual(result['verified_query_bars'],0)
                self.assertIsNone(result['query_returns'])
                self.assertIsNone(result['query_range_change_pct'])
                excluded=search_pixel_evidence(db,evidence,source_symbol='SOURCE')
                self.assertEqual([r['symbol'] for r in excluded['results']],['RIVAL'])
                legacy=copy.deepcopy(evidence);legacy.pop('forward_statistics')
                coefficient=search_pixel_evidence(db,legacy)
                self.assertEqual(coefficient['score_method'],'ink-forward-centroid-correlation-v1')
                self.assertEqual(coefficient['results'][0]['symbol'],'SOURCE')
                legacy.pop('forward_render_config')
                self.assertEqual(search_pixel_evidence(db,legacy)['results'][0]['symbol'],'RIVAL')
                if missing:
                    changed=source.copy();changed[20:24]=[1e6,1.1e6,.9e6,1.01e6]
                    for style in ('FF','HF','FH','HH'):
                        self.assertEqual(matcher.grid_forward_pixel_correlation(evidence,source,style),
                                         matcher.grid_forward_pixel_correlation(evidence,changed,style))

    def test_cross_slot_horizontal_ink_is_removed_without_losing_short_wide_bodies(self):
        import matcher
        raw = (server.ROOT / 'tests/fixtures/kline/wide-short-partial.png').read_bytes()
        layout = {}
        measured = matcher.extract_candles(raw, allow_partial=True, grid_provenance=layout)
        self.assertEqual(sum(c is not None for c in measured['candles']), 8)
        self.assertEqual(len(measured['candles']), 20)
        rgb = np.array(Image.open(io.BytesIO(raw)).convert('RGB'))
        height, width = rgb.shape[:2]
        bounds = [0, 0, width - 1, height - 1]
        clean = image_ink_evidence(raw, bounds, layout)
        # Every original short body and asymmetric wick must remain: a global
        # V>H mask deletes body mass and reverses this drawing's shape ranking.
        mask = np.stack(matcher._colour_masks(rgb)).any(0)
        self.assertEqual(sum(s['pixel_count'] for s in clean['slot_statistics'] if s),
                         int(mask.sum()))
        rgb[178:183, :] = (250, 48, 48)
        buffer = io.BytesIO()
        Image.fromarray(rgb).save(buffer, format='PNG')
        contaminated = image_ink_evidence(buffer.getvalue(), bounds, layout)
        for field in ('query_length', 'positions', 'y_px', 'slot_statistics'):
            self.assertEqual(contaminated[field], clean[field], field)
        self.assertEqual(contaminated['image_proof']['grid_provenance'], layout)
        # A frozen-layout statistic with only seven retained real cells must
        # keep the old raw reference rather than silently lowering its floor.
        rgb[:, 220:] = 25
        rgb[178:183, :] = (250, 48, 48)
        buffer = io.BytesIO()
        Image.fromarray(rgb).save(buffer, format='PNG')
        fallback = image_ink_evidence(buffer.getvalue(), bounds, layout)
        self.assertEqual(len(fallback['positions']), 20)
        self.assertIn('actual strict palette ink', fallback['mask_basis'])
        # Without an explicit known-grid width the unknown-X helper keeps its
        # original vertical-only rule.
        expected = matcher._vertical_profile_mask(mask)
        self.assertLess(int(expected.sum()), int(mask.sum()))
        self.assertTrue(np.array_equal(expected, matcher._vertical_profile_mask(mask, None)))

    def test_scoped_ink_and_missing_slots_share_source_and_future_gates(self):
        n, width, height = 12, 140, 120
        y = np.array([90, 82, 88, 75, 80, 60, 66, 70, 55, 62, 45, 50])
        image = Image.new('RGB', (width, height), '#191919'); draw = ImageDraw.Draw(image)
        for i, cy in enumerate(y):
            if i != 5:
                draw.rectangle((10 + 10*i, int(cy) - 3, 14 + 10*i, int(cy) + 3), fill='#ff3232')
        draw.rectangle((0, 112, width - 1, height - 1), fill='#ff3232')  # Excluded lower panel.
        output = io.BytesIO(); image.save(output, 'PNG')
        layout = {'kind': 'supported_candle_layout_v1', 'image_size_px': [width, height],
                  'length': n, 'origin_px': 12., 'step_px': 10., 'x_offset_px': 0,
                  'fit_anchor_slots': [i for i in range(n) if i != 5]}
        evidence = image_ink_evidence(output.getvalue(), [0, 0, width - 1, 105], layout)
        self.assertEqual(evidence['query_length'], n)
        self.assertEqual(evidence['positions'], [i for i in range(n) if i != 5])
        self.assertIsNone(evidence['slot_statistics'][5])
        self.assertTrue(all(row[0] <= 105 for slot in evidence['slot_statistics'] if slot
                            for row in slot['row_counts']))
        layout['fit_anchor_slots'].clear()
        self.assertEqual(evidence['image_proof']['grid_provenance']['fit_anchor_slots'], evidence['positions'])
        dates = np.arange(np.datetime64('2025-01-01'), np.datetime64('2025-02-02'))
        mid = np.r_[150 - y, np.linspace(100, 110, 20)]
        bars = np.column_stack((mid - .2, mid + .7, mid - .7, mid + .2))
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / 'market.sqlite'
            with sqlite3.connect(db) as con:
                con.execute('CREATE TABLE stocks(symbol TEXT,name TEXT,industry TEXT,subindustry TEXT,exchange TEXT)')
                con.execute('CREATE TABLE bars(symbol TEXT,date TEXT,open REAL,high REAL,low REAL,close REAL,volume REAL)')
                for symbol, count in (('SOURCE', 32), ('MATCH', 32), ('RECENT', 12)):
                    con.execute('INSERT INTO stocks VALUES(?,?,?,?,?)', (symbol, symbol, 'A', 'A1', 'TEST'))
                    con.executemany('INSERT INTO bars VALUES(?,?,?,?,?,?,?)',
                                    [(symbol, str(date), *map(float, row), 1.)
                                     for date, row in zip(dates[:count], bars[:count])])
            result = search_pixel_evidence(db, evidence, source_symbol='SOURCE')
            self.assertEqual([hit['symbol'] for hit in result['results']], ['MATCH'])
            self.assertEqual(result['results'][0]['followup_horizon'], 20)
            self.assertEqual(result['results'][0]['end_of_followup_date'], '2025-02-01')
            self.assertEqual(result['verified_query_bars'], 0)
            self.assertNotIn('score', result['results'][0])
            distance = result['results'][0]['distance']
            with sqlite3.connect(db) as con:
                con.execute('UPDATE bars SET open=1e6,high=1.1e6,low=.9e6,close=.99e6 WHERE symbol=? AND date=?',
                            ('MATCH', str(dates[5])))
            self.assertEqual(search_pixel_evidence(db, evidence, source_symbol='SOURCE')['results'][0]['distance'], distance)
            with sqlite3.connect(db) as con:
                con.execute('UPDATE bars SET open=open+15,high=high+15,low=low+15,close=close+15 WHERE symbol=? AND date=?',
                            ('MATCH', str(dates[3])))
            self.assertGreater(search_pixel_evidence(db, evidence, source_symbol='SOURCE')['results'][0]['distance'], distance)
            with self.assertRaises(ValueError):
                search(db, [dict(zip(('open', 'high', 'low', 'close'), row)) for row in bars[:7]])


if __name__ == '__main__':
    unittest.main()
