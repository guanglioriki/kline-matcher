"""Unknown-count image references retain actual pixels and real DB context."""
import io
import json
import math
import copy
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

import matcher


class ImageXProfileTests(unittest.TestCase):
    def test_direction_floor_respects_turns_gaps_and_near_flat_ink(self):
        # Synthetic feature controls isolate the new formula. Real PNG/JPEG
        # renderer controls are separately recorded in turn-shape-audit.
        fixtures = Path(__file__).parent / 'tests/fixtures/kline'
        base = matcher.image_x_profile((fixtures/'long-upper-wick-native.png').read_bytes(), [0,0,768,400])
        def compare(qy, cy, ids=None, within=4.):
            ids = list(range(32)) if ids is None else ids
            query = copy.deepcopy(base)
            for key in ('neutral_cap_geometry','forward_statistics','observed_y_extents_px','boundary_clip'):
                query.pop(key, None)
            query.update(observed_bins=ids, x_fraction=[(i+.5)/32 for i in ids],
                         x_px=[(i+.5)*24 for i in ids], y_px=list(map(float,qy)),
                         pixel_counts=[80]*len(ids), observed_y_variance_px2=[within]*len(ids),
                         recall_y_range_px=[0,400])
            candidate = dict(observed_bins=ids, y_px=list(map(float,cy)), pixel_counts=[80]*len(ids),
                             observed_y_variance_px2=[within]*len(ids), render_palette_assumption='test_feature_control')
            unchanged = copy.deepcopy(query)
            with patch.object(matcher, '_forward_image_profile', return_value=candidate):
                result = matcher.forward_image_profile_loss(query, np.tile([100,110,90,101],(64,1)), 'FF')
            self.assertEqual(query, unchanged)
            self.assertIsNone(query['query_candle_count']); self.assertIsNone(query['query_ohlc'])
            return result
        x = np.linspace(0,1,32)
        w = 100+150*np.interp(x,[0,.25,.5,.75,1],[1,0,.7,0,1])
        u = 100+150*np.interp(x,[0,.25,.5,.75,1],[1,.4,0,.4,1])
        self.assertAlmostEqual(compare(w,w)['distance'],0)
        different = compare(w,u); direction = different['direction_comparison']
        self.assertTrue(direction['floor_applied'])
        self.assertGreater(different['distance'], direction['base_distance'])
        self.assertGreater(compare(w,350-w)['distance'],.9)
        # Gap offsets cannot supply an edge; only four within-run pairs exist.
        gap = compare([100,110,150,160,200,210,250,260],
                      [250,260,200,210,150,160,100,110], [0,1,4,5,8,9,12,13])['direction_comparison']
        self.assertEqual(gap['adjacent_pair_count'],4); self.assertAlmostEqual(gap['distance'],0)
        for q,c,ids in [([100,100,150,150,200,200,250,250],[110,110,160,160,210,210,260,260],[0,1,4,5,8,9,12,13]),
                        (list(range(100,108)),list(range(110,118)),[0,1,4,6,8,10,12,14])]:
            result = compare(q,c,ids); diagnostic=result['direction_comparison']
            self.assertEqual(diagnostic['status'],'undefined'); self.assertIsNone(diagnostic['distance'])
            self.assertEqual(result['distance'],diagnostic['base_distance'])
        i=np.arange(32); jitter=compare(100+.1*i+.2*(-1.)**i,100+.1*i-.2*(-1.)**i,within=10000.)
        self.assertGreater(jitter['direction_comparison']['raw_distance'],.9)
        self.assertEqual(jitter['distance'],jitter['direction_comparison']['base_distance'])

    def test_zero_height_bodies_do_not_create_hollow_side_pixels(self):
        fixtures = Path(__file__).parent / 'tests/fixtures/kline'
        profile = matcher.image_x_profile((fixtures/'long-upper-wick-gray.png').read_bytes(),[0,0,768,400])
        points = np.repeat(np.linspace(50.,100.,64)[:,None],4,axis=1)
        # All four themes must draw the same genuine one-row body. V>H
        # correctly retains no ink from point-only records, so no comparison
        # to the query's long wicks can be produced.
        for style in ('FF','HF','FH','HH'):
            self.assertEqual(matcher._forward_image_profile(profile,points,style)['observed_bins'],[])
            self.assertIsNone(matcher.forward_image_profile_loss(profile,points,style))
        wick_only = points.copy();wick_only[:,1] += 3;wick_only[:,2] -= 2
        for style in ('FF','HF','FH','HH'):
            self.assertIsNotNone(matcher.forward_image_profile_loss(profile,wick_only,style))

    def test_long_wicks_rank_actual_source_without_filling_query_or_missing_colours(self):
        fixtures = Path(__file__).parent / 'tests/fixtures/kline'
        controls = json.loads((fixtures / 'long-upper-wick-controls.json').read_text())
        histories = {'SYN_SOURCE': controls['source_ohlc'], 'SYN_OPPOSITE': controls['decoy_ohlc']}
        # Frozen challenge distractors: their centroid is almost linear, but
        # point-only bars have none of the source's long-wick geometry. More
        # than20 such stocks previously evicted the exact64-bar source before
        # the actual renderer could compare it.
        for j in range(40):
            n = (48,64,90,128)[j%4]
            t = np.linspace(0,1,n)
            price = 50+.05*j+5*t+.001*np.sin(2*np.pi*(1+j%5)*t+j*np.pi/7)
            histories[f'SYN_POINT_{j:02d}'] = np.repeat(price[:,None],4,axis=1).tolist()
        dates = [str(np.datetime64('2020-01-01') + np.timedelta64(i, 'D')) for i in range(128)]
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / 'synthetic.sqlite'
            with closing(sqlite3.connect(db)) as connection, connection:
                connection.executescript(
                    'CREATE TABLE stocks(symbol TEXT,name TEXT,industry TEXT,subindustry TEXT,exchange TEXT);'
                    'CREATE TABLE bars(symbol TEXT,date TEXT,open REAL,high REAL,low REAL,close REAL,volume REAL);')
                for symbol, bars in histories.items():
                    connection.execute('INSERT INTO stocks VALUES(?,?,?,?,?)',
                                       (symbol, 'synthetic control', 'test', 'test', 'SZSE'))
                    connection.executemany('INSERT INTO bars VALUES(?,?,?,?,?,?,?)',
                        [(symbol, day, *row, 0.) for day, row in zip(dates, bars)])
            for name, assumption in (
                    ('long-upper-wick-native.png', 'single_observed_ink_monochrome'),
                    ('long-upper-wick-gray.png', 'fixed_achromatic_contrast60')):
                raw = (fixtures / name).read_bytes()
                with Image.open(io.BytesIO(raw)) as image:
                    width, height = image.size
                profile = matcher.image_x_profile(raw, [0, 0, width, height])
                unchanged = copy.deepcopy(profile)
                result = matcher.search_image_x_profiles(db, profile, min_followup_bars=0)
                self.assertEqual(profile, unchanged)
                self.assertIsNone(result['query_candle_count'])
                self.assertIsNone(result['query_ohlc'])
                first = result['results'][0]
                self.assertEqual((first['symbol'], first['start_date'], first['candidate_window_length']),
                                 ('SYN_SOURCE', dates[0], 64))
                self.assertEqual(first['forward_comparison']['render_palette_assumption'], assumption)
                if 'neutral_cap_geometry' not in profile:
                    self.assertGreaterEqual(len(result['results']), 2)
                # A candidate without query-supported cap geometry is undefined;
                # an exact source may be the only comparable gray result.
                for other in result['results'][1:]:
                    self.assertGreater(first['reference_index'], other['reference_index'])
                self.assertFalse(any(hit['symbol'].startswith('SYN_POINT_') for hit in result['results']))
                self.assertEqual(result['score_method'], 'image-forward-cap-reference-v2'
                                 if 'neutral_cap_geometry' in profile else 'image-forward-reference-v2')
                self.assertNotIn('image_x_profile_correlation', first)
                self.assertTrue(result['forward_search']['complete_window_coverage'])
                self.assertTrue(all(p['complete_window_coverage'] for p in result['forward_search']['by_candidate_length']))
                self.assertNotIn('coarse_moment_w2_distance', first['forward_comparison'])
                self.assertNotIn('coarse_area_correlation', first['forward_comparison'])
                invalid = copy.deepcopy(profile)
                invalid['observed_y_variance_px2'][0] = -1
                with self.assertRaises(ValueError):
                    matcher.search_image_x_profile(db, invalid)
                invalid = copy.deepcopy(profile)
                invalid['recall_y_range_px'] = [0,1]
                with self.assertRaises(ValueError):
                    matcher.search_image_x_profile(db, invalid)

    def test_short_wide_paint_falls_back_without_rescaling_missing_edge_bins(self):
        background = (25, 25, 25)
        palette = {'up': '#508cf0', 'down': '#f09c50'}
        bounds = [10, 0, 650, 240]

        def screenshot(flat=False, erase_edge=False):
            image = Image.new('RGB', (660, 240), background)
            draw = ImageDraw.Draw(image)
            for i in range(32):
                x = 14 + 20 * i
                y = 100 if flat else 80 + i + round(35 * math.sin(i / 5))
                # Independent actual11x3 filled paint, no wicks. V>H removes
                # all of it; only the raw-palette fallback may describe it.
                draw.rectangle((x, y, x + 10, y + 2), fill=palette['up'])
            if erase_edge:
                draw.rectangle((10, 0, 69, 239), fill=background)
            # Outside the authorized half-open primary span; never a bin.
            draw.rectangle((651, 0, 659, 239), fill=palette['down'])
            output = io.BytesIO()
            image.save(output, 'PNG')
            return output.getvalue()

        evidence = matcher.image_x_profile(screenshot(), bounds, palette)
        self.assertTrue(evidence['mask_basis'].startswith('actual_strict_palette'))
        self.assertEqual(evidence['observed_bins'], list(range(32)))
        self.assertEqual(evidence['pixel_counts'], [33] * 32)
        self.assertIsNone(evidence['query_candle_count'])
        self.assertIsNone(evidence['query_ohlc'])
        missing = matcher.image_x_profile(screenshot(erase_edge=True), bounds, palette)
        self.assertEqual(missing['primary_plot_bounds_px'], bounds)
        self.assertEqual(missing['image_x_bounds_px'], [10, 650])
        self.assertEqual(missing['observed_bins'], list(range(3, 32)))
        for field in ('x_px', 'x_fraction', 'y_px', 'pixel_counts'):
            self.assertEqual(missing[field], evidence[field][3:])
        flat = matcher.image_x_profile(screenshot(flat=True), bounds, palette)
        self.assertTrue(flat['mask_basis'].startswith('actual_strict_palette'))
        self.assertEqual(flat['forward_statistics'], 'flat_gaussian_w2_v1')
        self.assertEqual(flat['observed_bins'], list(range(32)))
        self.assertEqual(flat['pixel_counts'], [33] * 32)
        self.assertEqual(flat['y_px'], [101.] * 32)
        self.assertEqual(flat['observed_y_extents_px'], [[100, 103]] * 32)
        self.assertIsNone(matcher._validate_image_x_profile(flat, 48)[2])
        self.assertIsNone(flat['query_candle_count'])
        self.assertIsNone(flat['query_ohlc'])
        legacy = copy.deepcopy(flat)
        for key in ('forward_statistics', 'observed_y_extents_px'):
            legacy.pop(key)
        with self.assertRaises(ValueError):
            matcher._validate_image_x_profile(legacy, 48)

    def test_explicit_flat_W2_keeps_literal_extents_and_rejects_impossible_counts(self):
        # Fixed synthetic gray raster. It supplies spatial paint evidence,
        # never a query candle count, price axis, or market history.
        image = Image.new('RGB', (1000, 420), (25, 25, 25))
        draw = ImageDraw.Draw(image)
        for x in range(30, 971, 20):
            draw.line((x, 50, x, 150), fill=(127, 127, 127))
            draw.rectangle((x - 3, 90, x + 3, 110), fill=(127, 127, 127))
        output = io.BytesIO();image.save(output, 'PNG')
        profile = matcher.image_x_profile(output.getvalue(), [0, 0, 1000, 420])
        self.assertEqual(profile['forward_statistics'], 'flat_gaussian_w2_v1')
        self.assertEqual(profile['observed_bins'], list(range(32)))
        self.assertEqual(profile['y_px'], [100.] * 32)
        self.assertEqual(profile['observed_y_extents_px'], [[50, 151]] * 32)
        self.assertEqual(sum(profile['pixel_counts']), 10896)
        self.assertIsNone(profile['query_candle_count'])
        self.assertIsNone(profile['query_ohlc'])
        self.assertIsNone(matcher._validate_image_x_profile(profile, 48)[2])
        for edit in (lambda p:p.pop('forward_statistics'),
                     lambda p:p.pop('render_config'),
                     lambda p:p.update(forward_statistics='unknown'),
                     lambda p:p['observed_y_extents_px'][0].__setitem__(0, True),
                     lambda p:p['pixel_counts'].__setitem__(0, 1),
                     lambda p:p['pixel_counts'].__setitem__(0, 32 * 101 + 1)):
            bad = copy.deepcopy(profile);edit(bad)
            with self.assertRaises(ValueError):matcher._validate_image_x_profile(bad, 48)
        # A candidate drawing, not inferred data for the48 query positions.
        values = np.tile([100., 150., 50., 100.], (48, 1))
        for style in ('FF', 'HF', 'FH', 'HH'):
            comparison = matcher.forward_image_profile_loss(profile, values, style)
            self.assertIsNotNone(comparison)
            self.assertIsNone(comparison['mean_correlation'])
            self.assertNotIn('direction_comparison', comparison)
            self.assertTrue(math.isfinite(comparison['distance']))
            self.assertTrue(0 <= 1 - comparison['distance'] <= 1)
        # A uniform background still has no ink evidence.
        output = io.BytesIO();Image.new('RGB', (1000, 420), (25, 25, 25)).save(output, 'PNG')
        with self.assertRaises(ValueError):matcher.image_x_profile(output.getvalue(), [0, 0, 1000, 420])


if __name__ == '__main__':
    unittest.main()
