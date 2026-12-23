"""Optional neutral paint geometry is not query OHLC or a trading-time grid.

Default: python -m unittest test_neutral_caps
Isolated candidate: KLINE_MATCHER_PATH=/path/matcher.py python -m unittest test_neutral_caps
Only existing fixture pixels/controls and temporary synthetic databases are used.
"""
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

if os.environ.get('KLINE_MATCHER_PATH'):
    spec = importlib.util.spec_from_file_location('neutral_caps_test_candidate', os.environ['KLINE_MATCHER_PATH'])
    matcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(matcher)
else:
    import matcher


FIXTURES = Path(__file__).parent / 'tests' / 'fixtures' / 'kline'


def encode(image):
    output = io.BytesIO()
    image.save(output, 'PNG')
    return output.getvalue()


class NeutralCapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gray = (FIXTURES / 'long-upper-wick-gray.png').read_bytes()
        cls.native = (FIXTURES / 'long-upper-wick-native.png').read_bytes()
        cls.source = np.asarray(json.loads((FIXTURES / 'long-upper-wick-controls.json').read_text())['source_ohlc'])
        cls.profile = matcher.image_x_profile(cls.gray, [0, 0, 768, 400])

    def geometry(self):
        self.assertTrue('neutral_cap_geometry' in self.profile, 'neutral cap evidence is missing')
        return self.profile['neutral_cap_geometry']

    def test_four_connected_cap_component_excludes_disconnected_and_corner_ink(self):
        geometry = self.geometry()
        self.assertEqual(len(geometry['observations']), 64)  # Observed shapes, not a query candle count.
        self.assertEqual(geometry['observed_bins'], list(range(32)))
        for key in ('query_candle_count', 'query_ohlc', 'time_grid'):
            self.assertIsNone(geometry[key])
        disconnected = Image.open(io.BytesIO(self.gray)).convert('RGB')
        draw = ImageDraw.Draw(disconnected)
        for x in range(6, 768, 12):
            draw.line((x, 392, x, 397), fill=(124, 124, 124))
        corner = Image.open(io.BytesIO(self.gray)).convert('RGB')
        # Only diagonal contact with the real first stem endpoint (6,296).
        ImageDraw.Draw(corner).line((7, 297, 7, 302), fill=(124, 124, 124))
        for image in (disconnected, corner):
            actual = matcher.image_x_profile(encode(image), [0, 0, 768, 400])
            self.assertEqual(actual['neutral_cap_geometry'], geometry)
        # Fractional half-open scope must use actual pixel centres, not floor.
        shifted = Image.new('RGB', (800, 430), (25, 25, 25))
        shifted.paste(Image.open(io.BytesIO(self.gray)), (13, 7))
        bounds = [12.2, 6.2, 780.2, 406.2]
        observed = matcher.image_x_profile(encode(shifted), bounds)['neutral_cap_geometry']
        for original, other in zip(geometry['observations'], observed['observations']):
            self.assertEqual(other['x_px'], original['x_px'] + 13)
            self.assertEqual(other['fraction'], original['fraction'])
            for key in ('ink_bounds_px', 'attachment_bounds_px'):
                a = original[key]
                self.assertEqual(other[key], [a[0]+13, a[1]+7, a[2]+13, a[3]+7])

    def test_all_main_mask_gray_tones_keep_their_observed_geometry(self):
        # Actual transparent-preview tones: both pass the main contrast60 mask.
        # Recolour existing fixture paint only; X/attachment pixels do not move.
        pixels = np.asarray(Image.open(io.BytesIO(self.gray)).convert('RGB'))
        background = np.median(pixels, axis=(0, 1))
        paint = np.max(abs(pixels.astype(float)-background), axis=2) >= 60
        mixed = np.zeros((*pixels.shape[:2], 4), dtype=np.uint8)
        for i in range(64):
            selected = paint[:, i*12:(i+1)*12]
            mixed[:, i*12:(i+1)*12][selected] = (124, 124, 124, 180) if i % 2 == 0 else (154, 154, 154, 180)
        profile = matcher.image_x_profile(encode(Image.fromarray(mixed)), [0, 0, 768, 400])
        self.assertEqual(profile['neutral_cap_geometry'], self.geometry())
        self.assertIsNone(profile['query_candle_count'])
        self.assertIsNone(profile['query_ohlc'])

    def test_optional_field_preserves_old_support_and_rejects_malformed_geometry(self):
        image = Image.new('RGB', (768, 400), (25, 25, 25))
        draw = ImageDraw.Draw(image)
        for i in range(8):
            draw.rectangle((20+96*i, 40+12*i, 75+96*i, 160+12*i), outline=(124, 124, 124), width=1)
        # Hollow-wall V>H bins do not contain these rectangles' cap centres.
        profile = matcher.image_x_profile(encode(image), [0, 0, 768, 400])
        self.assertEqual(profile['observed_bins'], [0,3,4,7,8,11,12,15,16,19,20,23,24,27,28,31])
        self.assertNotIn('neutral_cap_geometry', profile)
        self.geometry()
        mutations = [
            lambda g: g.__setitem__('query_candle_count', 64),
            lambda g: g.__setitem__('time_grid', []),
            lambda g: g.__setitem__('observed_bins', list(reversed(g['observed_bins']))),
            lambda g: g['observations'][0].__setitem__('fraction', float('nan')),
            lambda g: g['observations'][0].__setitem__('fraction', .3),
            lambda g: g['observations'][0].__setitem__('x_px', True),
            lambda g: g['observations'][0]['ink_bounds_px'].__setitem__(0, -1),
            lambda g: g['observations'].reverse(),
        ]
        for mutate in mutations:
            invalid = copy.deepcopy(self.profile)
            mutate(invalid['neutral_cap_geometry'])
            with self.assertRaises(ValueError):
                matcher.validate_forward_image_profile(invalid)

    def test_missing_shape_keeps_main_ink_without_partial_cap_distribution(self):
        image = Image.open(io.BytesIO(self.gray)).convert('RGB')
        left, top, right, bottom = self.geometry()['observations'][17]['ink_bounds_px']
        ImageDraw.Draw(image).rectangle((left, top, right-1, bottom-1), fill=image.getpixel((0, 0)))
        profile = matcher.image_x_profile(encode(image), [0, 0, 768, 400])
        self.assertEqual(profile['observed_bins'], list(range(32)))
        self.assertNotIn('neutral_cap_geometry', profile)
        self.assertIsNone(profile['query_candle_count'])
        self.assertIsNone(profile['query_ohlc'])
        loss = matcher.forward_image_profile_loss(profile, self.source, 'FF')
        self.assertIsNotNone(loss)
        self.assertNotIn('cap_geometry_comparison', loss)
        self.assertAlmostEqual(loss['direction_comparison']['base_distance'], sum(loss['components'].values()) / 3, delta=1e-15)

    def test_geometry_floor_missing_candidate_bin_and_base_fine_formula(self):
        self.geometry()
        unchanged = copy.deepcopy(self.profile)
        legacy = copy.deepcopy(self.profile)
        legacy.pop('neutral_cap_geometry')
        mirror = self.source.copy()
        total = float(self.source[:, 1].max() + self.source[:, 2].min())
        mirror[:, 0], mirror[:, 1] = total-self.source[:, 0], total-self.source[:, 2]
        mirror[:, 2], mirror[:, 3] = total-self.source[:, 1], total-self.source[:, 3]
        for values in (self.source, mirror, self.source[::-1]):
            old = matcher.forward_image_profile_loss(legacy, values, 'FF')
            new = matcher.forward_image_profile_loss(self.profile, values, 'FF')
            self.assertIsNotNone(old)
            self.assertIsNotNone(new)
            self.assertNotIn('cap_geometry_comparison', old)
            self.assertAlmostEqual(old['direction_comparison']['base_distance'], sum(old['components'].values()) / 3, delta=1e-15)
            self.assertEqual(new['components'], old['components'])
            cap = new['cap_geometry_comparison']
            self.assertEqual(cap['floor_applied'], cap['geometry_distance'] > old['direction_comparison']['base_distance'])
            self.assertEqual(new['distance'], max(old['distance'], cap['geometry_distance']))
            self.assertGreaterEqual(new['distance'], old['distance'])
        self.assertAlmostEqual(matcher.forward_image_profile_loss(legacy, self.source, 'FF')['distance'], 0)
        # Real raster ink remains in bin0, but two short strokes cannot prove caps.
        missing = self.source.copy()
        missing[:2, 1] = np.maximum(missing[:2, 0], missing[:2, 3]) + .06
        missing[:2, 2] = np.minimum(missing[:2, 0], missing[:2, 3]) - .06
        self.assertIsNotNone(matcher.forward_image_profile_loss(legacy, missing, 'FF'))
        self.assertIsNone(matcher.forward_image_profile_loss(self.profile, missing, 'FF'))
        self.assertEqual(self.profile, unchanged)

    def test_method_version_unknown_query_metadata_and_legacy_native_route(self):
        native = matcher.image_x_profile(self.native, [0, 0, 768, 400])
        self.assertNotIn('neutral_cap_geometry', native)
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / 'synthetic.sqlite'
            connection = sqlite3.connect(db)
            try:
                connection.executescript('CREATE TABLE stocks(symbol TEXT,name TEXT,industry TEXT,subindustry TEXT,exchange TEXT);'
                    'CREATE TABLE bars(symbol TEXT,date TEXT,open REAL,high REAL,low REAL,close REAL,volume REAL);')
                connection.execute('INSERT INTO stocks VALUES(?,?,?,?,?)', ('SOURCE', 'synthetic fixture', 'test', 'test', 'SZ'))
                connection.executemany('INSERT INTO bars VALUES(?,?,?,?,?,?,?)',
                    [('SOURCE', str(np.datetime64('2020-01-01')+np.timedelta64(i,'D')), *row, 0.) for i,row in enumerate(self.source)])
                connection.commit()
            finally:
                connection.close()
            new = matcher.search_image_x_profiles(db, self.profile, candidate_window_lengths=(64,), min_followup_bars=0)
            old = matcher.search_image_x_profiles(db, native, candidate_window_lengths=(64,), min_followup_bars=0)
        self.assertEqual(new['score_method'], 'image-forward-cap-reference-v2')
        self.assertEqual(old['score_method'], 'image-forward-reference-v2')
        self.assertEqual(new['score_unit'], 'reference_index')
        self.assertIn('by_candidate_length', new['forward_search'])
        self.assertEqual(new['results'][0]['symbol'], 'SOURCE')
        self.assertEqual(new['results'][0]['candidate_window_length'], 64)
        for key in ('query_candle_count', 'query_ohlc', 'query_length', 'query_positions'):
            self.assertIsNone(new[key])
        self.assertAlmostEqual(old['results'][0]['distance'], 0)


if __name__ == '__main__':
    unittest.main()
