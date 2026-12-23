"""Literal synthetic ink and numeric controls; no API or market accuracy claims."""
import copy
import io
import math
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
import matcher
from test_grid_forward_w2 import GridForwardW2Tests


class InkSupplementTests(unittest.TestCase):
    @staticmethod
    def sample():
        source, decoy, _ = GridForwardW2Tests.sample()
        # Actual nine-pixel bodies deliberately differ from the renderer's
        # fixed seven-pixel model; this gives a positive, shared image floor.
        image = Image.new('RGB', (768, 400), (25, 25, 25))
        draw = ImageDraw.Draw(image)
        lo, hi = source[:, 2].min(), source[:, 1].max()
        def y(value):
            return round(380-(value-lo)/(hi-lo)*360)
        for i, (op, high, low, close) in enumerate(source):
            if 20 <= i <= 26:
                continue
            x = 6+12*i
            draw.line((x, y(high), x, y(low)), fill=(255, 65, 85))
            top, bottom = sorted((y(op), y(close)))
            draw.rectangle((x-4, top, x+4, bottom), fill=(255, 65, 85))
        stream = io.BytesIO(); image.save(stream, 'PNG')
        raw = stream.getvalue(); layout = {}
        result = matcher.extract_candles(raw, allow_partial=True, grid_provenance=layout)
        assert len(result['candles']) == 64
        evidence = matcher.image_ink_evidence(raw, [0, 0, 767, 399], layout)
        assert sorted(set(range(64))-set(evidence['positions'])) == list(range(20, 27))
        positions = np.array([0, 5, 10, 15, 31, 40, 50, 63])
        norm = matcher._normalised_query(source[positions])
        return source, decoy, evidence, positions, norm

    @staticmethod
    def exhaustive(norm, bars, evidence, positions, valid, body=None):
        rows = []
        for start in np.flatnonzero(valid):
            values = bars[start:start+64]
            old = matcher._best_window(norm, values, query_positions=positions,
                                       query_length=64, body_supplement=body)[0]
            ink = [matcher.grid_forward_pixel_w2(evidence, values, style)
                   for style in ('FF', 'HF', 'FH', 'HH')]
            distances = [r['distance'] for r in ink if r is not None]
            if distances:
                rows.append((max(old, min(distances)), int(start)))
        return min(rows) if rows else (math.inf, -1)

    def test_preparation_requires_same_grid_rich_marker_and_extra_observed_ink(self):
        _, _, evidence = GridForwardW2Tests.sample()
        positions = np.array([0, 5, 10, 15, 30, 40, 50, 63])
        spec = matcher._prepare_ink_supplement(evidence, positions, 64)
        self.assertEqual(spec['length'], 64)
        for slots, length in ((evidence['positions'], 64), (positions, 65)):
            with self.subTest(length=length, count=len(slots)), self.assertRaises(ValueError):
                matcher._prepare_ink_supplement(evidence, slots, length)
        for key in ('forward_statistics', 'forward_render_config'):
            bad = copy.deepcopy(evidence); bad.pop(key)
            with self.subTest(key=key), self.assertRaises(ValueError):
                matcher._prepare_ink_supplement(bad, positions, 64)

    def test_exact_bound_matches_exhaustive_valid_masks_chunks_body_floor_and_ties(self):
        source, decoy, evidence, positions, norm = self.sample()
        spec = matcher._prepare_ink_supplement(evidence, positions, 64)
        affine = source*2+100
        bars = np.vstack((affine, decoy, source))
        valid = np.zeros(len(bars)-63, bool); valid[[0, 64, 128]] = True
        extra = np.unique(np.r_[positions, [3, 8, 35, 60]])
        body = matcher._prepare_body_supplement({
            'candles': [dict(open=float(source[i, 0]), close=float(source[i, 3]),
                             high=None, low=None) for i in extra],
            'query_positions': extra, 'query_tolerance': 0.},
            source[positions], positions, 64)
        for prepared_body in (None, body):
            expected = self.exhaustive(norm, bars, evidence, positions, valid, prepared_body)
            for chunk in (1, 31, 2048):
                result = matcher._best_window(norm, bars, chunk_size=chunk,
                    query_positions=positions, query_length=64, valid_windows=valid,
                    body_supplement=prepared_body, ink_supplement=spec)
                self.assertEqual(result[1:], (expected[1], 3))
                self.assertAlmostEqual(result[0], expected[0], delta=1e-14)
        # Source/affine raster ties keep the earliest actual start, including
        # when a later old-loss seed supplied the first feasible upper bound.
        tied = valid.copy(); tied[64] = False
        result = matcher._best_window(norm, bars, query_positions=positions, query_length=64,
                                      valid_windows=tied, ink_supplement=spec)
        self.assertEqual(result[1:], (0, 2))
        none = matcher._best_window(norm, bars, query_positions=positions, query_length=64,
                                   valid_windows=np.zeros_like(valid), ink_supplement=spec)
        self.assertTrue(math.isinf(none[0])); self.assertEqual(none[1:], (-1, 0))
        # Without an auxiliary the original formula and return tuple remain.
        old = matcher._best_window(norm, source, query_positions=positions, query_length=64)
        explicit_none = matcher._best_window(norm, source, query_positions=positions,
                                             query_length=64, ink_supplement=None)
        self.assertEqual(old, explicit_none)

    def test_seven_actual_empty_ink_slots_do_not_change_any_candidate_style_or_score(self):
        source, _, evidence, positions, norm = self.sample()
        before = copy.deepcopy(evidence)
        spec = matcher._prepare_ink_supplement(evidence, positions, 64)
        changed = source.copy(); changed[20:27] = [1e8, 2e8, 1e-8, 1.5e8]
        for style in ('FF', 'HF', 'FH', 'HH'):
            self.assertEqual(matcher.grid_forward_pixel_w2(evidence, source, style),
                             matcher.grid_forward_pixel_w2(evidence, changed, style))
        first = matcher._best_window(norm, source, query_positions=positions,
                                     query_length=64, ink_supplement=spec)
        second = matcher._best_window(norm, changed, query_positions=positions,
                                      query_length=64, ink_supplement=spec)
        self.assertEqual(first, second)
        self.assertEqual(evidence, before)

    def test_undefined_enabled_ink_cannot_revive_flat_old_zero(self):
        _, _, evidence, positions, norm = self.sample()
        spec = matcher._prepare_ink_supplement(evidence, positions, 64)
        flat_query = np.zeros_like(norm)
        candidate = np.full((64, 4), 100.)
        old = matcher._best_window(flat_query, candidate, query_positions=positions, query_length=64)
        self.assertEqual(old, (0., 0, 1))
        new = matcher._best_window(flat_query, candidate, query_positions=positions,
                                   query_length=64, ink_supplement=spec)
        self.assertTrue(math.isinf(new[0])); self.assertEqual(new[1:], (-1, 1))
        losses, styles = matcher._ink_evidence_distances(spec, candidate.T[None])
        self.assertTrue(math.isinf(losses[0])); self.assertIsNone(styles[0])
        # A flat centroid with a real vertical distribution is different:
        # W2 remains defined while its secondary Pearson diagnostic is null.
        wicks = np.tile([100., 112., 88., 100.], (64, 1))
        comparison = matcher.grid_forward_pixel_w2(evidence, wicks)
        self.assertIsNotNone(comparison); self.assertIsNone(comparison['mean_correlation'])
        result = matcher._best_window(flat_query, wicks, query_positions=positions,
                                      query_length=64, ink_supplement=spec)
        self.assertTrue(math.isfinite(result[0])); self.assertEqual(result[1:], (0, 1))


if __name__ == '__main__':
    unittest.main()
