"""Adjacent-score continuation is shared by all verified search result types."""
import copy
import math
import unittest
from unittest.mock import patch

import server


class ResultSelectionTests(unittest.TestCase):
    def test_adjacent_gaps_limits_validation_and_all_search_routes(self):
        def results(values, field='score'):
            return {'results': [{'symbol': f'{i+1:06}', field: value, 'bars': [{'actual': i}],
                                 'unchanged': {'marker': i}} for i, value in enumerate(values)],
                    'warnings': [], 'unchanged_stats': 123}

        def select(values, field='score', gap=3, limit=20):
            original = results(values, field)
            expected = copy.deepcopy(original)
            selected = server.select_search_results(original, limit, gap, field)
            self.assertEqual(original, expected, 'selection must not mutate upstream scores or records')
            self.assertEqual(selected['unchanged_stats'], 123)
            self.assertEqual(selected['results'], expected['results'][:len(selected['results'])])
            return selected

        # Cumulative drift exceeds3, but every adjacent step still qualifies.
        answer = select([100, 98, 96, 94, 90])
        self.assertEqual(len(answer['results']), 4)
        self.assertEqual(answer['selection'], {
            'max_results': 20, 'candidate_limit': 20, 'max_score_gap': 3,
            'score_unit': 'score_points', 'returned_count': 4,
            'break_after_rank': 4, 'break_gap_points': 4})
        self.assertEqual(len(select([100, 97, 94])['results']), 3, 'equal threshold continues')
        self.assertEqual(len(select([100, 96.9999999995])['results']), 2, '1e-9 gap tolerance')
        self.assertEqual(len(select([100, 96.999999998])['results']), 1)
        self.assertEqual(len(select([100, 10])['results']), 1, 'first eligible result remains')
        self.assertEqual(len(select([100, 100, 99], gap=0)['results']), 2)
        for field in ('centroid_correlation', 'image_x_profile_correlation', 'reference_index'):
            answer = select([1, .98, .96, .94, .90], field)
            self.assertEqual(len(answer['results']), 4)
            self.assertEqual(answer['selection']['score_unit'],
                             'reference_index_x100_points' if field == 'reference_index' else 'correlation_x100_points')
            self.assertAlmostEqual(answer['selection']['break_gap_points'], 4)
            self.assertEqual(len(select([.90, .87], field)['results']), 2)
        for value in (-.1, 1.1):
            with self.assertRaises(server.APIError):
                select([value], 'reference_index')
        answer = select([])
        self.assertEqual(answer['selection']['returned_count'], 0)
        self.assertIsNone(answer['selection']['break_after_rank'])
        self.assertIsNone(answer['selection']['break_gap_points'])
        answer = select([100-i*.1 for i in range(25)], limit=100)
        self.assertEqual(len(answer['results']), 20)
        self.assertEqual(answer['selection']['candidate_limit'], 20)
        self.assertIsNone(answer['selection']['break_after_rank'])
        self.assertEqual(server.search_selection_options({}), (20, 3.))
        self.assertEqual(server.search_selection_options({'top_k': 100, 'max_score_gap': 100}), (20, 100.))
        self.assertEqual(server.search_selection_options({'top_k': 1, 'max_score_gap': 0}), (1, 0.))
        for invalid in (None, 0, -1, True, False, 20., '20', math.nan, math.inf):
            with self.subTest(top_k=repr(invalid)), self.assertRaises(server.APIError):
                server.search_selection_options({'top_k': invalid})
        for invalid in (None, True, False, -.1, 100.1, '3', [], {}, math.nan, math.inf, -math.inf, 10**1000):
            with self.subTest(max_score_gap=repr(invalid)), self.assertRaises(server.APIError):
                server.search_selection_options({'max_score_gap': invalid})

        candle = {'open': None, 'high': None, 'low': None, 'close': None,
                  'x': .5, 'pixel': {'open_y': .5, 'high_y': .1, 'low_y': .9, 'close_y': .4}}
        scalar = {'source': 'deepseek+pixels', 'verified': True, 'price_basis': 'shape_only',
                  'candles': [copy.deepcopy(candle) for _ in range(8)]}
        ink = {'analysis_kind': 'pixel_ink_v1', 'pixel_evidence': {'owned_by_server': True},
               'candles': [None]*8, 'warnings': []}
        image = {'analysis_kind': 'image_x_profile_v1', 'image_profile': {'owned_by_server': True},
                 'candles': None, 'warnings': []}
        reference = {**scalar, 'image_reference': ink}
        routes = [
            (scalar, {}, 'search', 'score'),
            (ink, {}, 'search_pixel_evidence', 'centroid_correlation'),
            (image, {}, 'search_image_x_profiles', 'image_x_profile_correlation'),
            (image, {'candidate_window_length': 90}, 'search_image_x_profile', 'image_x_profile_correlation'),
            (image, {}, 'search_image_x_profiles', 'reference_index'),
            (image, {'candidate_window_length': 90}, 'search_image_x_profile', 'reference_index'),
            (image, {}, 'search_image_x_profiles', 'reference_index', 'image-forward-cap-reference-v1'),
            (image, {'candidate_window_length': 90}, 'search_image_x_profile', 'reference_index', 'image-forward-cap-reference-v1'),
            (image, {}, 'search_image_x_profiles', 'reference_index', 'image-forward-reference-v2'),
            (image, {'candidate_window_length': 90}, 'search_image_x_profile', 'reference_index', 'image-forward-cap-reference-v2'),
            (reference, {'search_basis': 'image_reference'}, 'search_pixel_evidence', 'centroid_correlation'),
            (ink, {}, 'search_pixel_evidence', 'reference_index', 'ink-forward-w2-reference-v1'),
            (reference, {'search_basis': 'image_reference'}, 'search_pixel_evidence', 'reference_index', 'ink-forward-w2-reference-v1'),
        ]
        for analysis, payload, matcher, field, *method in routes:
            with self.subTest(route=matcher, payload=payload):
                values = [100, 98, 96, 94, 90] if field == 'score' else [1, .98, .96, .94, .90]
                upstream = results(values, field)
                if field == 'reference_index':
                    upstream['score_method'] = method[0] if method else 'image-forward-reference-v1'
                # Unit focus: existing evidence/source validators retain their
                # authority and are not weakened by this result-only helper.
                with patch.object(server, 'validate_image_x_analysis'), \
                     patch.object(server, 'validate_image_analysis'), \
                     patch.object(server, 'validate_image_reference'), \
                     patch.object(server, 'query_pixel_tolerance', return_value=.01), \
                     patch.object(server, 'search_source', return_value={'status': 'matched', 'symbol': '600036'}), \
                     patch.object(server, matcher, return_value=upstream) as retrieve:
                    selected = server.search_analysis(analysis, payload)
                self.assertEqual(retrieve.call_args.kwargs['top_k'], 20)
                self.assertEqual(retrieve.call_args.kwargs['source_symbol'], '600036')
                self.assertEqual(retrieve.call_args.kwargs['min_followup_bars'], 20)
                self.assertEqual(selected['results'], upstream['results'][:4])
                self.assertEqual(selected['selection']['returned_count'], 4)
                self.assertEqual(selected['selection']['break_after_rank'], 4)
                self.assertAlmostEqual(selected['selection']['break_gap_points'], 4)
                self.assertEqual(selected['excluded_source_symbol'], '600036')
                self.assertEqual(selected['unchanged_stats'], 123)


if __name__ == '__main__':
    unittest.main()
