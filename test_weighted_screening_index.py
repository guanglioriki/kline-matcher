"""Historical upside contribution, then frequency, then code. Unranked rows stay last."""
import unittest

import screening_jobs as sj


class CompositeRankTests(unittest.TestCase):
    def test_index_then_rise_rate_then_symbol_and_missing_last(self):
        rows = [dict(symbol='000003', composite_index=40.), dict(symbol='000002', composite_index=None),
                dict(symbol='000004', composite_index=99.5), dict(symbol='000001', composite_index=40.),
                dict(symbol='000005', composite_index=40., analog_up_rate=.8)]
        self.assertEqual([r['symbol'] for r in sorted(rows, key=sj._result_rank)],
                         ['000004', '000005', '000001', '000003', '000002'])


if __name__ == '__main__':
    unittest.main()
