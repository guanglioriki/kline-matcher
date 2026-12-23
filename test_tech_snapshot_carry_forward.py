import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import daily_screening_update as daily


class _Prep:
    @staticmethod
    def read_json(path):
        return json.loads(Path(path).read_text())

    @staticmethod
    def atomic_json(path, value):
        Path(path).write_text(json.dumps(value, ensure_ascii=False))

    @staticmethod
    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class _Collector:
    @staticmethod
    def current_industry(row, code, as_of):
        return (row.get('thscode') == code
                and as_of == row['technology_main_business']['screening_price_as_of'])


class TechSnapshotCarryForwardTests(unittest.TestCase):
    def test_carries_verified_ths_fact_without_rewriting_observation_date(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ma = root / 'ma-candidates.json'
            ma.write_text('{"candidates": []}')
            cache = root / 'financial-cache.json'
            previous = {
                'as_of': '2026-10-19',
                'financial_records': {
                    '000541': {
                        'symbol': '000541', 'thscode': '000541.SZ',
                        'technology_main_business': {
                            'classification_source': 'hithink_ths_industry_membership',
                            'screening_price_as_of': '2026-10-19',
                            'verified_as_of': '2026-10-20',
                            'eligible': True, 'categories': ['electronics']
                        }
                    }
                }
            }
            result = daily._carry_forward_ths_source(
                previous, cache, '2026-10-20', ma, _Collector, _Prep)
            self.assertEqual(result['carried'], 1)
            current = json.loads(cache.read_text())
            fact = current['financial_records']['000541']['technology_main_business']
            self.assertEqual(current['as_of'], '2026-10-20')
            self.assertEqual(fact['screening_price_as_of'], '2026-10-19')
            self.assertEqual(fact['verified_as_of'], '2026-10-20')


if __name__ == '__main__':
    unittest.main()
