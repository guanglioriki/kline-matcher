"""Directory-only stocks and rejected windows must not count as searched."""
import datetime
import io
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from PIL import Image, ImageDraw
import matcher


class SearchedStockCountTests(unittest.TestCase):
    def test_partial_catalogue_counts_existing_eligible_windows_only(self):
        # Explicit synthetic fixture, not a market calendar or provider data.
        closes = [10, 12, 11, 14, 13, 16, 15, 17]
        query = [dict(open=c-.2, high=c+.8, low=c-.8, close=c+.2) for c in closes]
        roles = ['SOURCE', 'GOOD', 'SIGNED', 'EMPTY', 'SHORT', 'LATEST', 'GAPS', 'FUTURE_GAP', 'BAD']
        image = Image.new('RGB', (100, 140), '#191919')
        draw = ImageDraw.Draw(image)
        for i, value in enumerate(closes):
            x, y = 12+10*i, 120-4*value
            draw.rectangle((x-2, y-4, x+2, y+4), fill='#ff3232')
        output = io.BytesIO()
        image.save(output, 'PNG')
        layout = dict(kind='supported_candle_layout_v1', image_size_px=[100, 140],
                      length=8, origin_px=12., step_px=10., x_offset_px=0, fit_anchor_slots=list(range(8)))
        pixel = matcher.image_ink_evidence(output.getvalue(), [0, 0, 99, 139], layout)
        profile = matcher.image_x_profile(output.getvalue(), [0, 0, 100, 140])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'partial.sqlite'
            with closing(sqlite3.connect(path)) as db, db:
                db.executescript('CREATE TABLE stocks(symbol TEXT,name TEXT,industry TEXT,subindustry TEXT,exchange TEXT);'
                                 'CREATE TABLE bars(symbol TEXT,date TEXT,open REAL,high REAL,low REAL,close REAL,volume REAL);')
                for role in roles:
                    db.execute('INSERT INTO stocks VALUES(?,?,?,?,?)', (role, role, 'I', 'S', 'TEST'))
                    count = {'EMPTY': 0, 'SHORT': 7, 'LATEST': 8, 'FUTURE_GAP': 28}.get(role, 200)
                    for i in range(count):
                        price = query[i % len(query)]
                        op, hi, lo, cl = [price[k] for k in ('open', 'high', 'low', 'close')]
                        if role == 'SIGNED':
                            op, hi, lo, cl = [value-100 for value in (op, hi, lo, cl)]
                        if role == 'BAD':
                            hi = lo-1
                        days = i*60 if role == 'GAPS' else i+(60 if role == 'FUTURE_GAP' and i >= 8 else 0)
                        date = (datetime.date(2020, 1, 1)+datetime.timedelta(days=days)).isoformat()
                        db.execute('INSERT INTO bars VALUES(?,?,?,?,?,?,?)', (role, date, op, hi, lo, cl, None))
            for basis, expected in [('calibrated', 1), ('relative', 2)]:
                result = matcher.search(path, query, source_symbol='SOURCE', price_basis=basis)
                self.assertEqual((result['catalogue_stocks'], result['searched_stocks']), (8, expected))
                self.assertGreater(result['searched_windows'], 0)
            pixel_result = matcher.search_pixel_evidence(path, pixel, source_symbol='SOURCE')
            self.assertEqual((pixel_result['catalogue_stocks'], pixel_result['searched_stocks']), (8, 2))
            image_result = matcher.search_image_x_profile(path, profile, source_symbol='SOURCE')
            self.assertEqual((image_result['catalogue_stocks'], image_result['searched_stocks']), (8, 2))
            auto = matcher.search_image_x_profiles(path, profile, source_symbol='SOURCE')
            self.assertIsNone(auto['searched_stocks'])
            self.assertEqual(auto['catalogue_stocks'], 8)
            self.assertEqual([part['searched_stocks'] for part in auto['search_stats_by_candidate_length']], [2]*4)
            self.assertEqual([part['catalogue_stocks'] for part in auto['search_stats_by_candidate_length']], [8]*4)


if __name__ == '__main__':
    unittest.main()
