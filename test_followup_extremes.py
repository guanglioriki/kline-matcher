"""Post-search extrema use entry close and only the next20 actual bars."""
import copy
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
import sqlite3
import tempfile
import unittest
import matcher


class FollowupExtremesTests(unittest.TestCase):
    def test_twenty_day_extremes_keep_entry_denominator_and_unknowns(self):
        query_values = [[10,11,9,10.5], [10.5,12,10,11.5], [11.5,1000,1,12],
                        [12,13,11,12.5], [12.5,16,12,15], [15,17,14,16],
                        [16,19,15,18], [18,22,17,20]]
        history = [[100,101,99,100]] * 90 + query_values + [[21,22,20,21] for _ in range(120)]
        end = 97
        history[end + 5] = [21,30,20,21]
        history[end + 20] = [18,22,10,18]
        history[end + 90] = [21,22,5,21]
        history[end + 95] = [21,60,20,21]
        rows = []
        for i, prices in enumerate(history):
            day = date(2020,1,1) + timedelta(days=i + (45 if i >= end + 105 else 0))
            rows.append(dict(date=day.isoformat(), **dict(zip(('open','high','low','close'), prices)), volume=100))
        extreme = matcher._followup_extremes(rows, end)
        self.assertEqual(extreme['status'], 'ok')
        self.assertEqual(extreme['entry_price'], 20)
        self.assertEqual(extreme['max_gain'], {'pct':50., 'price':30., 'date':rows[end+5]['date'], 'absolute_index':end+5})
        self.assertEqual(extreme['max_loss'], {'pct':-50., 'price':10., 'date':rows[end+20]['date'], 'absolute_index':end+20})
        self.assertEqual(extreme['observed_end_absolute_index'], end+20)
        self.assertEqual(extreme['observed_future_bars'], 20)
        self.assertEqual(extreme['available_future_bars'], 120)
        self.assertTrue(extreme['complete'])
        self.assertEqual(extreme['large_date_gaps'], [])
        no_loss = copy.deepcopy(rows)
        no_loss[end+20].update(open=21,low=20,close=21)
        loss = matcher._followup_extremes(no_loss, end)['max_loss']
        self.assertEqual(loss, {'pct':0., 'price':20., 'date':rows[end]['date'], 'absolute_index':end})
        absent = matcher._followup_extremes(rows[:end+1], end)
        self.assertEqual(absent['status'], 'no_future')
        self.assertIsNone(absent['max_gain']); self.assertIsNone(absent['max_loss'])
        for invalid in (0, -1, float('nan'), float('inf'), None):
            with self.subTest(invalid=invalid):
                damaged = copy.deepcopy(rows);damaged[end+10]['open'] = invalid
                result = matcher._followup_extremes(damaged, end)
                self.assertEqual(result['status'], 'invalid_price')
                self.assertIsNone(result['max_gain']);self.assertIsNone(result['max_loss'])
                damaged = copy.deepcopy(rows);damaged[end+21]['open'] = invalid
                self.assertEqual(matcher._followup_extremes(damaged,end),extreme)
        below_entry = [rows[end], {"date":"2021-01-01", "open":15., "high":19., "low":14., "close":15.}]
        self.assertAlmostEqual(matcher._followup_extremes(below_entry, 0)['max_gain']['pct'], -5.)
        bad_entry = copy.deepcopy(rows);bad_entry[end]['close'] = 0
        invalid = matcher._followup_extremes(bad_entry, end)
        self.assertIsNone(invalid['entry_price']);self.assertIsNone(invalid['max_gain']);self.assertIsNone(invalid['max_loss'])
        # The matching interval's own high1000/low1 cannot enter either statistic.
        query = [dict(zip(('open','high','low','close'), values)) for values in query_values]
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory)/'market.sqlite'
            with closing(sqlite3.connect(database)) as con, con:
                con.executescript('CREATE TABLE stocks(symbol TEXT,name TEXT,industry TEXT,subindustry TEXT,exchange TEXT);'
                                  'CREATE TABLE bars(symbol TEXT,date TEXT,open REAL,high REAL,low REAL,close REAL,volume REAL);')
                con.execute("INSERT INTO stocks VALUES('000001','fixture','test','same','SZSE')")
                con.executemany('INSERT INTO bars VALUES(?,?,?,?,?,?,?)', [('000001', *[r[k] for k in ('date','open','high','low','close','volume')]) for r in rows])
            hit = matcher.search(database, query, price_basis='calibrated', top_k=1)['results'][0]
        self.assertEqual(hit['score'], 100)
        self.assertEqual(hit['start_date'], rows[90]['date'])
        self.assertEqual(hit['followup_extremes'], extreme)
        self.assertEqual(hit['bars'][-1]['date'], rows[-1]['date'])
        self.assertEqual(len(hit['bars']), len(rows)-10)
        self.assertEqual((hit['match_start'], hit['match_end']), (80,87))
        self.assertEqual(hit['bars'][hit['match_end']+95]['high'], 60)
        self.assertEqual(hit['bars'][hit['match_end']+90]['low'], 5)


if __name__ == '__main__':
    unittest.main()
