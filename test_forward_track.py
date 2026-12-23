"""Forward record freezes once and scores only matured days from later verified prices."""
import json, sqlite3, tempfile, unittest
from contextlib import closing
from pathlib import Path

import forward_track as ft
from test_screening_jobs import fixture


class ForwardTrackTests(unittest.TestCase):
    def test_net_goal_follows_the_original_first_pick_for_twenty_sessions(self):
        with tempfile.TemporaryDirectory() as temp:
            path, manifest, db = fixture(temp)
            out = Path(temp) / 'forward'; out.mkdir()
            with closing(sqlite3.connect(db)) as conn, conn:
                dates = [r[0] for r in conn.execute("SELECT date FROM bars WHERE symbol='000001' ORDER BY date")]
                # A high on the entry day cannot count. Only day 20 clears fees.
                conn.execute("UPDATE bars SET open=10,high=10.62,low=9,close=10 WHERE symbol='000001'")
                conn.execute("UPDATE bars SET high=11 WHERE symbol='000001' AND date IN (?,?)", (dates[-20], dates[-1]))
            rows = [dict(symbol='000001', composite_index=80., top=.25, ma_bullish=False)]
            day = dates[-21]
            (out / f'{day}--{ft.sj.COMPOSITE_INDEX_DEFINITION}.json').write_text(json.dumps(
                dict(as_of=day, goal_policy=ft.sj.GOAL_POLICY, rows=rows)))
            path.write_text(json.dumps(dict(manifest, as_of=dates[-2])))
            early = ft.evaluate(path, out)
            self.assertEqual((early['evaluated_days'], early['goal20']['pending'], early['goal20']['n']), (1, [day], 0))
            path.write_text(json.dumps(manifest))
            g = ft.evaluate(path, out)['goal20']
            self.assertEqual((g['n'], g['hit'], g['mean_days'], g['days'][0]['first_day']), (1, 1, 20, 20))
            with closing(sqlite3.connect(db)) as conn, conn:
                conn.execute("UPDATE bars SET open=11 WHERE symbol='000001' AND date=?", (dates[-20],))
            g = ft.evaluate(path, out)['goal20']
            self.assertEqual((g['n'], g['blocked'], g['hit'], g['mean_days']), (1, 1, 0, None))
            with closing(sqlite3.connect(db)) as conn, conn:
                conn.execute("DELETE FROM bars WHERE symbol='000001' AND date=?", (dates[-4],))
            g = ft.evaluate(path, out)['goal20']
            self.assertEqual((g['n'], g['missing'], g['days'][0]['first_day']), (0, 1, None))

    def test_freeze_once_then_score_only_matured_days(self):
        with tempfile.TemporaryDirectory() as temp:
            path, manifest, db = fixture(temp,count=21,strong=True); out = Path(temp) / 'forward'
            written = ft.record(path, out)
            frozen = json.loads(written.read_text())
            self.assertEqual(frozen['as_of'], manifest['as_of']); self.assertEqual(frozen['ranked'], 21)
            self.assertIsNone(ft.record(path, out), 'an existing day is never rewritten')
            self.assertEqual(ft.evaluate(path, out)['evaluated_days'], 0, 'no later sessions yet')
            with closing(sqlite3.connect(db)) as conn, conn:
                dates = [r[0] for r in conn.execute("SELECT date FROM bars WHERE symbol='000001' ORDER BY date")]
                bars = {s: {d: (o, c) for d, o, c in conn.execute('SELECT date,open,close FROM bars WHERE symbol=?', (s,))} for s in ('000001', '000002', '000003')}
                conn.execute('UPDATE bars SET open=close*1.2 WHERE symbol=? AND date=?', ('000003', dates[-9]))  # opens at the up-limit: no fill
                bars['000003'][dates[-9]] = (bars['000003'][dates[-9]][1] * 1.2, bars['000003'][dates[-9]][1])
            day = dates[-10]
            rows = [dict(symbol='000001', composite_index=90., market_rank=1, top=.005, ma_bullish=True),
                    dict(symbol='000002', composite_index=50., market_rank=2, top=.5, ma_bullish=False),
                    dict(symbol='000003', composite_index=10., market_rank=3, top=.9, ma_bullish=True)]
            (out / f'{day}--{ft.sj.COMPOSITE_INDEX_DEFINITION}.json').write_text(json.dumps(dict(as_of=day, rows=rows[:2],other_symbols=['000003'])))
            summary = ft.evaluate(path, out)
            self.assertEqual(summary['evaluated_days'], 1)
            buy, sell = dates[-9], dates[-8]
            pay = {s: 0. if bars[s][buy][0] / bars[s][day][1] - 1 >= .095 else bars[s][sell][1] / bars[s][buy][0] - 1 for s in bars}
            self.assertEqual(pay['000003'], 0.)
            expected = {s: v > 0 for s, v in pay.items()}
            self.assertEqual((summary['days'][0]['buy_session'], summary['days'][0]['sell_session']), (buy, sell))
            self.assertAlmostEqual(summary['rates']['all']['mean_return_pct'], 100 * sum(pay.values()) / 3)
            self.assertEqual(summary['days'][0]['top1'], '000001'); self.assertEqual(summary['days'][0]['top1_up'], expected['000001'])
            self.assertEqual(summary['rates']['all']['up'], sum(expected.values()))
            self.assertEqual(summary['rates']['all']['blocked'], 1)
            self.assertEqual(summary['rates']['top10']['n'],2)
            self.assertEqual(summary['rates']['top10']['blocked'],0)
            self.assertEqual(summary['pending'], [manifest['as_of']])
            first = next(b for b in summary['buckets'] if b['top_to'] == .01)
            self.assertEqual((first['up'], first['n']), (int(expected['000001']), 1))

    def test_frozen_top_groups_keep_missing_positions_and_obey_verified_cutoff(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp); db = out / 'test.sqlite'; path = out / 'inputs.json'
            day, buy, sell = '2020-08-21', '2020-08-24', '2020-08-25'
            rows = [dict(symbol=f'300{i:03}', composite_index=100., top=.01, ma_bullish=i != 2) for i in range(11, 0, -1)]
            (out / f'{day}--{ft.sj.COMPOSITE_INDEX_DEFINITION}.json').write_text(json.dumps(dict(as_of=day, rows=rows)))
            with closing(sqlite3.connect(db)) as conn, conn:
                conn.execute('CREATE TABLE bars(symbol TEXT,date TEXT,open REAL,close REAL)')
                for row in rows:
                    symbol = row['symbol']
                    # The opening day has a 20% limit. A 12% gap fills while a 20% gap does not.
                    conn.execute('INSERT INTO bars VALUES (?,?,10,10)', (symbol, day))
                    conn.execute('INSERT INTO bars VALUES (?,?,?,11)', (symbol, buy, 12 if symbol == '300006' else 11.2))
                    if symbol != '300001':
                        conn.execute('INSERT INTO bars VALUES (?,?,11,?)', (symbol, sell, 22.4 if symbol == '300011' else 11.2))
            path.write_text(json.dumps(dict(as_of=buy, dataset=dict(db_path=str(db)))))
            early = ft.evaluate(path, out)
            self.assertEqual((early['as_of'], early['pending'], early['evaluated_days']), (buy, [day], 0))
            path.write_text(json.dumps(dict(as_of=sell, dataset=dict(db_path=str(db)))))
            summary = ft.evaluate(path, out)
            result = summary['days'][0]; rates = summary['rates']
            self.assertEqual((result['top1'], result['top1_up'], result['top1_return_pct']), ('300001', None, None))
            self.assertEqual((rates['top1']['n'], rates['top1']['missing'], rates['top1']['rate']), (0, 1, None))
            for key, known, blocked in [('top5', 4, 0), ('ma_top5', 4, 1), ('top10', 9, 1), ('all', 10, 1)]:
                self.assertEqual((rates[key]['n'], rates[key]['missing'], rates[key]['blocked']), (known, 1, blocked))
            self.assertEqual(rates['top10']['up'], 0)
            self.assertAlmostEqual(rates['all']['mean_return_pct'], 10.)  # no clipping of the 11th return


if __name__ == '__main__':
    unittest.main()
