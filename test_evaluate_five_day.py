"""Outcome coverage and top-k are fixed before labels; missing rows never trigger replacement."""
from contextlib import closing
import sqlite3
import unittest
import evaluate_five_day as replay


class ReplayLabelsTests(unittest.TestCase):
    def test_first_five_sessions_unknown_denominator_and_no_replacement(self):
        with closing(sqlite3.connect(':memory:')) as conn, conn:
            conn.execute('CREATE TABLE bars(symbol,date,open,high,low,close,volume)')
            dates=[f'2026-11-{day:02}' for day in range(3,10)]
            for symbol in ('A','B','C'):
                for index,day in enumerate(dates):
                    if symbol=='B' and index==3:continue
                    close=100 if index==0 else (110 if symbol!='C' else 90)
                    if index==6:close=1  # Sixth session must not affect a known five-session win.
                    conn.execute('INSERT INTO bars VALUES(?,?,?,?,?,?,?)',(symbol,day,close,close+1,close-0.5,close,1))
            labels={symbol:replay.future_label(conn,symbol,dates[:6]) for symbol in ('A','B','C')}
            selected=replay.summarise(['A','B'],labels)
            self.assertEqual((selected['selected'],selected['known'],selected['missing'],selected['wins']),(2,1,1,1))
            self.assertEqual(selected['symbols'],['A','B']);self.assertEqual(selected['frequency'],1)
            self.assertEqual(selected['coverage'],.5);self.assertAlmostEqual(selected['mean_return_pct'],10)
            self.assertEqual(labels['B']['reason'],'missing_expected_session')
            self.assertEqual(replay.summarise(['A','B','C'],labels)['frequency'],.5)
            conn.execute("UPDATE bars SET volume=0 WHERE symbol='A' AND date=?",(dates[2],))
            invalid=replay.future_label(conn,'A',dates[:6]);self.assertEqual(invalid['status'],'unknown')
            self.assertEqual(invalid['reason'],'invalid_ohlcv')
            self.assertIsNone(replay.summarise(['A'],{'A':invalid})['frequency'])


if __name__=='__main__':unittest.main()
