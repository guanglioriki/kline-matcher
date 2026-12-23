import math
import unittest
from export_affine_qfq import affine_prices


class AffineCheck(unittest.TestCase):
    def test_coverage_counts_only_current_directory(self):
        import json
        import tempfile
        from pathlib import Path
        import duckdb
        from export_affine_qfq import export
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'raw.duckdb'
            with duckdb.connect(str(source)) as con:
                con.execute('CREATE TABLE raw_kline_daily(thscode VARCHAR,date DATE,open DOUBLE,high DOUBLE,low DOUBLE,close DOUBLE,volume DOUBLE)')
                con.execute("INSERT INTO raw_kline_daily VALUES ('000001.SZ','2026-10-23',10,11,9,10,100),('000002.SZ','2026-10-20',10,11,9,10,100)")
                con.execute('CREATE TABLE raw_adjustment_events(thscode VARCHAR,ex_date DATE,dividend_per_share DOUBLE,per_share_bonus DOUBLE,rights_ratio DOUBLE,rights_price DOUBLE)')
            symbols = root/'symbols.json'
            symbols.write_text(json.dumps(dict(ok=True,meta=dict(truncated=False,source='remote',count=1),data=dict(item=[dict(ticker='000001',exchange='SZ',thscode='000001.SZ',name='test')]))))
            report = export(source,symbols,root/'qfq.sqlite','2026-10-23')
            self.assertEqual(report['stocks_with_history'],1)
            self.assertEqual(report['provider_no_history_stocks'],0)
            with duckdb.connect(str(source)) as con:
                con.execute("UPDATE raw_kline_daily SET date='2026-10-23' WHERE thscode='000002.SZ'")
            with self.assertRaisesRegex(ValueError,'raw_security_not_in_remote_directory'):
                export(source,symbols,root/'rejected.sqlite','2026-10-23')

    def test_actions_keep_dates_gaps_and_real_prices(self):
        rows=[('2026-01-01',10.,12.,9.,11.,100.),('2026-01-05',8.,9.,7.,8.,120.),('2026-01-08',6.,7.,5.,6.,150.)]
        events=[('2026-01-03',1.,.5,0.,0.),('2026-01-08',.2,0.,.4,3.)]
        out,pending=affine_prices(rows,events)
        expected=(((10.-1.)/1.5-.2+.4*3.)/1.4)
        self.assertAlmostEqual(out[0][1],expected)
        self.assertAlmostEqual(out[1][1],(8.-.2+.4*3.)/1.4)
        self.assertEqual(out[2],rows[2])
        self.assertEqual([r[0] for r in out],[r[0] for r in rows])
        negative,_=affine_prices(rows,[('2026-01-08',100.,0.,0.,0.)])
        self.assertLess(negative[0][1],0.)
        for bad in [(float('nan'),0.,0.,0.),(0.,0.,.2,None),(-1.,0.,0.,0.)]:
            with self.assertRaises(ValueError):affine_prices(rows,[('2026-01-05',*bad)])
        _,pending=affine_prices(rows,[('2026-01-09',1.,0.,0.,0.)])
        self.assertEqual(pending,['2026-01-09'])
        unchanged,_=affine_prices(rows,[('2007-03-30',0.,-.67335,0.,0.)])
        self.assertEqual(unchanged,rows)


if __name__ == '__main__':unittest.main()
