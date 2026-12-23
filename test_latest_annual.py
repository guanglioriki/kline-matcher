import copy
from datetime import date,timedelta
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import screening_jobs as sj
from test_screening_jobs import fixture


class LatestAnnualTests(unittest.TestCase):
    def test_actual_annual_directory_and_conservative_report_age(self):
        with tempfile.TemporaryDirectory() as temp:
            path,manifest,db=fixture(temp)
            original=manifest['financial_records']['000001']
            def reading(as_of,period,published,pairs):
                row=copy.deepcopy(original)
                row.update(verified_as_of=as_of,st_as_of=as_of,latest_directory_as_of=as_of,
                           report_period=period,published_on=published,latest_directory_report_period=period)
                row['latest_directory'].update(as_of=as_of,latest_report_period=period,
                    report_periods=[p for p,d in pairs],report_dates=[d for p,d in pairs])
                return row
            # Provider has ACTUALLY disclosed the2026 annual report.2025 audit
            # is no longer the latest audit, regardless of an old pass flag.
            as_of='2027-07-01'
            current=reading(as_of,'2027-03-31','2027-05-15',[
                ('2027-03-31','2027-05-15'),('2026-12-31','2027-04-20'),('2025-12-31','2026-04-15')])
            state,reason=sj._risk(current,as_of,{},'000001.SZ')
            self.assertEqual((state,reason),('unknown','latest_annual_audit_period_missing'))
            current.update(audit_report_period='2026-12-31',audit_published_on='2027-04-20')
            self.assertEqual(sj._risk(current,as_of,{},'000001.SZ')[0],'clear')
            # A future actual report date is not a disclosure as of today.
            as_of='2027-03-20'
            future=reading(as_of,'2026-09-30','2026-10-25',[
                ('2026-09-30','2026-10-25'),('2026-12-31','2027-04-20'),('2025-12-31','2026-04-15')])
            self.assertEqual(sj._latest_disclosed_annual(future,as_of,{},'000001.SZ'),'2025-12-31')
            self.assertEqual(sj._risk(future,as_of,{},'000001.SZ')[0],'clear')
            future['audit_report_period']='2026-12-31'
            self.assertEqual(sj._risk(future,as_of,{},'000001.SZ')[0],'unknown')
            # No actual annual directory cannot inherit a year from wall time.
            absent=reading('2026-10-19','2026-06-30','2026-08-20', [('2026-06-30','2026-08-20')])
            self.assertEqual(sj._risk(absent,'2026-10-19',{},'000001.SZ')[0],'unknown')
            wrong=copy.deepcopy(current);wrong['latest_directory']['thscode']='000002.SZ'
            self.assertEqual(sj._risk(wrong,'2027-07-01',{},'000001.SZ')[0],'unknown')
            # Latest actual audit also governs partial known-negative audit
            # classification. An older negative opinion is not current proof.
            old_bad=reading('2027-07-01','2027-03-31','2027-05-15',[
                ('2027-03-31','2027-05-15'),('2026-12-31','2027-04-20'),('2025-12-31','2026-04-15')])
            old_bad.update(period_status='incomplete',annual_audit_opinion='保留意见')
            proof=old_bad['evidence'][0]
            old_bad['facts']={
                'audit':dict(value='保留意见',thscode='000001.SZ',as_of='2027-07-01',report_period='2025-12-31',evidence=proof),
                'audit_disclosure':dict(value=old_bad['audit_published_on'],thscode='000001.SZ',as_of='2027-07-01',report_period='2025-12-31',evidence=proof)}
            self.assertEqual(sj._risk(old_bad,'2027-07-01',{},'000001.SZ')[0],'unknown')
            old_bad['audit_report_period']='2026-12-31';old_bad['audit_published_on']='2027-04-20'
            for key in old_bad['facts']:old_bad['facts'][key]['report_period']='2026-12-31'
            old_bad['facts']['audit_disclosure']['value']='2027-04-20'
            self.assertEqual(sj._risk(old_bad,'2027-07-01',{},'000001.SZ'),('excluded','nonstandard_annual_audit'))
            #240 is an explicit conservative data freshness budget, not a
            # legal deadline or a year-minus-one annual guess. Boundary inclusive.
            for age,expected in ((240,'clear'),(241,'unknown')):
                day=(date(2026,6,30)+timedelta(days=age)).isoformat()
                row=reading(day,'2026-06-30','2026-08-20',[
                    ('2026-06-30','2026-08-20'),('2025-12-31','2026-04-15')])
                self.assertEqual(sj._risk(row,day,{},'000001.SZ')[0],expected)
            stale=reading('2029-10-19','2026-06-30','2026-08-20',[
                ('2026-06-30','2026-08-20'),('2025-12-31','2026-04-15')])
            self.assertEqual(sj._risk(stale,'2029-10-19',{},'000001.SZ'),('unknown','financial_report_stale_over_240_days'))
            stale.update(period_status='incomplete',published_on=None,revenue_yoy_pct=-4.)
            stale['facts']={'revenue_yoy_pct':dict(value=-4.,thscode='000001.SZ',as_of='2029-10-19',report_period='2026-06-30',evidence=stale['evidence'][0])}
            self.assertEqual(sj._risk(stale,'2029-10-19',{},'000001.SZ'),('unknown','financial_report_stale_over_240_days'))


if __name__=='__main__':unittest.main(verbosity=2)
