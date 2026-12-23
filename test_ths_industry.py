"""Finite synthetic provider contracts; no network, market DB or real cache writes."""
import copy
from datetime import datetime,timedelta
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

sys.path.insert(0,str(Path(__file__).resolve().parent))
import financial_collector as C


def literals():
    now=datetime.now(ZoneInfo('Asia/Shanghai'))-timedelta(minutes=1)
    asof=now.date().isoformat();stamp=int(now.timestamp()*1000)
    catalogue=[dict(thscode=code,name=name) for code,(name,_) in C.THS_TECH_INDUSTRIES.items()]
    member=[dict(thscode='688981.SH',ticker='688981',name='synthetic company')]
    def envelope(command,rows):
        return dict(ok=True,command=command,data=dict(item=rows,timestamp=stamp),
            meta=dict(source='remote',truncated=False,count=len(rows),request_id='synthetic-readonly-control'))
    return asof,envelope('index.catalog',catalogue),envelope('index.constituents',member)


def store(cache,spec,document):
    key=hashlib.sha256(json.dumps(spec,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    folder=cache/'raw'/key;folder.mkdir(parents=True,exist_ok=True)
    C.write(folder/'request.json',spec);C.write(folder/'response-001.json',document)
    return folder/'response-001.json'


def ma_universe(root,asof):
    end=datetime.fromisoformat(asof).date()
    days=[(end-timedelta(days=59-i)).isoformat() for i in range(60)]
    close=[100+i for i in range(60)];prices=[[v,v+1,v-1,v] for v in close]
    means=[sum(close[-n:])/n for n in (5,10,20,60)]
    rows=[dict(symbol=code[:6],exchange=code[7:],name='synthetic',dates=days,ohlc=prices,MA5_10_20_60=means)
          for code in ('688981.SH','600036.SH')]
    path=root/'ma.json';C.write(path,dict(as_of=asof,candidates=rows));return path


class THSIndustryTests(unittest.TestCase):
    def test_bound_industry_literal_identity_time_and_unknown_absence(self):
        asof,cat,members=literals()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);cp=store(root,C.hithink_industry_spec(asof),cat)
            mp=store(root,C.hithink_industry_spec(asof,'881121.TI'),members)
            fact=C.hithink_ths_industry_fact(cp,mp,'881121.TI','688981.SH',asof)
            row=dict(symbol='688981',thscode='688981.SH',technology_main_business=fact)
            self.assertTrue(C.current_industry(row,'688981.SH',asof))
            moved=(root/'raw').rename(root/'relocated')
            (root/'raw').symlink_to(moved,target_is_directory=True)
            self.assertTrue(C.current_industry(row,'688981.SH',asof))
            self.assertEqual(fact['categories'],['semiconductor'])
            self.assertIsNone(fact['classification_date'])
            self.assertEqual(fact['screening_price_as_of'],asof)
            self.assertIsNone(C.hithink_ths_industry_fact(cp,mp,'881121.TI','600036.SH',asof))
            for alter in (
                lambda d:d.update(ok=False), lambda d:d.update(command='index.catalog'),
                lambda d:d['meta'].update(truncated=True),lambda d:d['meta'].update(count=True),
                lambda d:d['meta'].update(source='local'),
                lambda d:d['data']['item'][0].update(ticker='600036'),
                lambda d:d['data']['item'].append(copy.deepcopy(d['data']['item'][0])),
                lambda d:d['data'].update(timestamp=d['data']['timestamp']+86400000),
                lambda d:d['data'].update(timestamp=10**50),
            ):
                bad=copy.deepcopy(members);alter(bad);C.write(mp,bad)
                with self.assertRaises(ValueError):C.hithink_ths_industry_fact(cp,mp,'881121.TI','688981.SH',asof)
            C.write(mp,members)
            forged=copy.deepcopy(row);forged['technology_main_business']['categories']=['software']
            self.assertFalse(C.current_industry(forged,'688981.SH',asof))
            C.write(mp.parent/'request.json',C.hithink_industry_spec(asof,'881272.TI'))
            self.assertFalse(C.current_industry(row,'688981.SH',asof))
            C.write(mp.parent/'request.json',C.hithink_industry_spec(asof,'881121.TI'))
            wrong=copy.deepcopy(cat);wrong['data']['item'][0]['name']='半导体概念';C.write(cp,wrong)
            with self.assertRaises(ValueError):C.hithink_ths_industry_fact(cp,mp,'881121.TI','688981.SH',asof)

    def test_reparse_is_source_separate_and_does_not_relabel_financial_facts(self):
        asof,cat,members=literals()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);universe=ma_universe(root,asof);cache=root/'cache'
            store(cache,C.hithink_industry_spec(asof),cat)
            store(cache,C.hithink_industry_spec(asof,'881121.TI'),members)
            previous=dict(classification_source='eastmoney_primary_industry_f127',eligible=True,categories=['software'])
            C.write(cache/'financial-cache.json',dict(kind='verified_screening_inputs_v1',as_of=asof,
                universe_sha256=C.digest(universe),financial_records={'600036':dict(symbol='600036',thscode='600036.SH',
                    net_profit=-1,technology_main_business=copy.deepcopy(previous))}))
            with patch.object(C.subprocess,'run',side_effect=AssertionError('network forbidden')):
                report=C.collect_ths_industry(cache,universe,asof,reparse_only=True,limit_industries=1)
            rows=json.loads((cache/'financial-cache.json').read_text())['financial_records']
            self.assertEqual((report['verified_eligible'],report['unknown'],report['verified_nontech']),(1,1,0))
            self.assertFalse(report['coverage_complete'])
            self.assertTrue(C.current_industry(rows['688981'],'688981.SH',asof))
            self.assertIsNone(rows['600036']['technology_main_business'])
            self.assertEqual(rows['600036']['net_profit'],-1)
            self.assertEqual(rows['600036']['industry_source_facts'][previous['classification_source']],previous)

    def test_same_provider_stop_and_index_only_transport(self):
        asof,cat,members=literals()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);universe=ma_universe(root,asof);cache=root/'cache'
            store(cache,dict(provider='mx_data',as_of=asof,query='synthetic stopped MX'),dict(error=dict(code=112)))
            calls=[]
            def run(args,**kwargs):
                calls.append(args)
                self.assertEqual(args[:2],['hithink-finance','index'])
                C.write(Path(args[args.index('--output')+1]),cat if args[2]=='catalog' else members)
                return type('Result',(),dict(returncode=0,stderr='',stdout=''))()
            with patch.object(C.subprocess,'run',side_effect=run):
                report=C.collect_ths_industry(cache,universe,asof,execute=True,limit_industries=1)
            self.assertEqual(len(calls),2);self.assertEqual(report['verified_eligible'],1)
            # A terminal from the same Hithink credentials blocks before any new API.
            store(cache,dict(provider='hithink',as_of=asof,arguments=['income','--thscode','000001.SZ']),
                dict(ok=False,error=dict(code=403)))
            with patch.object(C.subprocess,'run',side_effect=AssertionError('same-provider stop bypassed')):
                with self.assertRaises(C.CollectionStopped):
                    C.collect_ths_industry(cache,universe,asof,execute=True,limit_industries=1)
            # Fresh transport 429 stops at catalogue, with no constituent request.
            calls.clear()
            def limited(args,**kwargs):
                calls.append(args);C.write(Path(args[args.index('--output')+1]),dict(ok=False,error=dict(code=429)))
                return type('Result',(),dict(returncode=1,stderr='',stdout=''))()
            with patch.object(C.subprocess,'run',side_effect=limited):
                with self.assertRaises(C.CollectionStopped):
                    C.collect_ths_industry(root/'limited',universe,asof,execute=True,limit_industries=1)
            self.assertEqual(len(calls),1)


if __name__=='__main__':unittest.main()
