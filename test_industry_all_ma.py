"""Synthetic industry-only controls; no transport or public database access."""
import contextlib
import copy
from datetime import date,timedelta
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import financial_collector as C

FIXTURE=Path(__file__).resolve().parent/'tests/fixtures/financial'


def industry_literal():
    document=json.loads((FIXTURE/'mx-success.json').read_text());document['synthetic_control']=True
    originals=document['data']['data']['searchDataResultDTO']['dataTableDTOList'];tables=[]
    for original,value in ((originals[0],'电子'),(originals[1],'计算机')):
        table=copy.deepcopy(original);key='synthetic_sw1'
        table['rawTable']={key:[value],'headName':['2026-10-19']}
        table['nameMap']={key:'申万一级行业'}
        table['fieldSet']=[dict(returnCode=key,returnName='申万一级行业',returnSourceName='申万一级行业')]
        tables.append(table)
    document['data']['data']['searchDataResultDTO']['dataTableDTOList']=tables
    return document


def f9_industry_literal(code, hierarchy, entered):
    """Literal F9 layout observed in four saved MX replies; public values only."""
    document=industry_literal()
    table=dict(code=code,dataTableType='F10_TABLE',dataTypeEnum='F9',frontendEntityCode=code,
        frontendTitle='当前所属行业',entityTagDTOList=[dict(secuCode=code[:6],marketChar=code[6:])],
        rawTable={'headName':['所属行业名称','进入日期'],'3':[hierarchy,entered]},
        nameMap={'3':'申万行业分类(2021)'},indicatorLimited=False,excelTimeTruncate=False,
        summaryTips={'periodicalReport':None},fieldSet=[dict(returnCode='RPT_STOCKF9_INDUSTRY',
            returnName='股票F9_所属行业(新)',startDate='2026-10-19 00:00:00',endDate='2026-10-19 00:00:00',
            fuzzy=True,returnSourceCode='INDUSTRY_TYPE,INDUSTRY_NAME,ENTRY_DATE,OUT_DATE')])
    document['data']['data']['searchDataResultDTO']['dataTableDTOList']=[table]
    return document


class AllMAIndustryTests(unittest.TestCase):
    def test_f9_current_industry_keeps_snapshot_and_actual_entry_dates_distinct(self):
        with tempfile.TemporaryDirectory(prefix='f9-industry-layout-') as directory:
            root=Path(directory);raw=root/'response.json';request=root/'request.json';asof='2026-10-19'
            examples=[('300746.SZ','建筑装饰-工程咨询服务Ⅱ-工程咨询服务Ⅲ','2021-07-30'),
                      ('002332.SZ','医药生物-化学制药-原料药','2022-07-29'),
                      ('001318.SZ','食品饮料-饮料乳品-乳品','2022-04-29'),
                      ('300299.SZ','传媒-游戏Ⅱ-游戏Ⅲ','2021-07-30')]
            for code,hierarchy,entered in examples:
                C.write(request,dict(provider='mx_data',as_of=asof,query=f'{code}截至{asof}当前所属行业'))
                C.write(raw,f9_industry_literal(code,hierarchy,entered));facts={}
                for level,value in enumerate(hierarchy.split('-'),1):
                    item=C.mx_fact(raw,C.mx_tables(raw),code,f'industry_sw{level}',asof,asof)
                    self.assertIsNotNone(item);self.assertEqual(item['value'],value)
                    self.assertEqual(item['classification_snapshot_as_of'],asof)
                    self.assertEqual(item['classification_entry_date'],entered)
                    self.assertEqual(item['classification_level'],level)
                    self.assertTrue(item['raw_path'].endswith('.rawTable["3"][0]'))
                    self.assertTrue(item['entry_date_raw_path'].endswith('.rawTable["3"][1]'))
                    item.update(thscode=code,as_of=asof);facts[f'industry_sw{level}']=item
                tech=C.technology_from_facts(facts,asof)
                self.assertFalse(tech['eligible']);self.assertEqual(tech['classification_date'],entered)
                self.assertEqual(tech['classification_snapshot_as_of'],asof)
                row=dict(symbol=code[:6],thscode=code,technology_main_business=tech)
                self.assertTrue(C.current_industry(row,code,asof))
                self.assertFalse(C.current_industry(row,code,'2026-10-20'))
                bad=copy.deepcopy(row);bad['technology_main_business']['classification_date']=asof
                self.assertFalse(C.current_industry(bad,code,asof))
                bad=copy.deepcopy(row);forged=bad['technology_main_business'];forged['verified_as_of']='2026-10-20'
                forged['classification_snapshot_as_of']='2026-10-20'
                first=forged['facts']['industry_sw1']
                first.update(as_of='2026-10-20',report_period='2026-10-20',classification_snapshot_as_of='2026-10-20')
                self.assertFalse(C.current_industry(bad,code,'2026-10-20'))
                bad=copy.deepcopy(row);forged=bad['technology_main_business'];forged['classification_date']=asof
                forged['facts']['industry_sw1']['classification_entry_date']=asof
                self.assertFalse(C.current_industry(bad,code,asof))
            code,hierarchy,entered=examples[0];original=f9_industry_literal(code,hierarchy,entered)
            C.write(request,dict(provider='mx_data',as_of=asof,query=f'{code}截至{asof}当前所属行业'))
            def rejected(document):
                C.write(raw,document)
                try:item=C.mx_fact(raw,C.mx_tables(raw),code,'industry_sw1',asof,asof)
                except (ValueError,TypeError,KeyError):return
                self.assertIsNone(item)
            changes=[('code','000001.SZ'),('frontendEntityCode','000001.SZ'),('frontendTitle','历史所属行业'),
                     ('entityTagDTOList',[dict(secuCode='000001',marketChar='.SZ')]),
                     ('nameMap',{'3':'证监会行业分类(2012)'}),('rawTable',{'headName':['所属行业名称','进入日期'],'3':[hierarchy,'2026-10-20']}),
                     ('indicatorLimited',True)]
            for key,value in changes:
                changed=copy.deepcopy(original);changed['data']['data']['searchDataResultDTO']['dataTableDTOList'][0][key]=value
                rejected(changed)
            for key,value in [('startDate','2026-10-18 00:00:00'),('fuzzy',False),('returnName','所属行业分类(YY)')]:
                changed=copy.deepcopy(original);changed['data']['data']['searchDataResultDTO']['dataTableDTOList'][0]['fieldSet'][0][key]=value
                rejected(changed)
            changed=copy.deepcopy(original);tables=changed['data']['data']['searchDataResultDTO']['dataTableDTOList']
            tables.append(copy.deepcopy(tables[0]));tables[1]['rawTable']['3'][0]='电子-半导体-集成电路'
            rejected(changed)
            C.write(raw,original);request.unlink()
            with self.assertRaises(ValueError):C.mx_fact(raw,C.mx_tables(raw),code,'industry_sw1',asof,asof)

    def test_unknown_and_bad_finance_ma_get_industry_without_finance_calls_or_limit_bypass(self):
        with tempfile.TemporaryDirectory(prefix='synthetic-all-ma-industry-') as directory:
            root=Path(directory);cache=root/'cache';raw=root/'synthetic-industry.json'
            C.write(raw,industry_literal())
            days=[(date(2026,10,19)-timedelta(days=59-i)).isoformat() for i in range(60)]
            prices=[[10+i*.1,10.2+i*.1,9.9+i*.1,10.1+i*.1] for i in range(60)]
            means=[sum(values[3] for values in prices[-n:])/n for n in (5,10,20,60)]
            rows=[dict(symbol=code,exchange=exchange,dates=days,ohlc=prices,MA5_10_20_60=means) for code,exchange in
                  (('688981','SH'),('002913','SZ'),('600036','SH'),('000001','SZ'))]
            universe=root/'universe.json';C.write(universe,dict(as_of='2026-10-19',candidates=rows,synthetic_control=True))
            def known_tech(code,value):
                first=dict(value=value,thscode=code,as_of='2026-10-19',report_period='2026-10-19',
                           evidence=C.evidence(raw,'synthetic_industry_only_control'))
                return dict(symbol=code[:6],thscode=code,technology_main_business=C.technology_from_facts({'industry_sw1':first},'2026-10-19'))
            negative=dict(symbol='002913',thscode='002913.SZ',verified_as_of='2026-10-19',policy=C.POLICY,
                          period_status='incomplete',revenue_yoy_pct=-5,is_st=True)
            initial=dict(kind='verified_screening_inputs_v1',as_of='2026-10-19',universe_sha256=C.digest(universe),
                financial_records={'002913':negative,'600036':known_tech('600036.SH','银行'),'000001':known_tech('000001.SZ','电子')})
            C.write(cache/'financial-cache.json',initial)
            args=['collector','--universe',str(universe),'--cache-dir',str(cache),'--execute','--include-industry','--industry-all-ma']
            calls=[]
            def only_industry(folder,spec,**kwargs):
                calls.append(spec)
                self.assertEqual(spec['provider'],'mx_data')
                self.assertEqual(spec['as_of'],'2026-10-19')
                self.assertIn('688981.SH',spec['query']);self.assertIn('002913.SZ',spec['query'])
                self.assertNotIn('600036.SH',spec['query']);self.assertNotIn('000001.SZ',spec['query'])
                self.assertNotIn('净利润',spec['query']);return raw
            with patch('sys.argv',args),patch.object(C,'request_file',side_effect=only_industry),patch.object(C.subprocess,'run',side_effect=AssertionError('no finance CLI')),contextlib.redirect_stdout(io.StringIO()):C.main()
            self.assertEqual(len(calls),1)
            result=json.loads((cache/'financial-cache.json').read_text())
            unknown=result['financial_records']['688981'];bad=result['financial_records']['002913']
            self.assertEqual(unknown['period_status'],'incomplete')
            self.assertNotIn('net_profit',unknown);self.assertNotIn('is_st',unknown)
            for key,value in negative.items():self.assertEqual(bad[key],value)
            self.assertTrue(C.current_industry(unknown,'688981.SH','2026-10-19'))
            self.assertTrue(C.current_industry(bad,'002913.SZ','2026-10-19'))
            self.assertEqual(result['universe_sha256'],C.digest(universe))
            # Already verified non-tech and tech both skip. Completed new facts also skip.
            with patch('sys.argv',args),patch.object(C,'request_file',side_effect=AssertionError('no repeat')),contextlib.redirect_stdout(io.StringIO()):C.main()
            # No financial cache is required; a new dated/hash-bound incomplete
            # shell is sufficient for independent industry supplementation.
            fresh=root/'fresh-cache';fresh_args=list(args)
            fresh_args[fresh_args.index('--cache-dir')+1]=str(fresh)
            with patch('sys.argv',fresh_args+['--limit-batches','1']),patch.object(C,'request_file',side_effect=only_industry),patch.object(C.subprocess,'run',side_effect=AssertionError('no finance bootstrap')),contextlib.redirect_stdout(io.StringIO()):C.main()
            bootstrap=json.loads((fresh/'financial-cache.json').read_text())
            self.assertEqual(bootstrap['universe_sha256'],C.digest(universe))
            self.assertEqual(set(bootstrap['financial_records']),{'688981','002913'})
            self.assertTrue(all(row['period_status']=='incomplete' for row in bootstrap['financial_records'].values()))
            forged=copy.deepcopy(unknown);forged['technology_main_business']['facts']['industry_sw1']['thscode']='002913.SZ'
            self.assertFalse(C.current_industry(forged,'688981.SH','2026-10-19'))
            self.assertFalse(C.current_industry(unknown,'688981.SH','2026-10-20'))
            # A cached same-day actual112 still stops before this new industry route.
            spec=dict(provider='mx_data',as_of='2026-10-19',query='synthetic cached terminal')
            key=hashlib.sha256(json.dumps(spec,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
            C.write(cache/'raw'/key/'request.json',spec)
            C.write(cache/'raw'/key/'response-001.json',json.loads((FIXTURE/'mx-rate-limit-112.json').read_text()))
            for command in (args,args+['--retry-failed']):
                with patch('sys.argv',command),patch.object(C,'request_file',side_effect=AssertionError('must stop preflight')):
                    with self.assertRaises(C.CollectionStopped) as caught:C.main()
                self.assertEqual(caught.exception.checkpoint['error_code'],112)
            # A different as-of or changed universe hash is rejected without transport.
            for changed in (dict(result,as_of='2026-10-18'),dict(result,universe_sha256='0'*64)):
                C.write(cache/'financial-cache.json',changed)
                with patch('sys.argv',args),patch.object(C,'request_file',side_effect=AssertionError('no mismatched input')):
                    with self.assertRaises(ValueError):C.main()
            with patch('sys.argv',[arg for arg in args if arg!='--include-industry']),contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):C.main()


if __name__=='__main__':unittest.main()
