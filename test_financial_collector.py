"""Offline synthetic provider controls. No account or market data required."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import financial_collector as C

FIXTURE = Path(__file__).resolve().parent / 'tests/fixtures/financial'


class CollectorTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(C.os.environ, {'MX_DATA_PATH': 'mock_mx_data.py'}))
        C._MX_LAST_COMPLETION=None

    def test_optional_request_parameter_and_cookies_are_redacted(self):
        marker = self.id()
        with patch.dict(C.os.environ, {'EASTMONEY_UT': marker}):
            cleaned = C.redact_error_envelope({'message': 'failed ' + marker, 'ut': marker,
                                                'headers': {'Set-Cookie': 'value', 'Cookie': 'value'}})
        self.assertNotIn(marker, json.dumps(cleaned))
        self.assertEqual(set(cleaned['headers'].values()), {'[REDACTED_SECRET]'})

    def test_quota_auth_stop_preserves_raw_checkpoint_and_no_next_stock(self):
        for doc,status,reason in [({'ok':False,'error':{'code':'FUYAO_113'}},None,'quota'),
                                  ({'ok':False,'error':{'code':'AUTH_API_KEY_MISSING'}},None,'authentication'),
                                  ({'success':False,'data':{'code':403}},None,'authentication'),
                                  ({'code':'RATE_LIMIT'},429,'rate_limit')]:
            failure=C.terminal_failure(doc,status)
            self.assertEqual(failure['reason'],reason)
        self.assertIsNone(C.terminal_failure({'ok':True,'data':{'item':[{'code':113,'net_profit':429}]}}))
        self.assertIsNone(C.terminal_failure({'success':True,'data':{'data':{'responseCode':'500'}}}))
        with tempfile.TemporaryDirectory(prefix='synthetic-quota-stop-') as folder:
            root=Path(folder);universe=root/'universe.json'
            universe.write_text(json.dumps({'candidates':[{'symbol':'688981','exchange':'SSE'},
                {'symbol':'002913','exchange':'SZSE'},{'symbol':'600036','exchange':'SSE'}]}))
            cache=root/'cache';cache.mkdir()
            prior={'kind':'verified_screening_inputs_v1','as_of':'2026-10-19','financial_records':{'prior':{'kept':True}}}
            C.write(cache/'financial-cache.json',prior)
            calls=[]
            def quota_command(args,**kwargs):
                calls.append(args)
                destination=Path(args[args.index('--output')+1])
                C.write(destination,{'ok':False,'error':{'code':'FUYAO_113','category':'upstream','message':'synthetic'}})
                return type('Completed',(),{'returncode':4})()
            with patch.object(C.subprocess,'run',side_effect=quota_command),patch('sys.argv',[
                'collector','--universe',str(universe),'--cache-dir',str(cache),'--execute']):
                with self.assertRaises(C.CollectionStopped):C.main()
            self.assertEqual(len(calls),1)
            self.assertEqual(json.loads((cache/'financial-cache.json').read_text()),prior)
            stopped=json.loads((cache/'collection-stop.json').read_text())
            self.assertEqual(stopped['error_code'],'FUYAO_113')
            self.assertIsNone(stopped['http_status'])
            self.assertEqual(C.digest(stopped['response_path']),stopped['response_sha256'])
            # Cached terminal failure: zero calls without an explicit retry.
            with patch.object(C.subprocess,'run',side_effect=AssertionError('no second request')),patch('sys.argv',[
                'collector','--universe',str(universe),'--cache-dir',str(cache),'--execute']):
                with self.assertRaises(C.CollectionStopped):C.main()
            # Explicit retry gets one new immutable response, then stops again.
            with patch.object(C.subprocess,'run',side_effect=quota_command),patch('sys.argv',[
                'collector','--universe',str(universe),'--cache-dir',str(cache),'--execute','--retry-failed']):
                with self.assertRaises(C.CollectionStopped):C.main()
            self.assertEqual(len(calls),2)
            self.assertEqual(len(list((cache/'raw').glob('*/response-*.json'))),2)

    def test_http_error_status_and_body_code_are_retained(self):
        class FalseHTTPResponse:
            status_code=429
            def __bool__(self): return False
            def json(self): return {'success':False,'code':113,'message':'synthetic quota'}
        class HTTPError(Exception):
            response=FalseHTTPResponse()
        def failed_query(query): raise HTTPError()
        module=SimpleNamespace(MXData=lambda:SimpleNamespace(query=failed_query))
        spec=SimpleNamespace(loader=SimpleNamespace(exec_module=lambda module:None))
        with tempfile.TemporaryDirectory(prefix='synthetic-http-quota-') as folder:
            with patch.object(C.importlib.util,'spec_from_file_location',return_value=spec),patch.object(C.importlib.util,'module_from_spec',return_value=module):
                with self.assertRaises(C.CollectionStopped) as caught:
                    C.request_file(folder,{'provider':'mx_data','as_of':'2026-10-19','query':'synthetic'},execute=True)
            stopped=caught.exception.checkpoint
            self.assertEqual(stopped['http_status'],429)
            self.assertEqual(stopped['error_code'],113)
            self.assertEqual(json.loads(Path(stopped['response_path']).read_text())['code'],113)
            self.assertEqual(json.loads(Path(stopped['response_path']).with_suffix('.transport.json').read_text())['http_status'],429)

    def test_industry_only_uses_two_clear_rows_and_never_financial_calls(self):
        proof=C.evidence(FIXTURE/'mx-success.json','synthetic_financial_cache_control')
        base=dict(policy=C.POLICY,verified_as_of='2026-10-19',period_status='actual_same_period',
            latest_directory_as_of='2026-10-19',latest_directory_report_period='2026-06-30',
            report_period='2026-06-30',published_on='2026-08-28',audit_report_period='2025-12-31',
            audit_published_on='2026-04-29',st_as_of='2026-10-19',revenue_yoy_pct=1,net_profit=1,
            deducted_net_profit=1,holder_equity_total=1,is_st=False,is_star_st=False,
            annual_audit_opinion='standard_unqualified',technology_main_business=None,
            evidence=[proof],latest_directory_evidence=[proof],industry_evidence={})
        rows=[{'symbol':'688981','thscode':'688981.SH'}, {'symbol':'002913','thscode':'002913.SZ'}, {'symbol':'600036','thscode':'600036.SH'}]
        output={'financial_records':{row['symbol']:copy.deepcopy(base) for row in rows}}
        for row in rows:
            record=output['financial_records'][row['symbol']]
            record['thscode']=row['thscode']
            record['latest_directory']=dict(thscode=row['thscode'],as_of='2026-10-19',
                report_periods=['2026-06-30','2025-12-31'],report_dates=['2026-08-28','2026-04-29'],evidence=proof)
        output['financial_records']['600036']['revenue_yoy_pct']=-1
        self.assertTrue(C.needs_technology(output['financial_records']['688981'],'2026-10-19'))
        self.assertFalse(C.needs_technology(output['financial_records']['600036'],'2026-10-19'))
        doc=json.loads((FIXTURE/'mx-success.json').read_text());doc['synthetic_control']=True
        originals=doc['data']['data']['searchDataResultDTO']['dataTableDTOList'];tables=[]
        for original,value in [(originals[0],'电子'),(originals[1],'计算机')]:
            table=copy.deepcopy(original);key='synthetic_sw1'
            table['rawTable']={key:[value],'headName':['2026-10-19']}
            table['nameMap']={key:'申万一级行业'}
            table['fieldSet']=[dict(returnCode=key,returnName='申万一级行业',returnSourceName='申万一级行业')]
            tables.append(table)
        doc['data']['data']['searchDataResultDTO']['dataTableDTOList']=tables
        with tempfile.TemporaryDirectory(prefix='synthetic-industry-only-') as folder:
            root=Path(folder);raw=root/'synthetic-industry.json';raw.write_text(json.dumps(doc))
            args=SimpleNamespace(as_of='2026-10-19',limit_batches=1,execute=True,retry_failed=False)
            calls=[]
            def only_mx(cache,spec,**kwargs):
                self.assertEqual(spec['provider'],'mx_data');calls.append(spec)
                self.assertNotIn('600036',spec['query']);return raw
            with patch.object(C,'request_file',side_effect=only_mx):
                C.collect_industry(root,output,root/'financial-cache.json',rows,args)
            self.assertEqual(len(calls),1)
            for code,category in [('688981','electronics'),('002913','computer')]:
                record=output['financial_records'][code]
                self.assertTrue(record['technology_main_business']['eligible'])
                self.assertEqual(record['technology_main_business']['categories'],[category])
                self.assertEqual(record['period_status'],'actual_same_period')
                self.assertFalse(C.needs_technology(record,'2026-10-19'))
            self.assertIsNone(output['financial_records']['600036']['technology_main_business'])
            missing=copy.deepcopy(output);missing['financial_records']['688981']['technology_main_business']=None
            missing['financial_records']['688981']['evidence']=[dict(proof,sha256='0'*64)]
            self.assertFalse(C.needs_technology(missing['financial_records']['688981'],'2026-10-19'))
            # Undated/future industry data never creates eligibility.
            changed=copy.deepcopy(tables);changed[0]['rawTable']['headName']=['2026-10-20']
            self.assertIsNone(C.mx_fact(raw,changed,'688981.SH','industry_sw1','2026-10-19','2026-10-19'))

    def test_installed_cli_stderr_error_without_output_is_redacted_and_stops(self):
        with tempfile.TemporaryDirectory(prefix='synthetic-stderr-quota-') as folder:
            root=Path(folder);universe=root/'universe.json'
            universe.write_text(json.dumps({'candidates':[{'symbol':'688981','exchange':'SSE'},{'symbol':'002913','exchange':'SZSE'}]}))
            calls=[];fake_secret=self.id()
            def stderr_only(args,**kwargs):
                calls.append(args)
                self.assertFalse(Path(args[args.index('--output')+1]).exists())
                body={'ok':False,'command':'financials.income','error':{'code':'FUYAO_113','category':'upstream',
                      'message':'synthetic quota '+fake_secret,'apiKey':fake_secret},'meta':{'schema_version':'1'}}
                return SimpleNamespace(returncode=4,stdout='',stderr=json.dumps(body))
            args=['collector','--universe',str(universe),'--cache-dir',str(root/'cache'),'--execute']
            with patch.dict(C.os.environ,{'HITHINK_FINANCE_API_KEY':fake_secret}),patch.object(C.subprocess,'run',side_effect=stderr_only),patch('sys.argv',args):
                with self.assertRaises(C.CollectionStopped) as caught:C.main()
            self.assertEqual(len(calls),1)
            checkpoint=caught.exception.checkpoint;raw=Path(checkpoint['response_path'])
            self.assertEqual(checkpoint['error_code'],'FUYAO_113')
            self.assertNotIn(fake_secret,raw.read_text())
            self.assertNotIn(fake_secret,json.dumps(checkpoint))
            self.assertEqual(json.loads(raw.read_text())['error']['apiKey'],'[REDACTED_SECRET]')
            self.assertEqual(json.loads(raw.with_suffix('.transport.json').read_text())['error_envelope_stream'],'stderr')
            with patch.object(C.subprocess,'run',side_effect=AssertionError('no cached retry')),patch('sys.argv',args):
                with self.assertRaises(C.CollectionStopped):C.main()
            with patch.dict(C.os.environ,{'HITHINK_FINANCE_API_KEY':fake_secret}),patch.object(C.subprocess,'run',side_effect=stderr_only),patch('sys.argv',args+['--retry-failed']):
                with self.assertRaises(C.CollectionStopped):C.main()
            self.assertEqual(len(calls),2)
            attempts=[path for path in (root/'cache'/'raw').glob('*/response-*.json') if C.re.fullmatch(r'response-\d+\.json',path.name)]
            self.assertEqual([path.name for path in sorted(attempts)],['response-001.json','response-002.json'])

    def test_112_cached_stop_and_explicit_single_probe(self):
        actual=json.loads((FIXTURE/'mx-rate-limit-112.json').read_text())
        failure=C.terminal_failure(actual)
        self.assertEqual(failure['reason'],'rate_limit')
        self.assertEqual(failure['error_code'],112)
        self.assertEqual(failure['limit_kind'],'provider_frequency_112')
        self.assertIsNone(C.terminal_failure({'ok':True,'data':{'item':[{'code':112,'status':112}]}}))
        with tempfile.TemporaryDirectory(prefix='actual-112-offline-control-') as folder:
            root=Path(folder);cache=root/'cache';spec={'provider':'mx_data','as_of':'2026-10-19','query':'explicit synthetic probe metadata'}
            key=C.hashlib.sha256(json.dumps(spec,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
            target=cache/'raw'/key;target.mkdir(parents=True)
            C.write(target/'request.json',spec)
            (target/'response-001.json').write_bytes((FIXTURE/'mx-rate-limit-112.json').read_bytes())
            universe=root/'universe.json';universe.write_text(json.dumps({'candidates':[{'symbol':'688981','exchange':'SSE'},{'symbol':'002913','exchange':'SZSE'}]}))
            args=['collector','--universe',str(universe),'--cache-dir',str(cache),'--execute']
            with patch.object(C.subprocess,'run',side_effect=AssertionError('no unrelated request')),patch('sys.argv',args):
                with self.assertRaises(C.CollectionStopped):C.main()
            stop=json.loads((cache/'collection-stop.json').read_text())
            self.assertEqual(stop['reason'],'rate_limit');self.assertEqual(stop['reset_scope'],'unknown')
            self.assertIsNone(stop['reset_at']);self.assertFalse(stop['automatic_retry'])
            clock=SimpleNamespace(now=100.0);starts=[];sleeps=[]
            def sleep(seconds):sleeps.append(seconds);clock.now+=seconds
            def limited(query):starts.append(clock.now);clock.now+=2;return actual
            module=SimpleNamespace(MXData=lambda:SimpleNamespace(query=limited))
            loader=SimpleNamespace(loader=SimpleNamespace(exec_module=lambda module:None))
            with patch.object(C.importlib.util,'spec_from_file_location',return_value=loader),patch.object(C.importlib.util,'module_from_spec',return_value=module),patch.object(C.time,'monotonic',side_effect=lambda:clock.now),patch.object(C.time,'sleep',side_effect=sleep),patch.object(C.subprocess,'run',side_effect=AssertionError('no unrelated financial request')),patch('sys.argv',args+['--retry-failed']):
                with self.assertRaises(C.CollectionStopped):C.main()
            self.assertEqual(len(starts),1)
            self.assertEqual(json.loads((target/'response-002.json').read_text())['code'],112)
            success=json.loads((FIXTURE/'mx-success.json').read_text())
            def successful_probe(query):starts.append(clock.now);clock.now+=2;return success
            module.MXData=lambda:SimpleNamespace(query=successful_probe)
            with patch.object(C.importlib.util,'spec_from_file_location',return_value=loader),patch.object(C.importlib.util,'module_from_spec',return_value=module),patch.object(C.time,'monotonic',side_effect=lambda:clock.now),patch.object(C.time,'sleep',side_effect=sleep),patch.object(C.subprocess,'run',side_effect=AssertionError('no automatic full resume')),patch('sys.argv',args+['--retry-failed']),contextlib.redirect_stdout(io.StringIO()):
                C.main()
            self.assertEqual(len(starts),2)
            self.assertEqual(starts,[100.0,107.0]);self.assertEqual(sleeps,[5.0])
            probe=json.loads((cache/'terminal-probe.json').read_text())
            self.assertFalse(probe['automatic_bulk_resume'])

    def test_mx_new_request_spacing_excludes_own_latency_and_skips_cache_hithink(self):
        clock=SimpleNamespace(now=50.0);starts=[];sleeps=[]
        def sleep(seconds):sleeps.append(seconds);clock.now+=seconds
        def query(text):starts.append(clock.now);clock.now+=3;return json.loads((FIXTURE/'mx-success.json').read_text())
        module=SimpleNamespace(MXData=lambda:SimpleNamespace(query=query))
        loader=SimpleNamespace(loader=SimpleNamespace(exec_module=lambda module:None))
        with tempfile.TemporaryDirectory(prefix='offline-mx-spacing-') as folder:
            with patch.object(C.importlib.util,'spec_from_file_location',return_value=loader),patch.object(C.importlib.util,'module_from_spec',return_value=module),patch.object(C.time,'monotonic',side_effect=lambda:clock.now),patch.object(C.time,'sleep',side_effect=sleep):
                first={'provider':'mx_data','as_of':'2026-10-19','query':'synthetic first'}
                second=dict(first,query='synthetic second')
                C.request_file(folder,first,execute=True)
                C.request_file(folder,second,execute=True)
                C.request_file(folder,first,execute=True)
                def hithink(args,**kwargs):
                    Path(args[args.index('--output')+1]).write_text(json.dumps({'ok':True}))
                    return SimpleNamespace(returncode=0,stdout='',stderr='')
                with patch.object(C.subprocess,'run',side_effect=hithink):
                    C.request_file(folder,C.hithink_spec('002913.SZ','income','2026-10-19'),execute=True)
            self.assertEqual(starts,[50.0,58.0])
            self.assertEqual(sleeps,[5.0])


if __name__ == '__main__':
    unittest.main()
