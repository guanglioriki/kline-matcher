"""Explicit, later industry-only recovery; all provider calls are offline stubs."""
import contextlib,copy,io,json,os,tempfile,time,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import financial_collector as C

FIXTURE=Path(__file__).resolve().parent/'tests/fixtures/financial'
ASOF='2026-10-19'

class FrequencyRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(C.os.environ, {'MX_DATA_PATH': 'mock_mx_data.py'}))
        C._MX_LAST_COMPLETION=None

    @staticmethod
    def attempt(cache,query,body,when,provider='mx_data',asof=ASOF):
        spec=dict(provider=provider,as_of=asof,query=query)
        key=C.hashlib.sha256(json.dumps(spec,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        folder=cache/'raw'/key;C.write(folder/'request.json',spec)
        path=folder/'response-001.json';C.write(path,body);os.utime(path,ns=(when,when))
        return path,spec

    def cache(self,root):
        cache=root/'cache';base=time.time_ns()-10_000_000_000
        limited=json.loads((FIXTURE/'mx-rate-limit-112.json').read_text())
        success=json.loads((FIXTURE/'mx-success.json').read_text())
        old=[self.attempt(cache,'synthetic old finance '+str(i),limited,base-i-1)for i in range(2)]
        path,spec=self.attempt(cache,'synthetic completed explicit probe',success,base)
        C.write(cache/'terminal-probe.json',dict(status='single_probe_response_saved',automatic_bulk_resume=False,
            response_path=str(path.resolve()),response_sha256=C.digest(path)))
        return cache,old,path

    @staticmethod
    def universe(root):
        from datetime import date,timedelta
        days=[(date.fromisoformat(ASOF)-timedelta(days=59-i)).isoformat()for i in range(60)]
        rows=[dict(symbol='688981',exchange='SSE',dates=days,ohlc=[[4,5,3,4]]*60,MA5_10_20_60=[4,3,2,1])]
        path=root/'universe.json';C.write(path,dict(as_of=ASOF,candidates=rows));return path

    def test_explicit_industry_run_recovers_old_keys_without_financial_or_bulk_probe(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);cache,old,probe=self.cache(root);universe=self.universe(root)
            self.assertIsNotNone(C.cached_terminal(cache,ASOF))
            success=json.loads((FIXTURE/'mx-success.json').read_text());calls=[]
            def query(text):
                calls.append(text);self.assertIn('申万一级',text);return success
            module=SimpleNamespace(MXData=lambda:SimpleNamespace(query=query));loader=SimpleNamespace(loader=SimpleNamespace(exec_module=lambda module:None))
            args=['collector','--universe',str(universe),'--cache-dir',str(cache),'--as-of',ASOF,'--execute','--include-industry','--industry-all-ma','--resume-after-probe','--limit-batches','1']
            with patch.object(C.importlib.util,'spec_from_file_location',return_value=loader),patch.object(C.importlib.util,'module_from_spec',return_value=module),patch.object(C.subprocess,'run',side_effect=AssertionError('industry must not query financial endpoints')),patch('sys.argv',args),contextlib.redirect_stdout(io.StringIO()):C.main()
            self.assertEqual(len(calls),1)
            receipt=json.loads((cache/'frequency-recovery.json').read_text());self.assertEqual(len(receipt['acknowledged_112']),2)
            self.assertFalse(receipt['automatic_bulk_resume'])
            self.assertIsNone(C.cached_terminal(cache,ASOF,allow_frequency_recovery=True))
            # Persistent receipt alone cannot unlock an unrelated ordinary run.
            self.assertIsNotNone(C.cached_terminal(cache,ASOF))
            with patch.object(C.importlib.util,'spec_from_file_location',side_effect=AssertionError('no normal financial retry')):
                with self.assertRaises(C.CollectionStopped):C.request_file(cache,old[0][1],execute=True)
            for path,_ in old:self.assertEqual(json.loads(path.read_text())['code'],112)
            row=json.loads((cache/'financial-cache.json').read_text())['financial_records']['688981']
            self.assertEqual(row['period_status'],'incomplete');self.assertNotIn('net_profit',row)

    def test_bad_or_empty_or_transport_failed_probe_never_releases(self):
        for change in ('sha','empty','wrapper','probe429','probe401','equal-time','wrong-provider','wrong-date',
                       'probe-list','probe-null','snapshot-null','snapshot-string','snapshot-dict','snapshot-member'):
            with self.subTest(change=change),tempfile.TemporaryDirectory() as temp:
                cache,old,probe=self.cache(Path(temp));meta=cache/'terminal-probe.json';doc=json.loads(meta.read_text())
                if change=='sha':doc['response_sha256']='0'*64
                elif change in ('empty','wrapper'):
                    body=json.loads(probe.read_text())
                    if change=='empty':body['data']['data']['searchDataResultDTO']['dataTableDTOList']=[]
                    else:body={'success':True,'status':0,'code':0,'data':{'status':0,'code':0}}
                    C.write(probe,body);doc['response_sha256']=C.digest(probe)
                elif change in ('probe401','probe429'):C.write(probe.with_suffix('.transport.json'),{'http_status':int(change[5:])})
                elif change=='equal-time':os.utime(old[0][0],ns=(probe.stat().st_mtime_ns,probe.stat().st_mtime_ns))
                elif change.startswith('snapshot'):
                    doc['preceding_frequency_attempts']={'snapshot-null':None,'snapshot-string':'bad','snapshot-dict':{},'snapshot-member':[None]}[change]
                elif change.startswith('probe-'):
                    doc=[] if change=='probe-list' else None
                else:
                    path=probe.parent/'request.json';spec=json.loads(path.read_text());spec['provider'if change=='wrong-provider'else'as_of']='hithink'if change=='wrong-provider'else'2026-10-18';C.write(path,spec)
                C.write(meta,doc)
                with self.assertRaises((ValueError,KeyError)):C.resume_frequency_after_probe(cache,ASOF)
                self.assertFalse((cache/'frequency-recovery.json').exists())
                self.assertIsNotNone(C.cached_terminal(cache,ASOF,allow_frequency_recovery=True))

    def test_only_exact_old_112_can_be_retried_and_new_limits_stop(self):
        with tempfile.TemporaryDirectory() as temp:
            cache,old,probe=self.cache(Path(temp));C.resume_frequency_after_probe(cache,ASOF)
            success=json.loads((FIXTURE/'mx-success.json').read_text());calls=[]
            module=SimpleNamespace(MXData=lambda:SimpleNamespace(query=lambda text:(calls.append(text)or success)));loader=SimpleNamespace(loader=SimpleNamespace(exec_module=lambda module:None))
            with patch.object(C.importlib.util,'spec_from_file_location',return_value=loader),patch.object(C.importlib.util,'module_from_spec',return_value=module):
                new=C.request_file(cache,old[0][1],execute=True,allow_frequency_recovery=True)
            self.assertEqual(len(calls),1);self.assertEqual(new.name,'response-002.json')
            self.assertEqual(json.loads(old[0][0].read_text())['code'],112)
            # Exact old112 gains a429 transport sidecar: receipt invalid, no retry.
            C.write(old[1][0].with_suffix('.transport.json'),{'http_status':429})
            with patch.object(C.importlib.util,'spec_from_file_location',side_effect=AssertionError('no retry of new429')):
                with self.assertRaises(C.CollectionStopped):C.request_file(cache,old[1][1],execute=True,allow_frequency_recovery=True)
        for provider,code in [('mx_data',112),('mx_data',113),('mx_data',429),('mx_data',401),('hithink',112)]:
            with self.subTest(provider=provider,code=code),tempfile.TemporaryDirectory() as temp:
                cache,old,probe=self.cache(Path(temp));C.resume_frequency_after_probe(cache,ASOF)
                path,spec=self.attempt(cache,'new terminal',{'success':False,'code':code,'status':code},time.time_ns(),provider=provider)
                got=C.cached_terminal(cache,ASOF,allow_frequency_recovery=True);self.assertIsNotNone(got);self.assertEqual(got[0],path)
        with tempfile.TemporaryDirectory() as temp:
            cache,old,probe=self.cache(Path(temp));C.resume_frequency_after_probe(cache,ASOF)
            old[0][0].write_text(old[0][0].read_text()+' ')
            self.assertIsNotNone(C.cached_terminal(cache,ASOF,allow_frequency_recovery=True))
        for bad in (None,[],{},dict(acknowledged_112=[None])):
            with self.subTest(receipt=bad),tempfile.TemporaryDirectory() as temp:
                cache,old,probe=self.cache(Path(temp));C.resume_frequency_after_probe(cache,ASOF)
                C.write(cache/'frequency-recovery.json',bad)
                self.assertEqual(C.acknowledged_frequency_attempts(cache,ASOF),set())
        with tempfile.TemporaryDirectory() as temp:
            cache,old,probe=self.cache(Path(temp));receipt=C.resume_frequency_after_probe(cache,ASOF)
            path,spec=self.attempt(cache,'new112 with forged receipt time',{'success':False,'code':112,'status':112},time.time_ns())
            receipt['acknowledged_112'].append(dict(response_path=str(path),response_sha256=C.digest(path),
                response_mtime_ns=probe.stat().st_mtime_ns-1,request_sha256=C.digest(path.parent/'request.json')))
            C.write(cache/'frequency-recovery.json',receipt)
            self.assertEqual(C.acknowledged_frequency_attempts(cache,ASOF),set())

    def test_probe_json_time_cannot_ack_a_limit_after_the_actual_success_raw(self):
        with tempfile.TemporaryDirectory() as temp:
            cache,old,probe=self.cache(Path(temp));receipt=C.resume_frequency_after_probe(cache,ASOF)
            raw_time=probe.stat().st_mtime_ns
            path,spec=self.attempt(cache,'112 after successful raw',{'success':False,'code':112,'status':112},raw_time+1)
            meta=cache/'terminal-probe.json';doc=json.loads(meta.read_text())
            doc.update(observed_at_ns=raw_time+10000,preceding_frequency_attempts=[
                dict(response_path=str(p),response_sha256=C.digest(p))for p in [*(p for p,_ in old),path]])
            C.write(meta,doc)
            with self.assertRaises(ValueError):C.resume_frequency_after_probe(cache,ASOF)
            # Consumption independently checks the actual raw chronology too.
            receipt.update(probe_sha256=C.digest(meta),probe_observed_at_ns=doc['observed_at_ns'])
            receipt['acknowledged_112'].append(dict(response_path=str(path),response_sha256=C.digest(path),
                response_mtime_ns=path.stat().st_mtime_ns,request_sha256=C.digest(path.parent/'request.json')))
            C.write(cache/'frequency-recovery.json',receipt)
            self.assertEqual(C.acknowledged_frequency_attempts(cache,ASOF),set())


if __name__=='__main__':unittest.main()
