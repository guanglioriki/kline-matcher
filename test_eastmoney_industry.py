"""Offline protocol fixtures are not real provider authority."""
import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from zoneinfo import ZoneInfo

import eastmoney_industry as em


def capture(root,name,request,response,**fields):
    root=Path(root);request_path=root/(name+'.request.json');response_path=root/(name+'.response.json');meta_path=root/(name+'.meta.json')
    request_path.write_text(json.dumps(request));response_path.write_text(json.dumps(response))
    meta=dict(http_status=200,observed_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
              sha256=hashlib.sha256(response_path.read_bytes()).hexdigest())
    meta_path.write_text(json.dumps(meta))
    return dict(fields,request=em._ref(request_path),response=em._ref(response_path),meta=em._ref(meta_path))


def fixture(root):
    root=Path(root);as_of=datetime.now(ZoneInfo('Asia/Shanghai')).date().isoformat()
    pairs={1:[('BK1201','电子'),('BK1206','银行')],2:[('BK1036','半导体'),('BK1246','国有大型银行Ⅱ')],
           3:[('BK1330','模拟芯片设计'),('BK1370','国有大型银行Ⅲ')]}
    directories=[]
    for level,values in pairs.items():
        params=dict(fs=f'm:90+s:{ {1:2,2:4,3:8}[level]}+f:!50',pn=1,pz=100,np=1,
                    fltt=2,invt=2,fid='f12',po=1,fields='f12,f13,f14')
        response=dict(rc=0,data=dict(total=len(values),diff=[dict(f12=code,f13=90,f14=name)for code,name in values]))
        directories.append(capture(root,'directory'+str(level),dict(url=em.QUOTE_URL,method='GET',params=params),response,level=level))
    chunks=[]
    for prefix,symbol,exchange,labels in [('000','000001','SZ',['电子','半导体','模拟芯片设计']),
                                          ('600','600001','SH',['银行','国有大型银行Ⅱ','国有大型银行Ⅲ'])]:
        row=dict(SECURITY_CODE=symbol,MARKET_SHORT_NAME=exchange,SECURITY_SHORT_NAME='offline'+symbol)
        row.update({em.FIELDS[level]:labels[level-1]for level in (1,2,3)})
        table=dict(total=1,totalRecordCount=1,dataList=[row],columns=[dict(title='东财行业分类'+name,key=em.FIELDS[level])for level,name in [(1,'一级'),(2,'二级'),(3,'三级')]])
        conditions=[dict(describe='证券类型包含A股',stockCount=2),dict(describe=f'股票代码以{prefix}开头',stockCount=1)]
        response=dict(status=0,data=dict(data=dict(allResults=dict(result=table,responseConditionList=conditions))))
        chunks.append(capture(root,'stock'+prefix,dict(url=em.MX_URL,method='POST',json={'keyword':em.query(prefix)}),response,prefix=prefix))
    document=dict(kind=em.KIND,as_of=as_of,directory_pages=directories,stock_chunks=chunks)
    path=root/'manifest.json';path.write_text(json.dumps(document))
    manifest=dict(as_of=as_of,dataset=dict(catalogue=[dict(symbol='000001',exchange='SZ'),dict(symbol='600001',exchange='SH')]))
    return manifest,document,path


class EastmoneyIndustryTests(unittest.TestCase):
    def test_official_per_stock_chain_and_technology_are_exact(self):
        with tempfile.TemporaryDirectory()as root:
            manifest,document,path=fixture(root);result=em.inspect_industries(manifest,path)
            self.assertEqual((result['source'],result['system']),(em.SOURCE,em.SYSTEM))
            self.assertEqual(result['status'],'complete');self.assertTrue(result['source_complete'])
            self.assertEqual(result['source_stock_total'],2);self.assertEqual(result['source_stock_returned'],2)
            fact=result['mapping']['000001']
            self.assertEqual(fact['id'],'em:BK1330');self.assertEqual(fact['categories'],['semiconductor'])
            self.assertEqual(fact['parent_name'],'半导体')
            self.assertEqual([x['name']for x in fact['parents']],['电子','半导体'])
            self.assertEqual(result['mapping']['600001']['categories'],[])
            self.assertEqual(result['coverage']['unknown_stocks'],0)
            self.assertIsNone(fact['classification_date']);self.assertFalse(result['historical_classification_certified'])

    def test_evidence_change_rejects_affected_partition_and_directory_rejects_all(self):
        with tempfile.TemporaryDirectory()as root:
            manifest,document,path=fixture(root);proof=document['stock_chunks'][0]['response'];raw=Path(proof['path']);before=raw.read_bytes();raw.write_bytes(before+b' ')
            result=em.inspect_industries(manifest,path)
            self.assertEqual(set(result['mapping']),{'600001'});self.assertFalse(result['source_complete'])
            raw.write_bytes(before);Path(document['directory_pages'][0]['request']['path']).write_text('{}')
            result=em.inspect_industries(manifest,path)
            self.assertEqual(result['status'],'unavailable');self.assertEqual(result['mapping'],{})
            self.assertEqual(result['source'],em.SOURCE)

    def test_truncation_wrong_prefix_and_source_total_are_not_full_coverage(self):
        with tempfile.TemporaryDirectory()as root:
            manifest,document,path=fixture(root);record=document['stock_chunks'][0]
            response_path=Path(record['response']['path']);response=json.loads(response_path.read_text());table=response['data']['data']['allResults']['result'];table['total']=table['totalRecordCount']=2
            record2=capture(root,'truncated',json.loads(Path(record['request']['path']).read_text()),response,prefix='000')
            document['stock_chunks'][0]=record2;path.write_text(json.dumps(document));result=em.inspect_industries(manifest,path)
            self.assertEqual(set(result['mapping']),{'600001'});self.assertFalse(result['source_complete'])
            response['data']['data']['allResults']['result']['total']=response['data']['data']['allResults']['result']['totalRecordCount']=1
            table['dataList'][0]['SECURITY_CODE']='300001'
            document['stock_chunks'][0]=capture(root,'wrong-prefix',json.loads(Path(record['request']['path']).read_text()),response,prefix='000');path.write_text(json.dumps(document))
            self.assertEqual(set(em.inspect_industries(manifest,path)['mapping']),{'600001'})

    def test_unknown_label_is_not_fuzzy_matched_and_parents_cannot_conflict(self):
        with tempfile.TemporaryDirectory()as root:
            manifest,document,path=fixture(root);record=document['stock_chunks'][0]
            response=json.loads(Path(record['response']['path']).read_text());row=response['data']['data']['allResults']['result']['dataList'][0];row[em.FIELDS[3]]='模拟芯片设计概念'
            document['stock_chunks'][0]=capture(root,'wrong-name',json.loads(Path(record['request']['path']).read_text()),response,prefix='000');path.write_text(json.dumps(document))
            self.assertEqual(set(em.inspect_industries(manifest,path)['mapping']),{'600001'})
            manifest,document,path=fixture(root);record=document['stock_chunks'][1];response=json.loads(Path(record['response']['path']).read_text());row=response['data']['data']['allResults']['result']['dataList'][0];row[em.FIELDS[3]]='模拟芯片设计'
            document['stock_chunks'][1]=capture(root,'wrong-parent',json.loads(Path(record['request']['path']).read_text()),response,prefix='600');path.write_text(json.dumps(document))
            self.assertEqual(em.inspect_industries(manifest,path)['mapping'],{})

    def test_current_catalogue_intersection_preserves_unknown_new_security(self):
        with tempfile.TemporaryDirectory()as root:
            manifest,document,path=fixture(root);manifest['dataset']['catalogue'].append(dict(symbol='000003',exchange='SZ'))
            result=em.inspect_industries(manifest,path)
            self.assertEqual(result['coverage']['mapped_stocks'],2);self.assertEqual(result['coverage']['unknown_stocks'],1)
            self.assertEqual(result['status'],'partial')
            changed=copy.deepcopy(manifest);changed['as_of']='2000-01-01';self.assertEqual(em.inspect_industries(changed,path)['mapping'],{})

    def test_missing_or_legacy_source_never_falls_back_to_ths(self):
        with tempfile.TemporaryDirectory()as root:
            manifest,document,path=fixture(root)
            result=em.inspect_industries(manifest,Path(root)/'missing.json');self.assertEqual(result['source'],em.SOURCE);self.assertEqual(result['mapping'],{})
            document['kind']='verified_ths_industry_memberships_v1';path.write_text(json.dumps(document))
            self.assertEqual(em.inspect_industries(manifest,path)['mapping'],{})

    def test_duplicate_and_conflicting_chunks_make_affected_symbol_unknown(self):
        with tempfile.TemporaryDirectory()as root:
            manifest,document,path=fixture(root)
            document['stock_chunks'].append(copy.deepcopy(document['stock_chunks'][0]));path.write_text(json.dumps(document))
            result=em.inspect_industries(manifest,path)
            self.assertEqual(set(result['mapping']),{'600001'});self.assertFalse(result['source_complete'])
            manifest,document,path=fixture(root);record=document['stock_chunks'][0]
            response=json.loads(Path(record['response']['path']).read_text());row=response['data']['data']['allResults']['result']['dataList'][0]
            row.update({em.FIELDS[1]:'银行',em.FIELDS[2]:'国有大型银行Ⅱ',em.FIELDS[3]:'国有大型银行Ⅲ'})
            document['stock_chunks'].append(capture(root,'conflicting',json.loads(Path(record['request']['path']).read_text()),response,prefix='000'))
            path.write_text(json.dumps(document));result=em.inspect_industries(manifest,path)
            self.assertEqual(set(result['mapping']),{'600001'});self.assertFalse(result['source_complete'])

    def test_directory_request_paging_and_field_contract_cannot_be_relabelled(self):
        for changed in ({'pn':0},{'pn':2},{'pz':1},{'pz':101},{'np':0},{'fields':'f12,f14'}):
            with self.subTest(changed=changed),tempfile.TemporaryDirectory()as root:
                manifest,document,path=fixture(root);record=document['directory_pages'][0]
                request=json.loads(Path(record['request']['path']).read_text());request['params'].update(changed)
                document['directory_pages'][0]=capture(root,'changed-page',request,json.loads(Path(record['response']['path']).read_text()),level=1)
                path.write_text(json.dumps(document));result=em.inspect_industries(manifest,path)
                self.assertEqual(result['mapping'],{});self.assertEqual(result['status'],'unavailable')


if __name__=='__main__':unittest.main()
