"""Offline literal fixtures test binding; they are not real provider evidence."""
import copy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

import industry_membership as im
from financial_collector import hithink_industry_spec, _hithink_industry_literal


def literal(cache,spec,rows):
    key=hashlib.sha256(json.dumps(spec,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    folder=Path(cache)/'raw'/key;folder.mkdir(parents=True,exist_ok=True)
    (folder/'request.json').write_text(json.dumps(spec))
    now=datetime.now(ZoneInfo('Asia/Shanghai'))
    response=folder/'response-001.json'
    response.write_text(json.dumps(dict(ok=True,command='index.'+spec['arguments'][0],
        meta=dict(source='remote',truncated=False,count=len(rows)),
        data=dict(timestamp=int(now.timestamp()*1000),item=rows))))
    _,observed,proofs=_hithink_industry_literal(response,spec)
    return dict(response_path=str(response),observed_at=observed.isoformat(),evidence=proofs)


def fixture(root, *, overlap=False):
    root=Path(root);as_of=datetime.now(ZoneInfo('Asia/Shanghai')).date().isoformat()
    manifest=dict(as_of=as_of,dataset=dict(catalogue=[dict(symbol='000001',name='offline A',exchange='SZ'),
        dict(symbol='600001',name='offline B',exchange='SH'),dict(symbol='000002',name='unknown',exchange='SZ')]))
    catalogue=literal(root,hithink_industry_spec(as_of),[
        dict(thscode='881121.TI',name='半导体'),dict(thscode='881155.TI',name='银行'),
        dict(thscode='881272.TI',name='软件开发'),dict(thscode='884287.TI',name='数字芯片设计')])
    a=literal(root,hithink_industry_spec(as_of,'881121.TI'),[dict(thscode='000001.SZ',ticker='000001',name='offline A')])
    b=literal(root,hithink_industry_spec(as_of,'881155.TI'),[dict(thscode='000001.SZ' if overlap else '600001.SH',ticker='000001' if overlap else '600001',name='offline B')])
    _,digest=im._universe(manifest)
    document=dict(kind=im.KIND,as_of=as_of,catalogue_identity_sha256=digest,catalogue=catalogue,
        groups=[dict(a,index='881121.TI',name='半导体'),dict(b,index='881155.TI',name='银行')])
    output=root/'industries.json';output.write_text(json.dumps(document));return manifest,document,output


class IndustryMembershipTests(unittest.TestCase):
    def test_exact_member_scope_categories_and_missing_are_distinct(self):
        with tempfile.TemporaryDirectory() as root:
            manifest,document,path=fixture(root);result=im.inspect_industries(manifest,path)
            self.assertEqual(result['status'],'partial')
            self.assertEqual(set(result['mapping']),{'000001','600001'})
            self.assertEqual(result['mapping']['000001']['id'],'ths:881121.TI')
            self.assertEqual(result['mapping']['000001']['categories'],['semiconductor'])
            self.assertEqual(result['mapping']['600001']['categories'],[])
            self.assertEqual(result['coverage']['unknown_stocks'],1)
            self.assertEqual(result['coverage']['expected_industries'],3)
            self.assertEqual(result['coverage']['missing_industries'],['ths:881272.TI'])
            self.assertFalse(result['historical_classification_certified'])
            with patch.object(im,'request_file',side_effect=AssertionError('unexpected network')):
                built=im.build_industries(manifest,cache=root,output=path,execute=False)
            self.assertEqual(built['coverage']['mapped_stocks'],2)

    def test_missing_fixture_universe_and_future_binding(self):
        with tempfile.TemporaryDirectory() as root:
            manifest,document,path=fixture(root)
            self.assertEqual(im.inspect_industries(manifest,Path(root)/'missing.json')['mapping'],{})
            self.assertEqual(im.inspect_industries({**manifest,'fixture_scope':'OFFLINE_TEST_ONLY'},path)['mapping'],{})
            changed=copy.deepcopy(manifest);changed['dataset']['catalogue'][0]['exchange']='SH'
            self.assertEqual(set(im.inspect_industries(changed,path)['mapping']),{'600001'})
            changed=copy.deepcopy(manifest);changed['dataset']['catalogue'].append(dict(symbol='000003',exchange='SZ'))
            expanded=im.inspect_industries(changed,path)
            self.assertEqual(set(expanded['mapping']),{'000001','600001'})
            self.assertTrue(expanded['catalogue_snapshot_changed'])
            self.assertEqual(expanded['coverage']['unknown_stocks'],2)
            changed=copy.deepcopy(manifest);changed['as_of']='2000-01-01'
            self.assertEqual(im.inspect_industries(changed,path)['mapping'],{})

    def test_changed_member_only_rejects_affected_group_and_catalogue_rejects_all(self):
        with tempfile.TemporaryDirectory() as root:
            manifest,document,path=fixture(root)
            response=Path(document['groups'][0]['response_path']);original=response.read_bytes()
            response.write_bytes(original+b' ')
            self.assertEqual(set(im.inspect_industries(manifest,path)['mapping']),{'600001'})
            response.write_bytes(original)
            request=response.parent/'request.json';before=request.read_text();request.write_text(before+' ')
            self.assertEqual(set(im.inspect_industries(manifest,path)['mapping']),{'600001'})
            request.write_text(before)
            Path(document['catalogue']['response_path']).write_text('{}')
            self.assertEqual(im.inspect_industries(manifest,path)['mapping'],{})

    def test_ambiguous_membership_duplicate_groups_and_names_are_not_guessed(self):
        with tempfile.TemporaryDirectory() as root:
            manifest,document,path=fixture(root,overlap=True)
            self.assertEqual(im.inspect_industries(manifest,path)['mapping'],{})
            manifest,document,path=fixture(root)
            document['groups'].append(copy.deepcopy(document['groups'][0]));path.write_text(json.dumps(document))
            self.assertEqual(set(im.inspect_industries(manifest,path)['mapping']),{'600001'})
            document['groups']=document['groups'][:2];document['groups'][0]['name']='软件开发';path.write_text(json.dumps(document))
            self.assertEqual(set(im.inspect_industries(manifest,path)['mapping']),{'600001'})

    def test_unconfigured_auth_keeps_real_cached_subset_without_remote_calls(self):
        with tempfile.TemporaryDirectory() as root:
            manifest,document,path=fixture(root)
            with patch.object(im,'_auth_configured',return_value=False),patch.object(im,'request_file',side_effect=AssertionError('auth blocked network')):
                result=im.build_industries(manifest,cache=root,output=path,execute=True)
            self.assertEqual(result['collection_stop']['reason'],'authentication_unconfigured')
            self.assertEqual(result['coverage']['mapped_stocks'],2)

    def test_environment_credential_is_available_but_never_returned_or_logged(self):
        with patch.dict(os.environ,{'HITHINK_FINANCE_API_KEY':self.id()}),patch.object(im.subprocess,'run',side_effect=AssertionError('no stored-profile check needed')):
            self.assertIs(im._auth_configured(),True)


if __name__=='__main__':unittest.main()
