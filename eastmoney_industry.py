"""Eastmoney's actual three-level industry names and board identities.

Stock parent chains come from the official Skills response fields, not name
keywords or a THS/SW crosswalk. Raw requests, responses and capture hashes are
read on every inspection; incomplete stock partitions remain explicit.
"""
import argparse
from collections import Counter, defaultdict
from datetime import date, datetime
import hashlib
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

from financial_collector import EXCHANGES, terminal_failure, write

ROOT = Path(__file__).resolve().parent
DEFAULT_PATH = ROOT/'data/screening/industry-memberships.json'
SOURCE = 'eastmoney_industry_membership'
SYSTEM = '东方财富行业分类'
KIND = 'verified_eastmoney_industry_memberships_v1'
QUOTE_URL = 'https://push2.eastmoney.com/api/qt/clist/get'
MX_URL = 'https://mkapi2.dfcfs.com/finskillshub/api/claw/stock-screen'
FIELDS = {
    1:'010000_RPT_F10_ORG_BASICINFO_BOARD_NAME_1LEVEL_BOARD_NAME_1LEVEL_',
    2:'INDUSTRY',
    3:'010000_RPT_F10_ORG_BASICINFO_BOARD_NAME_3LEVEL_BOARD_NAME_3LEVEL_',
}


def query(prefix=None):
    return 'A股，'+(f'股票代码以{prefix}开头，' if prefix else '')+'东财行业分类一级，东财行业分类二级，东财行业分类三级'


def _ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def _read(proof):
    path=Path(proof['path'])
    if not path.is_absolute() or hashlib.sha256(path.read_bytes()).hexdigest()!=proof['sha256']:
        raise ValueError('eastmoney_industry_evidence_changed')
    return json.loads(path.read_text())


def _capture(record):
    request,response,meta=(_read(record[key])for key in ('request','response','meta'))
    observed=datetime.fromisoformat(meta['observed_at'])
    if (meta['http_status']!=200 or meta['sha256']!=record['response']['sha256']
            or observed.tzinfo is None or observed>datetime.now(ZoneInfo('Asia/Shanghai'))):
        raise ValueError('eastmoney_industry_capture_invalid')
    return request,response,observed.isoformat()


def _directory(record):
    request,document,observed=_capture(record)
    level=record['level'];params=request.get('params',{});value={1:2,2:4,3:8}.get(level)
    if (request.get('url')!=QUOTE_URL or request.get('method')!='GET' or type(level)is not int or value is None
            or params.get('fs')!=f'm:90+s:{value}+f:!50' or document.get('rc')!=0
            or type(params.get('np'))is not int or params.get('np')!=1 or params.get('fltt')!=2 or params.get('invt')!=2
            or params.get('fid')!='f12' or params.get('po')!=1
            or type(params.get('pn'))is not int or params['pn']<1
            or type(params.get('pz'))is not int or not 1<=params['pz']<=100
            or not isinstance(params.get('fields'),str)
            or set(params['fields'].split(','))!={'f12','f13','f14'}):
        raise ValueError('eastmoney_industry_directory_request_mismatch')
    data=document['data'];rows=data['diff']
    if isinstance(rows,dict):rows=list(rows.values())
    if (type(data.get('total'))is not int or data['total']<1 or not isinstance(rows,list)
            or len(rows)!=min(params['pz'],max(0,data['total']-(params['pn']-1)*params['pz']))):
        raise ValueError('eastmoney_industry_directory_invalid')
    for row in rows:
        if (not isinstance(row,dict) or not re.fullmatch(r'BK\d{4}',str(row.get('f12')))
                or row.get('f13')!=90 or not isinstance(row.get('f14'),str) or not row['f14']):
            raise ValueError('eastmoney_industry_directory_identity_invalid')
    return level,params['pn'],params['pz'],data['total'],rows,observed


def _stocks(record, *, allow_partial=False):
    request,document,observed=_capture(record);prefix=record.get('prefix')
    if (request.get('url')!=MX_URL or request.get('method')!='POST'
            or request.get('json')!={'keyword':query(prefix)} or document.get('status')!=0
            or terminal_failure(document,200)):
        raise ValueError('eastmoney_industry_stock_request_mismatch')
    result=document['data']['data']['allResults'];table=result['result'];rows=table['dataList'];total=table['total']
    if (type(total)is not int or total<0 or table.get('totalRecordCount')!=total
            or not isinstance(rows,list) or len(rows)>total or (not allow_partial and len(rows)!=total)):
        raise ValueError('eastmoney_industry_stock_partition_incomplete')
    columns={row['key']:row['title'] for row in table['columns']}
    if any(columns.get(key)!=f'东财行业分类{label}' for label,key in zip(('一级','二级','三级'),FIELDS.values())):
        raise ValueError('eastmoney_industry_stock_columns_mismatch')
    conditions=result['responseConditionList']
    source_total=next((row['stockCount']for row in conditions if row.get('describe')=='证券类型包含A股'),None)
    if type(source_total)is not int or source_total<total:
        raise ValueError('eastmoney_industry_source_total_missing')
    if prefix is not None and (not isinstance(prefix,str) or not re.fullmatch(r'\d{1,6}',prefix)
            or not any(row.get('describe')==f'股票代码以{prefix}开头' and row.get('stockCount')==total for row in conditions)):
        raise ValueError('eastmoney_industry_prefix_not_parsed')
    seen=set()
    for row in rows:
        code=row.get('SECURITY_CODE');exchange=row.get('MARKET_SHORT_NAME')
        if (not isinstance(code,str) or not re.fullmatch(r'\d{6}',code) or code in seen
                or exchange not in ('SH','SZ','BJ') or (prefix is not None and not code.startswith(prefix))):
            raise ValueError('eastmoney_industry_stock_identity_invalid')
        seen.add(code)
    return rows,total,source_total,observed


def _categories(level1,level2):
    if level1=='电子':return ['semiconductor' if level2=='半导体' else 'electronics']
    if level1=='计算机':return ['software' if level2=='软件开发' else 'computer']
    if level1=='通信':return ['communications']
    if level1=='国防军工' and level2=='军工电子Ⅱ':return ['electronics']
    return []


def _empty(count=0,reason='eastmoney_industry_not_available'):
    return dict(source=SOURCE,system=SYSTEM,status='unavailable',mapping={},industries=[],
        errors=[dict(reason=reason)],coverage=dict(catalogue_stocks=count,mapped_stocks=0,
            unknown_stocks=count,available_industries=0,expected_industries=0,missing_industries=[],
            missing_industry_count=0,verified_technology_stocks=0,verified_nontech_stocks=0))


def inspect_industries(manifest,path=None):
    try:
        universe={row['symbol']:EXCHANGES[row['exchange']] for row in manifest['dataset']['catalogue']}
    except (ValueError,TypeError,KeyError):return _empty(reason='eastmoney_stock_catalogue_invalid')
    try:
        document=json.loads(Path(path or DEFAULT_PATH).read_text());as_of=document['as_of']
        if document.get('kind')!=KIND or date.fromisoformat(as_of)>date.fromisoformat(manifest['as_of']):
            raise ValueError('eastmoney_industry_manifest_basis_invalid')
        pages=defaultdict(list)
        for record in document['directory_pages']:
            level,page,size,total,rows,observed=_directory(record);pages[level].append((page,size,total,rows,observed))
        levels={};names={}
        for level in (1,2,3):
            actual=sorted(pages[level]);rows=[row for _,_,_,values,_ in actual for row in values]
            if (not actual or [x[0]for x in actual]!=list(range(1,len(actual)+1))
                    or len({x[1]for x in actual})!=1 or len({x[2]for x in actual})!=1 or len(rows)!=actual[0][2]
                    or len({row['f12']for row in rows})!=len(rows)
                    or len({row['f14']for row in rows})!=len(rows)):
                raise ValueError('eastmoney_industry_directory_pagination_incomplete')
            levels[level]={row['f12']:row['f14']for row in rows};names[level]={row['f14']:row['f12']for row in rows}
    except (ValueError,TypeError,KeyError,OSError,OverflowError)as exc:
        return _empty(len(universe),str(exc)if isinstance(exc,ValueError)else type(exc).__name__)
    mapping={};errors=[];source_rows={};source_totals=set();leaf_chains=defaultdict(set);chunk_prefixes=[];returned_total=0
    records=document.get('stock_chunks',[])
    for record in records:
        try:
            rows,total,source_total,observed=_stocks(record,allow_partial=record.get('prefix')is None)
            prefix=record.get('prefix');chunk_prefixes.append(prefix);source_totals.add(source_total);returned_total+=len(rows)
            overlaps={row['SECURITY_CODE']for row in rows if row['SECURITY_CODE']in source_rows}
            if overlaps:
                for symbol in overlaps:mapping.pop(symbol,None)
                raise ValueError('eastmoney_industry_stock_partitions_overlap')
            for row in rows:
                symbol=row['SECURITY_CODE']
                source_rows[symbol]=row
                if universe.get(symbol)!=row['MARKET_SHORT_NAME']:continue
                labels=[row.get(FIELDS[level])for level in (1,2,3)]
                if not all(label in names[level]for level,label in enumerate(labels,1)):
                    errors.append(dict(symbol=symbol,reason='eastmoney_industry_chain_not_in_directory'));continue
                chain=[dict(id='em:'+names[level][label],name=label,level=level)for level,label in enumerate(labels,1)]
                index=names[3][labels[2]];leaf_chains[index].add(tuple(names[level][label]for level,label in enumerate(labels[:2],1)))
                mapping[symbol]=dict(id='em:'+index,name=labels[2],industry=labels[2],industry_index=index,
                    level=3,source=SOURCE,classification_system=SYSTEM,classification_date=None,
                    observed_at=observed,screening_price_as_of=as_of,categories=_categories(*labels[:2]),
                    parent_name=labels[1],parents=chain[:2],level1=chain[0],level2=chain[1],level3=chain[2],
                    hierarchy_basis='official_per_stock_level1_level2_level3_fields')
        except (ValueError,TypeError,KeyError,OSError,OverflowError)as exc:
            errors.append(dict(prefix=record.get('prefix'),reason=str(exc)if isinstance(exc,ValueError)else type(exc).__name__))
    ambiguous={index for index,chains in leaf_chains.items()if len(chains)>1}
    if ambiguous:
        mapping={symbol:row for symbol,row in mapping.items()if row['industry_index']not in ambiguous}
        errors.append(dict(reason='eastmoney_industry_parent_chain_conflict',indices=sorted(ambiguous)))
    counts=Counter(row['industry_index']for row in mapping.values());industry_facts={row['industry_index']:row for row in mapping.values()}
    industries=[dict(industry_facts[index],count=counts[index])for index in sorted(industry_facts)]
    technology=sum(bool(row['categories'])for row in mapping.values())
    complete=(len(source_totals)==1 and len(source_rows)==next(iter(source_totals))
              and returned_total==len(source_rows) and not errors)
    return dict(source=SOURCE,system=SYSTEM,status='complete'if complete and len(mapping)==len(universe)else'partial',
        mapping=mapping,industries=industries,errors=errors,as_of=as_of,source_complete=complete,
        source_stock_total=next(iter(source_totals))if len(source_totals)==1 else None,
        source_stock_returned=len(source_rows),collection_stop=document.get('collection_stop'),
        missing_industry_details=[dict(id='em:'+index,name=levels[3][index],level=3)
                                  for index in sorted(set(levels[3])-industry_facts.keys())],
        coverage=dict(catalogue_stocks=len(universe),mapped_stocks=len(mapping),unknown_stocks=len(universe)-len(mapping),
            available_industries=len(industries),expected_industries=len(levels[3]),
            missing_industries=['em:'+index for index in sorted(set(levels[3])-industry_facts.keys())],
            missing_industry_count=len(levels[3])-len(industries),verified_technology_stocks=technology,
            verified_nontech_stocks=len(mapping)-technology),historical_classification_certified=False)


def publish_collected(manifest, data_dir, output=None):
    data_dir=Path(data_dir);pages=[]
    for level in (1,2,3):
        for request in sorted(data_dir.glob(f'industry-level{level}-page*.request.json')):
            stem=str(request)[:-len('.request.json')]
            pages.append(dict(level=level,request=_ref(request),response=_ref(stem+'.response.raw'),meta=_ref(stem+'.meta.json')))
    chunks=[];summary_path=data_dir/'mx-full-capture-summary.json'
    if summary_path.exists():
        summary=json.loads(summary_path.read_text())
        for chunk in summary.get('chunks',[]):
            chunks.append(dict(prefix=chunk['prefix'],request=_ref(chunk['request_path']),response=_ref(chunk['response_path']),meta=_ref(chunk['meta_path'])))
        stop=summary.get('stop')
    else:
        chunks=[dict(prefix=None,request=_ref(data_dir/'mx-industry-all.request.json'),
                     response=_ref(data_dir/'mx-industry-all.response.raw'),meta=_ref(data_dir/'mx-industry-all.meta.json'))];stop=None
    document=dict(kind=KIND,as_of=manifest['as_of'],source=SOURCE,system=SYSTEM,
                  directory_pages=pages,stock_chunks=chunks,collection_stop=stop)
    destination=Path(output or DEFAULT_PATH);destination.parent.mkdir(parents=True,exist_ok=True);write(destination,document)
    result=inspect_industries(manifest,destination)
    return {key:result[key]for key in ('source','system','status','coverage','errors','source_complete','source_stock_total','source_stock_returned')}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Publish captured official Eastmoney three-level industries')
    parser.add_argument('--manifest',type=Path,default=ROOT/'data/screening/verified-inputs.json')
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=DEFAULT_PATH)
    args=parser.parse_args();print(json.dumps(publish_collected(json.loads(args.manifest.read_text()),args.data_dir,args.output),ensure_ascii=False))
