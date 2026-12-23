"""Small synthetic SQLite import gates, not market evidence; writes only a tempfile directory."""
import copy, hashlib, json, sqlite3, subprocess, sys, tempfile
from pathlib import Path
SCRIPT=str(Path(__file__).with_name('replay_daily_gaps.py'))

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    with tempfile.TemporaryDirectory(prefix='replay-tencent-test-') as temp:
        root=Path(temp); db=root/'market.sqlite'
        with sqlite3.connect(db) as c:
            c.executescript('CREATE TABLE stocks(symbol TEXT PRIMARY KEY,exchange TEXT); CREATE TABLE bars(symbol TEXT,date TEXT,open REAL,high REAL,low REAL,close REAL,volume REAL,PRIMARY KEY(symbol,date)); CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT);')
            c.execute('INSERT INTO stocks VALUES(?,?)',('688256','SSE'))
            c.executemany('INSERT INTO bars VALUES(?,?,?,?,?,?,?)',[('688256','2026-09-30',10,12,9,11,100),('688256','2026-10-09',11,13,10,12,110)])
            c.executemany('INSERT INTO meta VALUES(?,?)',[('as_of','2026-10-16'),('last_daily_update','keep unchanged')])
        literal=[['2026-09-30','10','11','12','9','100'],['2026-10-08','11','12','13','10','120'],['2026-10-09','11','12','13','10','110'],['2026-10-12','12','13','14','11','130']]
        base=dict(symbol='688256',exchange='SSE',provider='Tencent',provider_code='sh688256',adjust='none',raw=True,actual_response_key='day',status='target_complete',literal_day_rows=literal)
        def normalized(record):
            record['bars']=[dict(date=r[0],open=float(r[1]),close=float(r[2]),high=float(r[3]),low=float(r[4]),volume=r[5]) for r in record['literal_day_rows']]; return record
        base=normalized(base); source=root/'results.jsonl'; manifest=root/'manifest.json'; counter=0
        def run(record, apply=False, bad_hash=False, expect_failure=False):
            nonlocal counter; counter+=1
            source.write_text(json.dumps(record)+'\n'); manifest.write_text(json.dumps(dict(source_jsonl_sha256='wrong' if bad_hash else digest(source),completed_stocks=1,sample_stocks=2,provider=record.get('provider','Tencent'),adjust='none',raw=True,source_contract='Installed AKShare stock_zh_a_daily adjust-empty raw KLC input before merge/ffill/rounding/adjustment',request=dict(adjust='none',frequency='1d',fallback=False),status='partial_deadline',partial=True,not_completed_symbols=['000001'])))
            report=root/f'report{counter}.json'; cmd=[sys.executable,SCRIPT,'--db',str(db),'--source',str(source),'--manifest',str(manifest),'--report',str(report)]
            if apply: cmd+=['--apply','--backup',str(root/f'backup{counter}.sqlite')]
            result=subprocess.run(cmd,capture_output=True,text=True)
            if expect_failure: assert result.returncode!=0; return None
            assert result.returncode==0,result.stderr; return json.loads(report.read_text())
        original=digest(db); r=run(copy.deepcopy(base)); assert r['eligible_rows']==2 and r['provider_raw_volume_rows']==2 and digest(db)==original and r['source_partial'] and r['pending_symbols']==['000001']
        changed=copy.deepcopy(base); changed['literal_day_rows'][0][5]='101'; r=run(normalized(changed)); assert r['eligible_rows']==2 and r['null_volume_rows']==2
        bad=copy.deepcopy(base); bad['literal_day_rows'][0][1]='10.1'; r=run(normalized(bad)); assert r['eligible_rows']==0 and r['stocks'][0]['reason']=='overlap OHLC mismatch'
        bad=copy.deepcopy(base); bad['literal_day_rows'].append(['2026-10-08','12','12','13','10','120']); r=run(normalized(bad)); assert r['eligible_rows']==0 and 'conflicting' in r['stocks'][0]['reason']
        bad=copy.deepcopy(base); bad['exchange']='SZSE'; r=run(bad); assert r['eligible_rows']==0 and 'exchange' in r['stocks'][0]['reason']
        bad=copy.deepcopy(base); bad['raw']=False; r=run(bad); assert r['eligible_rows']==0 and 'raw/none' in r['stocks'][0]['reason']
        bad=copy.deepcopy(base); bad['symbol']='999999'; r=run(bad); assert r['stocks'][0]['status']=='unknown_catalog_symbol'
        bad=copy.deepcopy(base); bad['literal_day_rows']=[r for r in bad['literal_day_rows'] if r[0]!='2026-10-09']; r=run(normalized(bad)); assert r['eligible_rows']==0 and 'two real' in r['stocks'][0]['reason']
        bad=copy.deepcopy(base); bad['literal_day_rows'][0][1]='NaN'; r=run(normalized(bad)); assert r['eligible_rows']==0 and r['stocks'][0]['reason']=='invalid raw OHLC'
        bad=copy.deepcopy(base); bad.update(status='no_verified_raw_day',raw=False,actual_response_key=None); r=run(bad); assert r['stocks'][0]['status']=='source_unavailable'
        r=run(copy.deepcopy(base),bad_hash=True,expect_failure=True); assert digest(db)==original
        raw=root/'raw.js';raw.write_text('var KLC_K2_sh688256="audited-test-encoding";')
        sina=dict(base,provider='Sina',actual_response_key='KLC_K2_sh688256',raw_decode_before_ffill_or_rounding=True,raw_response=str(raw),raw_sha256=digest(raw));sina.pop('literal_day_rows')
        r=run(sina);assert r['eligible_rows']==2 and r['stocks'][0]['provider']=='Sina'
        bad=dict(sina,raw_sha256='0'*64);assert run(bad)['eligible_rows']==0
        bad=dict(sina,actual_response_key='KLC_K2_sz688256');assert run(bad)['eligible_rows']==0
        bad=dict(sina,raw_decode_before_ffill_or_rounding=False);assert run(bad)['eligible_rows']==0
        r=run(changed,apply=True); assert r['inserted_rows']==2 and r['new_and_original_target_overlap_readback']
        with sqlite3.connect(db) as c:
            assert c.execute("SELECT volume FROM bars WHERE date IN ('2026-10-08','2026-10-12')").fetchall()==[(None,),(None,)]
            assert dict(c.execute('SELECT key,value FROM meta'))=={'as_of':'2026-10-16','last_daily_update':'keep unchanged'}
            assert c.execute('SELECT count(*) FROM bars').fetchone()[0]==4
        with sqlite3.connect(r['backup']) as c: assert c.execute('SELECT count(*) FROM bars').fetchone()[0]==2
        r=run(changed); assert r['eligible_rows']==0
        print('PASS: meaningful gates; dry bytes unchanged, raw-volume/NULL, overlap/duplicate/source/exchange/hash rejection, backup, insert readback, metadata, idempotence, partial pending.')
if __name__=='__main__': main()
