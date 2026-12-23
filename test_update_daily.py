"""Offline date, identity and insert-only checks; disposable SQLite, no HTTP."""
import contextlib,copy,io,json,sqlite3,sys,tempfile,unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
import update_daily as daily
import public_tencent_snapshot as public

def quote(code='000001',**changes):
 return dict(ticker=code,open_price=10,high_price=12,low_price=9,last_price=11,volume=None)|changes

def envelope(items=None,**meta):
 items=[quote(),quote('000002')] if items is None else items
 return {'ok':True,'data':{'item':items,'total':len(items),'trading_date':'2026-10-16','timestamp':0},'meta':meta}

class Daily(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.db=Path(self.temp.name)/'market.sqlite'
  with contextlib.closing(sqlite3.connect(self.db)) as c,c:
   c.executescript('CREATE TABLE stocks(symbol TEXT PRIMARY KEY,name TEXT,industry TEXT,subindustry TEXT,exchange TEXT);CREATE TABLE bars(symbol TEXT,date TEXT,open REAL,high REAL,low REAL,close REAL,volume REAL,PRIMARY KEY(symbol,date));CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT);')
   c.executemany('INSERT INTO stocks VALUES(?,?,?,?,?)',[(code,'kept','industry','sub','SZSE') for code in ('000001','000002')])
   c.execute('INSERT INTO meta VALUES(?,?)',('as_of','2026-10-15'))
 def read(self):
  with contextlib.closing(sqlite3.connect(self.db)) as c:
   return [c.execute('SELECT * FROM '+table+' ORDER BY 1').fetchall() for table in ('stocks','bars','meta')]
 def run_main(self,result=None,codes=None,dry=False):
  output=io.StringIO()
  with patch.object(sys,'argv',['update_daily.py','--db',str(self.db)]+(['--dry-run'] if dry else [])),patch.object(daily,'remote_codes',return_value=codes or ['000001.SZ','000002.SZ']),patch.object(daily,'public_snapshot',side_effect=result if isinstance(result,Exception) else None,return_value=result or envelope()),contextlib.redirect_stdout(output):
   daily.main()
  return json.loads(output.getvalue().splitlines()[-1])
 def test_identity_and_partial_bar_commit_together(self):
  new=dict(symbol='000003',name='provider-name',exchange='SZSE',provider_code='sz000003')
  r=self.run_main(envelope([quote(),quote('000003')],identities=[new],filtered=[dict(code='sz000002',reason='no quote')]),codes=['000001.SZ','000002.SZ','000003.SZ'])
  self.assertEqual((r['written'],r['added_catalogue'],r['capture_complete']),(2,1,False));self.assertEqual(r['known_unresolved'],['000002'])
  stocks,bars,meta=self.read();self.assertEqual(stocks[-1],('000003','provider-name',None,None,'SZSE'));self.assertEqual(stocks[0][2:4],('industry','sub'));self.assertTrue(all(b[-1] is None for b in bars))
 def test_conflicts_and_newer_pointer_preserved(self):
  with contextlib.closing(sqlite3.connect(self.db)) as c,c:
   c.execute('INSERT INTO bars VALUES(?,?,?,?,?,?,?)',('000001','2026-10-16',8,10,7,9,777));c.execute("UPDATE meta SET value='2026-10-20' WHERE key='as_of'")
  r=self.run_main();self.assertEqual(r['conflicting_existing'],['000001']);self.assertEqual(r['written'],1)
  _,bars,meta=self.read();self.assertEqual(bars[0][2:],(8,10,7,9,777));self.assertEqual(dict(meta)['as_of'],'2026-10-20')
 def test_dry_idempotence_and_invalid_price_separate(self):
  before=self.db.read_bytes();r=self.run_main(dry=True);self.assertEqual(self.db.read_bytes(),before);self.assertEqual(r['eligible_new'],2)
  r=self.run_main(envelope([quote(),quote('000002',high_price=float('nan'))]));self.assertEqual((r['written'],r['rejected'],r['capture_complete']),(1,1,False))
  r=self.run_main();self.assertEqual(r['written'],1);self.assertEqual(self.run_main()['written'],0)
 def test_incomplete_transport_identity_date_or_venue_never_writes(self):
  bad_date=envelope();bad_date['data']['trading_date']='2099-01-01'
  for result,codes in [(RuntimeError('provider unavailable'),None),(envelope(truncated=True),None),(envelope([quote()]),None),(envelope([quote(),quote()]),None),(bad_date,None),(envelope([quote('000003'),quote('000002')]),['000003.SZ','000002.SZ']),(envelope(),['000001.SH','000002.SZ'])]:
   with self.subTest(result=str(result)[:80],codes=codes):
    before=self.read()
    with self.assertRaises((RuntimeError,ValueError)):self.run_main(result,codes)
    self.assertEqual(self.read(),before)
 def test_catalogue_conflicting_identity_rejected(self):
  with contextlib.closing(sqlite3.connect(self.db)) as c:
   for identity in [dict(symbol='000001',name='x',exchange='SSE',provider_code='sh000001'),dict(symbol='3',name='x',exchange='SZSE',provider_code='sz3')]:
    with self.assertRaises(ValueError):daily.catalogue_rows(c,[identity])
 def test_literal_quote_date_and_index_clock_are_independent(self):
  def body(kind='51',code='000001',stamp='20261016161500'):
   p=['']*35
   for i,v in {0:kind,1:'synthetic parser check',2:code,3:'11',5:'10',6:'100',30:stamp,33:'12',34:'9'}.items():p[i]=v
   return '~'.join(p)
  b=body();row,stamp=public._quote('sz000001',b);self.assertEqual((row['open_price'],row['high_price'],row['low_price'],row['last_price'],row['volume']),(10,12,9,11,None))
  with self.assertRaises(ValueError):public._quote('bj000001',b)
  def request(keys,deadline):
   if keys==[public.CLOCK]:return 'v_sh000001="'+body('1')+'";',{}
   return 'v_sz000001="'+body(stamp='20261015161500')+'";',{}
  with patch.object(public,'_request',side_effect=request):r=public.public_snapshot(['000001.SZ'])
  self.assertEqual(r['data']['trading_date'],'2026-10-16');self.assertEqual(r['data']['item'],[]);self.assertFalse(r['meta']['truncated']);self.assertTrue(r['meta']['coverage_partial']);self.assertEqual(r['meta']['identities'],[])
  with patch.object(public,'_request',return_value=('v_sh000001="";',{})):self.assertFalse(public.public_snapshot(['000001.SH','000001.SZ'])['ok'])

if __name__=='__main__':unittest.main()
