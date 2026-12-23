#!/usr/bin/env python3
"""Import local historical daily CSVs into data/market.sqlite."""
import csv, glob, json, os, sqlite3
from datetime import datetime

CSV_DIR = os.environ.get('MARKET_CSV_DIR', os.path.join(os.path.dirname(__file__), 'data', 'csv'))
DB = os.environ.get('MARKET_DB', os.path.join(os.path.dirname(__file__), 'data', 'market.sqlite'))

def clean_symbol(raw):
    raw = raw.strip().lower()
    digits = ''.join(c for c in raw if c.isdigit())
    return digits[-6:] if len(digits) >= 6 else ''

def exchange(raw):
    p = raw.strip().lower()[:2]
    return {'sh':'SSE','sz':'SZSE','bj':'BSE'}.get(p, '')

def main():
    files = sorted(glob.glob(os.path.join(CSV_DIR, '*.csv')))
    if not files: raise SystemExit(f'no CSV files under {CSV_DIR}')
    if os.path.exists(DB): raise SystemExit(f'Database already exists: {DB}. Choose a new MARKET_DB or move it first.')
    stocks, bars, bad = {}, [], 0
    for path in files:
        try:
            with open(path, encoding='gb18030', errors='replace', newline='') as f:
                rd = csv.reader(f)
                next(rd, None); next(rd, None)
                for row in rd:
                    if len(row) < 9: bad += 1; continue
                    raw, name, date = row[0].strip(), row[1].strip(), row[2].strip()
                    sym = clean_symbol(raw)
                    try:
                        datetime.strptime(date, '%Y-%m-%d')
                        vals = tuple(float(row[i]) for i in (3,4,5,6,8))
                    except (ValueError, TypeError): bad += 1; continue
                    if len(sym) != 6: bad += 1; continue
                    stocks[sym] = (sym, name, '', '', exchange(raw))
                    bars.append((sym, date, *vals))
        except OSError: bad += 1
    if not bars: raise SystemExit('No valid CSV rows. Check encoding, headers and column order.')
    os.makedirs(os.path.dirname(os.path.abspath(DB)), exist_ok=True)
    con = sqlite3.connect(DB)
    con.executescript('''
    CREATE TABLE stocks(symbol TEXT PRIMARY KEY,name TEXT,industry TEXT,subindustry TEXT,exchange TEXT);
    CREATE TABLE bars(symbol TEXT,date TEXT,open REAL,high REAL,low REAL,close REAL,volume REAL,PRIMARY KEY(symbol,date));
    CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT);''')
    con.executemany('INSERT OR REPLACE INTO stocks VALUES (?,?,?,?,?)', stocks.values())
    con.executemany('INSERT OR REPLACE INTO bars VALUES (?,?,?,?,?,?,?)', bars)
    first = con.execute('SELECT MIN(date) FROM bars').fetchone()[0]
    last = con.execute('SELECT MAX(date) FROM bars').fetchone()[0]
    symbols = con.execute('SELECT COUNT(*) FROM stocks').fetchone()[0]
    bar_count = con.execute('SELECT COUNT(*) FROM bars').fetchone()[0]
    coverage = {'symbols': symbols, 'bars': bar_count, 'first_date': first, 'last_date': last,
                'csv_files': len(files), 'skipped_rows': bad,
                'industry_status': 'unknown', 'industry_note': '本地来源未提供可靠行业字段，industry/subindustry 留空'}
    meta = {'source': json.dumps({'type':'local_csv'}, ensure_ascii=False),
            'adjustment': 'unknown', 'as_of': last or '', 'coverage': json.dumps(coverage, ensure_ascii=False)}
    con.executemany('INSERT INTO meta VALUES (?,?)', meta.items()); con.commit(); con.close()
    print(json.dumps(coverage, ensure_ascii=False, indent=2))

if __name__ == '__main__': main()
