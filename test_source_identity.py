"""Source identity is optional title evidence; only validated cached/user sources exclude a stock.

All catalogue and matching data in these tests are synthetic and held in temporary SQLite.
No model network calls or production database writes occur.
"""
import copy
import datetime
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import server
ROWS = [('000001', '平安银行', 'J', 'J66', 'SZSE'), ('601998', '中信银行', 'J', 'J66', 'SSE'), ('300750', '宁德时代', 'C', 'C38', 'SZSE'), ('000002', '同名', 'J', 'J66', 'SZSE'), ('600002', '同名', 'C', 'C38', 'SSE'), ('830001', '北交样本', 'C', 'C38', 'BSE')]

def bars():
    return [dict(open=100 + i * 3, high=103 + i * 3, low=99 + i * 3, close=102 + i * 3, bounds=[0.05, 0.2, 0.95, 0.8], pixel=dict(open_y=0.8 - i * 0.04, high_y=0.78 - i * 0.04, low_y=0.82 - i * 0.04, close_y=0.79 - i * 0.04)) for i in range(12)]

def measured():
    return dict(candles=bars(), pixel_verified=True, bounds=[0.05, 0.2, 0.95, 0.8])

def reading(**kw):
    return dict(is_candlestick=True, start_to_end='up', trend='震荡上涨', **kw)

class SourceIdentityAudit(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='kline-source-identity-independent-')
        cls.db = Path(cls.temp.name) / 'catalogue.sqlite'
        with sqlite3.connect(cls.db) as con:
            con.executescript('CREATE TABLE stocks(symbol TEXT PRIMARY KEY,name TEXT,industry TEXT,subindustry TEXT,exchange TEXT);CREATE TABLE bars(symbol TEXT,date TEXT,open REAL,high REAL,low REAL,close REAL,volume REAL);')
            con.executemany('INSERT INTO stocks VALUES(?,?,?,?,?)', ROWS)
            day = datetime.date(2024, 1, 2)
            dates = []
            while len(dates) < 60:
                if day.weekday() < 5:
                    dates.append(day.isoformat())
                day += datetime.timedelta(days=1)
            for symbol, *_ in ROWS:
                for i, date in enumerate(dates):
                    b = bars()[min(i, 11)]
                    con.execute('INSERT INTO bars VALUES(?,?,?,?,?,?,?)', (symbol, date, b['open'], b['high'], b['low'], b['close'], 1000))
        con.close()
        cls.dbpatch = patch.object(server, 'DB', cls.db)
        cls.dbpatch.start()

    @classmethod
    def tearDownClass(cls):
        cls.dbpatch.stop()
        cls.temp.cleanup()

    def tearDown(self):
        with server._ANALYSES_LOCK:
            server._ANALYSES.clear()

    def title(self, **kwargs):
        return server.title_source([reading(**kwargs)])

    def known(self):
        return self.title(stock_code='000001', stock_name='平安银行')

    def analysis(self, source=None):
        return dict(candles=bars(), price_basis='calibrated', source='deepseek+pixels', verified=True, source_identity=self.known() if source is None else source)

    def test_exact_identity_and_leading_zero(self):
        for kwargs, expected in [({'stock_code': '000001', 'stock_name': '平安银行'}, '000001'), ({'stock_code': '000001', 'stock_exchange': 'SZSE'}, '000001'), ({'stock_name': '中信银行'}, '601998'), ({'stock_name': ' 同名 ', 'stock_exchange': 'SZSE'}, '000002'), ({'stock_code': '600002', 'stock_name': '同名'}, '600002')]:
            with self.subTest(kwargs=kwargs):
                got = self.title(**kwargs)
                self.assertEqual((got['status'], got['symbol']), ('matched', expected))
                self.assertEqual(got['origin'], 'deepseek_title_catalogue')

    def test_index_conflicts_inexact_name_exchange_only(self):
        for kwargs in [dict(stock_code='000001'), dict(stock_code='000001', stock_name='上证指数'), dict(stock_code='000001', stock_exchange='SSE'), dict(stock_code='000001', stock_name='中信银行'), dict(stock_name='同名'), dict(stock_name='平安 银行'), dict(stock_name='*ST平安银行'), dict(stock_name='宁德时代', stock_exchange='SSE'), dict(stock_exchange='BSE')]:
            with self.subTest(kwargs=kwargs):
                self.assertEqual(self.title(**kwargs)['status'], 'unknown')

    def test_invalid_types_and_codes_not_repaired(self):
        for code in (1, True, [], {}, '00001', '0000010', '０００００１', '000001.SZ', 'SZ000001', '000001 OR 1=1'):
            with self.subTest(code=code):
                self.assertEqual(self.title(stock_code=code, stock_name='平安银行')['status'], 'unknown')
        for kwargs in (dict(stock_name=1), dict(stock_exchange=True), dict(stock_exchange='SZ'), dict(stock_name=['平安银行'])):
            with self.subTest(kwargs=kwargs):
                self.assertEqual(self.title(**kwargs)['status'], 'unknown')

    def test_reread_title_absence_keeps_initial_but_conflict_drops(self):
        a = reading(stock_name='平安银行')
        b = reading(stock_name='中信银行')
        self.assertEqual(server.title_source([a, reading(stock_code=None, stock_name=None, stock_exchange=None)])['symbol'], '000001')
        for second in [b, reading(stock_code='000001'), reading(stock_name='不存在'), {'is_candlestick': False, 'stock_name': '平安银行'}]:
            with self.subTest(second=second):
                self.assertEqual(server.title_source([a, second])['status'], 'unknown')

    def test_optional_catalogue_failure_unknown(self):
        for exc in (server.APIError('offline', 503), sqlite3.OperationalError('missing catalogue')):
            with patch.object(server, 'db_connect', side_effect=exc):
                self.assertEqual(self.title(stock_name='平安银行')['status'], 'unknown')

    def test_cached_default_ignores_spoofed_client(self):
        analysis = self.analysis()
        before = copy.deepcopy(analysis)
        spoof = dict(source_symbol='300750', source_identity=dict(status='matched', symbol='300750', subindustry='C38'))
        source = server.search_source(analysis, spoof)
        self.assertEqual((source['symbol'], source['subindustry']), ('000001', 'J66'))
        with patch.object(server, 'deepseek_read', side_effect=AssertionError('search must not call model')):
            result = server.search_analysis(analysis, {**spoof, 'min_followup_bars': 20})
        self.assertEqual(result['excluded_source_symbol'], '000001')
        self.assertEqual(result['effective_source_identity']['symbol'], '000001')
        self.assertNotIn('000001', {r['symbol'] for r in result['results']})
        self.assertEqual(result['searched_stocks'], len(ROWS) - 1)
        self.assertEqual(analysis, before)

    def test_override_clear_and_validation_separate_from_cache(self):
        analysis = self.analysis()
        before = copy.deepcopy(analysis)
        for code in ('300750', ' 300750 '):
            result = server.search_analysis(analysis, {'source_override': code, 'min_followup_bars': 20})
            self.assertEqual((result['excluded_source_symbol'], result['effective_source_identity']['origin']), ('300750', 'user'))
            self.assertNotIn('300750', {r['symbol'] for r in result['results']})
        for code in ('', '  '):
            result = server.search_analysis(analysis, {'source_override': code, 'min_followup_bars': 20})
            self.assertEqual(result['excluded_source_symbol'], '')
            self.assertEqual(result['searched_stocks'], len(ROWS))
            self.assertTrue(any(('可能包含本股' in w for w in result['warnings'])))
        for code in (None, 1, True, [], '00001', '0000010', '０００００１', '999999', 'SZ000001'):
            with self.subTest(code=code), self.assertRaises(server.APIError):
                server.search_analysis(analysis, {'source_override': code})
        self.assertEqual(analysis, before)

    def test_subindustry_gate_cannot_be_spoofed(self):
        analysis = self.analysis()
        result = server.search_analysis(analysis, {'scope': 'subindustry', 'min_followup_bars': 20})
        self.assertEqual(result['excluded_source_symbol'], '000001')
        self.assertEqual(result['searched_stocks'], 2)
        self.assertTrue(all((r['subindustry'] == 'J66' and r['symbol'] != '000001' for r in result['results'])))
        for payload in ({'scope': 'subindustry', 'subindustry': 'C38'}, {'scope': 'subindustry', 'subindustry': 'C38', 'source_symbol': '300750'}):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                server.search_analysis(analysis, payload)
        user = server.search_analysis(analysis, {'scope': 'subindustry', 'source_override': '300750', 'min_followup_bars': 20})
        self.assertEqual(user['searched_stocks'], 2)
        self.assertTrue(all((r['subindustry'] == 'C38' and r['symbol'] != '300750' for r in user['results'])))

    def test_unknown_source_searches_and_warns(self):
        with patch.object(server, 'deepseek_read', side_effect=AssertionError('search must not call model')):
            result = server.search_analysis(self.analysis({'status': 'unknown'}), {'source_symbol': '000001', 'min_followup_bars': 20})
        self.assertEqual(result['excluded_source_symbol'], '')
        self.assertEqual(result['searched_stocks'], len(ROWS))
        self.assertTrue(any(('可能包含本股' in w for w in result['warnings'])))

    def extract(self, readings, force_reread=False):
        data = measured()

        def measure(raw, crop, up, measured, reading, colors):
            if force_reread:
                raise server.APIError('requires reframe', 422)
            return server.verify_reading(measured, reading)

        def price(result, *args):
            return {**result, 'price_basis': 'calibrated'}
        with patch.object(server, 'extract_candles', return_value=data), patch.object(server, 'deepseek_key', return_value='test-only-not-real'), patch.object(server, '_deepseek_image_url', return_value='data:image/png;base64,AA=='), patch.object(server, 'measure_reading', side_effect=measure), patch.object(server, 'deepseek_read', side_effect=readings) as api, patch.object(server, 'api_price_calibration', side_effect=price):
            got = server.deepseek_extract(b'synthetic', None, 'red')
        self.assertEqual(api.call_count, len(readings), 'identity must reuse main readings')
        for field in ('stock_code', 'stock_name', 'stock_exchange'):
            self.assertIn(field, api.call_args_list[0].args[0])
        self.assertEqual(got['candles'], data['candles'])
        self.assertEqual(got['coverage']['verified_count'], 12)
        return got

    def test_main_extraction_optional_source_without_extra_call(self):
        for fields, expected in [(dict(stock_name='平安银行'), '000001'), ({}, None), (dict(stock_name='上证指数', stock_code='000001'), None), (dict(stock_name='中信银行', stock_code=601998), None)]:
            with self.subTest(fields=fields):
                got = self.extract([reading(**fields)])
                self.assertEqual(got['source_identity'].get('symbol'), expected)
                cached = server.remember_analysis(got)
                self.assertEqual(server.verified_analysis(cached['analysis_id'])['source_identity'], got['source_identity'])

    def test_reread_no_title_or_conflict_no_third_api(self):
        first = reading(stock_name='平安银行')
        got = self.extract([first, reading()], True)
        self.assertEqual(got['source_identity']['symbol'], '000001')
        got = self.extract([first, reading(stock_name='中信银行')], True)
        self.assertEqual(got['source_identity']['status'], 'unknown')

    def test_main_failure_not_bypassed_by_title(self):
        with patch.object(server, 'extract_candles', return_value=measured()), patch.object(server, 'deepseek_key', return_value='test-only-not-real'), patch.object(server, '_deepseek_image_url', return_value='data:image/png;base64,AA=='), patch.object(server, 'deepseek_read', return_value=dict(is_candlestick=False, stock_name='平安银行')) as api, patch.object(server, 'measure_reading', side_effect=server.APIError('not confirmed', 422)), patch.object(server, 'api_price_calibration', side_effect=AssertionError('unverified chart')):
            with self.assertRaises(server.APIError):
                server.deepseek_extract(b'synthetic', None, 'red')
        self.assertEqual(api.call_count, 1)
        self.assertFalse(server._ANALYSES)
if __name__ == '__main__':
    unittest.main(verbosity=2)
