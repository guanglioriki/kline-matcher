"""Synthetic long-wick regression; provider replies are offline controls."""
import io
from pathlib import Path
import unittest
from unittest.mock import patch
from PIL import Image
import server as S

ROOT=Path(__file__).resolve().parent/'tests/fixtures/kline'
NATIVE=(ROOT/'long-upper-wick-native.png').read_bytes()
GRAY=(ROOT/'long-upper-wick-gray.png').read_bytes()
READING=dict(is_candlestick=True,start_to_end='down',trend='实体下降',plot_bounds=[0,0,1,1])

class BodyDirectionTests(unittest.TestCase):
    def tearDown(self):
        S._ANALYSES.clear()

    @classmethod
    def setUpClass(cls):
        cls.layout={};cls.measured=S.extract_candles(NATIVE,allow_partial=True,grid_provenance=cls.layout,primary_plot_bounds=[0,0,1,1])
        cls.evidence=S.image_evidence_from_layout(NATIVE,[0,0,1,1],cls.layout)

    def route(self,raw,reading=READING,failure=None):
        with patch.object(S.sqlite3,'connect',side_effect=AssertionError('no DB')), \
             patch.object(S,'deepseek_key',return_value='offline'),patch.object(S,'title_source',return_value={'status':'unknown'}), \
             patch.object(S,'deepseek_read',return_value=reading,side_effect=S.APIError('offline transport failure',failure) if failure else None) as api, \
             patch.object(S,'api_price_calibration',side_effect=S.APIError('no monetary reading',422)):
            result=S.deepseek_extract(raw,None,'red');return result,api.call_count

    def test_native_and_gray_actual_caller_and_primary_failure_controls(self):
        native,calls=self.route(NATIVE)
        self.assertEqual(sum(c is not None for c in native['candles']),64);self.assertEqual(calls,1)
        with self.assertRaises(S.APIError):self.route(NATIVE,dict(READING,start_to_end='up'))
        with self.assertRaises(S.APIError):self.route(NATIVE,dict(READING,start_to_end='uncertain'))
        for direction in ('up','down','uncertain'):
            r,calls=self.route(GRAY,dict(READING,start_to_end=direction))
            self.assertEqual(r['analysis_kind'],'image_x_profile_v1');self.assertEqual(calls,1)
            self.assertEqual(r['body_direction_verification'],'unverified')
            self.assertIsNone(r['body_direction_evidence']);self.assertEqual(r['api_body_direction'],direction)
            self.assertIn('实体首尾方向未核实',r['trend']);self.assertTrue(any('不代表实体方向' in w for w in r['warnings']))
            for key in ('candles','query_candle_count','query_ohlc','query_length','price_calibration','range_change_pct'):self.assertIsNone(r[key])
        for reading in (dict(READING,is_candlestick=False),dict(READING,start_to_end='sideways'),dict(READING,plot_bounds=[0,0,0,1]),dict(READING,trend='')):
            with self.assertRaises(S.APIError):self.route(GRAY,reading)
        with self.assertRaises(S.APIError) as caught:self.route(GRAY,failure=502)
        self.assertEqual(caught.exception.status,502)

    def test_both_typed_modes_keep_body_unknown_without_reinterpreting_ink(self):
        # This accepted native drawing has falling bodies but rising ink.
        # A reference contains no independent body-endpoint certificate.
        for direction in ('up','down','uncertain'):
            reading=dict(READING,start_to_end=direction)
            for r in (S.verify_image_evidence(self.evidence,reading), S.read_image_x_reference(NATIVE,[0,0,1,1],reading)):
                self.assertEqual(r['body_direction_verification'],'unverified')
                self.assertIsNone(r['body_direction_evidence'])
                self.assertEqual(r['api_body_direction'],direction)
                self.assertEqual(r['model_body_trend'],READING['trend'])
                self.assertEqual(r['trend'],'画面轮廓参考；实体首尾方向未核实')
                self.assertTrue(r['candles'] is None or all(c is None for c in r['candles']))

    def test_typed_cache_cannot_upgrade_body_claim_or_generate_query_values(self):
        for r,validate in ((S.verify_image_evidence(self.evidence,READING),S.validate_image_analysis),
                           (S.read_image_x_reference(GRAY,[0,0,1,1],READING),S.validate_image_x_analysis)):
            for mutation in ({'body_direction_verification':'verified'},{'body_direction_evidence':{'kind':'forged'}},
                             {'api_body_direction':'sideways'},{'model_body_trend':''}):
                with self.assertRaises(S.APIError):validate(dict(r,**mutation))
            for key in ('price_calibration','range_change_pct'):self.assertIsNone(r[key])
            token=S.remember_analysis(r)
            self.assertIsInstance(token['analysis_id'],str)
            self.assertEqual(token['body_direction_verification'],'unverified')
        blank=io.BytesIO();Image.new('RGB',(768,400),'#191919').save(blank,'PNG')
        with self.assertRaises(S.APIError):S.read_image_x_reference(blank.getvalue(),[0,0,1,1],READING)

if __name__=='__main__':unittest.main()
