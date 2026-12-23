import io,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image,ImageDraw
import server as s
ROOT=Path(__file__).resolve().parent
def encode(im):
 out=io.BytesIO();im.save(out,'PNG');return out.getvalue()
class Hints(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  pixels=np.asarray(Image.open(ROOT/'tests/fixtures/kline/long-upper-wick-gray.png').convert('RGB'))
  paint=np.max(abs(pixels.astype(float)-np.median(pixels,axis=(0,1))),axis=2)>=60
  rgba=np.zeros((*pixels.shape[:2],4),dtype=np.uint8)
  rgba[paint]=(124,124,124,180)
  rgba[:,384:][paint[:,384:]]=(154,154,154,180)
  cls.raw=encode(Image.fromarray(rgba))
 def test_actual_preview_colours_only_hidden_RGB_and_crop(self):
  hints=s.observed_palette_hints(self.raw)
  self.assertEqual(set(hints),{'#5A5C60','#6F7175'})
  pixels=np.asarray(s._screenshot_image(self.raw));self.assertTrue(all(tuple(bytes.fromhex(h[1:])) in set(map(tuple,pixels.reshape(-1,3))) for h in hints))
  rgba=np.asarray(Image.open(io.BytesIO(self.raw)).convert('RGBA')).copy();rgba[rgba[:,:,3]==0,:3]=[255,0,255]
  self.assertEqual(s.observed_palette_hints(encode(Image.fromarray(rgba))),hints)
  image=Image.new('RGB',(256,128),'#191919');d=ImageDraw.Draw(image);d.line((20,5,20,120),fill='#e9434b',width=2);d.line((200,5,200,120),fill='#13a678',width=2)
  self.assertEqual(s.observed_palette_hints(encode(image),[0,0,.5,1]),['#E9434B']);self.assertEqual(s.observed_palette_hints(b'bad'),[])
 def test_unlabelled_prompt_cannot_override_explicit_palette_or_nonchart_gate(self):
  failed={'error':'not measured','pixel_verified':False,'width':768,'height':400,'candles':[]}
  reading={'is_candlestick':False,'start_to_end':'up','trend':'not a chart'}
  with patch.object(s,'extract_candles',return_value=failed),patch.object(s,'deepseek_key',return_value='offline'),patch.object(s,'deepseek_read',return_value=reading) as api:
   with self.assertRaises(s.APIError):s.deepseek_extract(self.raw,None,'red')
  prompt=api.call_args.args[0];self.assertIn('无涨跌标签',prompt);self.assertIn('#5A5C60',prompt);self.assertIn('不能确认时candle_colors返回null',prompt);self.assertFalse(s._ANALYSES)
  explicit={'up':'#13a678','down':'#e9434b'}
  with patch.object(s,'extract_candles',return_value=failed),patch.object(s,'deepseek_key',return_value='offline'),patch.object(s,'deepseek_read',return_value={'is_candlestick':True,'start_to_end':'up','trend':'up'}),patch.object(s,'observed_palette_hints',side_effect=AssertionError('explicit palette must win')),patch.object(s,'measure_reading',return_value={'verified':True}) as measure,patch.object(s,'title_source',return_value={'status':'unknown'}),patch.object(s,'api_price_calibration',side_effect=lambda result,*args:result):
   s.deepseek_extract(self.raw,None,'red',explicit)
  self.assertEqual(measure.call_args.args[-1],explicit)
if __name__=='__main__':unittest.main()
