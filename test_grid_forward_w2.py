"""Literal-pixel, synthetic geometric regressions; no network or market claims."""
import copy
import io
import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import matcher


class GridForwardW2Tests(unittest.TestCase):
    @staticmethod
    def sample():
        # The frozen pre-existing short-wick control, regenerated literally.
        o = 40 + .4*np.arange(64)
        source = np.column_stack((o,o+.8,o-.5,o+.3))
        def render(values):
            lo,hi = values[:,2].min(),values[:,1].max()
            image = Image.new('RGB',(768,400),(25,25,25));draw = ImageDraw.Draw(image)
            def y(v): return round(380-(v-lo)/(hi-lo)*360)
            for i,(op,high,low,cl) in enumerate(values):
                x = 6+12*i
                draw.line((x,y(high),x,y(low)),fill=(255,65,85))
                top,bottom = sorted((y(op),y(cl)))
                draw.rectangle((x-3,top,x+3,bottom),fill=(255,65,85))
            return image
        # Select the originally frozen same-centroid collision by actual pixels,
        # not the candidate's implementation of its analytic statistics.
        full = source.copy();full[:,0]=source[:,2];full[:,3]=source[:,1]
        first,second = np.asarray(render(source)),np.asarray(render(full))
        decoy = source.copy()
        for i in range(64):
            a=np.nonzero((first[:,i*12:(i+1)*12]!=25).any(2))[0]
            b=np.nonzero((second[:,i*12:(i+1)*12]!=25).any(2))[0]
            if a.mean()==b.mean() and len(a)!=len(b):
                decoy[i,0],decoy[i,3]=source[i,2],source[i,1]
        image=render(source);image.paste((25,25,25),(240,0,288,400))
        output=io.BytesIO();image.save(output,'PNG');raw=output.getvalue()
        layout={};measured=matcher.extract_candles(raw,allow_partial=True,grid_provenance=layout)
        assert len(measured['candles'])==64 and layout['length']==64
        evidence=matcher.image_ink_evidence(raw,[0,0,767,399],layout)
        return source,decoy,evidence

    @staticmethod
    def database(path, rows):
        with sqlite3.connect(path) as con:
            con.executescript('CREATE TABLE stocks(symbol TEXT,name TEXT,industry TEXT,subindustry TEXT,exchange TEXT);CREATE TABLE bars(symbol TEXT,date TEXT,open REAL,high REAL,low REAL,close REAL,volume REAL);')
            for symbol,values,sub,gap in rows:
                con.execute('INSERT INTO stocks VALUES(?,?,?,?,?)',(symbol,'synthetic '+symbol,'I',sub,'TEST'))
                dates=np.datetime64('2020-01-01')+np.arange(len(values)).astype('timedelta64[D]')
                if gap: dates[32:]+=np.timedelta64(40,'D')
                con.executemany('INSERT INTO bars VALUES(?,?,?,?,?,?,?)',[(symbol,str(date),*row,0)for date,row in zip(dates,values.tolist())])
        con.close()

    def test_same_centroid_different_body_full_search_is_not_a_tie(self):
        source,decoy,evidence=self.sample()
        self.assertEqual([i for i,s in enumerate(evidence['slot_statistics']) if s is None],[20,21,22,23])
        with tempfile.TemporaryDirectory() as temp:
            db=Path(temp)/'controls.sqlite'
            self.database(db,[('ZZ_SOURCE',source,'S',False),('AA_DECOY',decoy,'S',False)])
            result=matcher.search_pixel_evidence(db,evidence,min_followup_bars=0,top_k=2)
            self.assertEqual([r['symbol']for r in result['results']],['ZZ_SOURCE','AA_DECOY'])
            self.assertEqual(result['score_method'],'ink-forward-w2-reference-v1')
            self.assertEqual(result['score_unit'],'reference_index')
            self.assertEqual(result['searched_windows'],2)
            self.assertEqual(result['verified_query_bars'],0)
            self.assertIsNone(result['query_returns'])
            self.assertIsNone(result['query_range_change_pct'])
            actual,rival=result['results']
            self.assertEqual(actual['distance'],0)
            self.assertGreater(rival['distance'],0)
            for item in result['results']:
                self.assertNotIn('centroid_correlation',item)
                self.assertEqual(item['reference_index'],1-item['distance'])
                self.assertEqual(item['forward_comparison']['distance'],item['distance'])
        # Opt-in is explicit: unmarked, stored evidence still has the original
        # coefficient meaning and its original deterministic symbol tie order.
        legacy=copy.deepcopy(evidence);legacy.pop('forward_statistics')
        with tempfile.TemporaryDirectory() as temp:
            db=Path(temp)/'controls.sqlite';self.database(db,[('ZZ_SOURCE',source,'S',False),('AA_DECOY',decoy,'S',False)])
            old=matcher.search_pixel_evidence(db,legacy,min_followup_bars=0,top_k=2)
            self.assertEqual(old['score_method'],'ink-forward-centroid-correlation-v1')
            self.assertEqual(old['score_unit'],'correlation')
            self.assertEqual(old['results'][0]['symbol'],'AA_DECOY')
            self.assertEqual(old['results'][0]['centroid_correlation'],old['results'][1]['centroid_correlation'])
            self.assertNotIn('reference_index',old['results'][0])

    def test_null_slots_do_not_change_candidate_range_or_any_style(self):
        source,decoy,evidence=self.sample()
        before=copy.deepcopy(evidence)
        for values in (source,decoy):
            changed=values.copy();changed[20:24]=[1,1e6,1e-6,1]
            for style in ('FF','HF','FH','HH'):
                self.assertEqual(matcher.grid_forward_pixel_w2(evidence,values,style),
                                 matcher.grid_forward_pixel_w2(evidence,changed,style))
        self.assertEqual(evidence,before)

    def test_new_statistics_are_bound_to_literal_rows_and_cannot_downgrade(self):
        _,_,evidence=self.sample()
        changes=[lambda q:q.update(forward_statistics='other'),
                 lambda q:q.pop('forward_render_config'),
                 lambda q:q['slot_statistics'].__setitem__(20,copy.deepcopy(q['slot_statistics'][0])),
                 lambda q:q['slot_statistics'][0].update(pixel_count=True),
                 lambda q:q['slot_statistics'][0]['row_counts'][0].__setitem__(1,True),
                 lambda q:q['slot_statistics'][0]['row_counts'][0].__setitem__(1,99),
                 lambda q:q['slot_statistics'][0].update(centroid_y_px=q['y_px'][0]+1),
                 lambda q:q['slot_statistics'][0].update(central_second_moment_y_px2=0),
                 lambda q:q['slot_statistics'][0].update(painted_y_extent_px=[0,399])]
        for change in changes:
            q=copy.deepcopy(evidence);change(q)
            with self.assertRaises(ValueError):matcher._grid_forward_spec(q)
            # Even absence of the config cannot silently enter legacy search.
            with self.assertRaises(ValueError):matcher.search_pixel_evidence(':memory:',q,min_followup_bars=0)

    def test_source_industry_gap_and_twenty_followup_gates_are_shared(self):
        source,_,evidence=self.sample()
        history=np.vstack((source,np.tile(source[-1],(20,1))))
        with tempfile.TemporaryDirectory() as temp:
            db=Path(temp)/'controls.sqlite'
            self.database(db,[('SOURCE',history,'S',False),('MATCH',history,'S',False),
                              ('RECENT',source,'S',False),('GAP',history,'S',True),('OTHER',history,'OTHER',False)])
            result=matcher.search_pixel_evidence(db,evidence,scope='subindustry',source_symbol='SOURCE')
            self.assertEqual([r['symbol']for r in result['results']],['MATCH'])
            self.assertEqual(result['searched_windows'],1)
            self.assertEqual(result['searched_stocks'],1)
            self.assertEqual(result['skipped_gap_stocks'],1)
            self.assertGreater(result['skipped_followup_windows'],0)
            self.assertEqual(result['results'][0]['followup_bars'],20)
            self.assertEqual(result['results'][0]['followup_horizon'],20)
            self.assertEqual(result['query_positions'],evidence['positions'])


    def test_flat_mean_partial_adds_reference_without_filling_measured_gaps(self):
        import server
        from unittest.mock import patch
        # Literal frozen synthetic raster; no price axis or market history.
        image=Image.new('RGB',(1000,420),(25,25,25));draw=ImageDraw.Draw(image)
        for x in range(30,971,20):
            draw.line((x,50,x,150),fill=(0,192,128))
            draw.rectangle((x-3,90,x+3,110),fill=(0,192,128))
        stream=io.BytesIO();image.save(stream,'PNG');source=stream.getvalue()
        source_measurement=matcher.extract_candles(source,allow_partial=True)
        self.assertEqual(sum(c is not None for c in source_measurement['candles']),48)
        image.paste((25,25,25),(420,0,500,420))  # Only original slots20..23.
        stream=io.BytesIO();image.save(stream,'PNG');raw=stream.getvalue()
        layout={};measured=matcher.extract_candles(raw,allow_partial=True,grid_provenance=layout)
        self.assertEqual(len(measured['candles']),48)
        self.assertEqual([i for i,c in enumerate(measured['candles'])if c is None],[20,21,22,23])
        self.assertEqual(measured['coverage']['verified_count'],44)
        reading={'is_candlestick':True,'start_to_end':'flat','plot_bounds':[0,0,1,1],
                 'trend':'OFFLINE固定平坦均值主图控制'}
        with patch.object(server,'deepseek_key',return_value='offline-stub-only'), \
             patch.object(server,'deepseek_read',return_value=reading)as api, \
             patch.object(server,'api_price_calibration',side_effect=server.APIError('offline no anchors',422)):
            result=server.deepseek_extract(raw,None,'red')
        self.assertEqual(api.call_count,1)
        self.assertEqual(result['coverage'],measured['coverage'])
        self.assertEqual(result['bounds'],measured['bounds'])
        for full,public in zip(measured['candles'],result['candles']):
            self.assertEqual(full is None,public is None)
            if full is not None:
                for key in ('x','pixel','bounds','body_bounds'):self.assertEqual(full[key],public[key])
                for key in ('open','high','low','close','day_change_pct','body_change_pct'):self.assertIsNone(public[key])
        self.assertEqual(result['price_basis'],'shape_only')
        self.assertIsNone(result['price_calibration']);self.assertIsNone(result['range_change_pct'])
        self.assertIn('image_reference',result)
        reference=result['image_reference'];server.validate_image_analysis(reference)
        self.assertEqual(reference['candles'],[None]*48)
        evidence=reference['pixel_evidence']
        self.assertEqual(evidence['image_proof']['grid_provenance'],layout)
        self.assertEqual(evidence['positions'],[i for i in range(48)if i not in range(20,24)])
        self.assertEqual(np.ptp(evidence['y_px']),0)
        self.assertIsNone(matcher._grid_forward_spec(evidence)['unit'])
        # Only a diagnostic candidate made of the source drawing's already
        # measured coordinates; it never fills any missing query position.
        candidate=np.asarray([[c[k]for k in ('open','high','low','close')]
                              for c in source_measurement['candles']])
        distance=matcher.grid_forward_pixel_w2(evidence,candidate)
        self.assertTrue(np.isfinite(distance['distance']))
        self.assertIsNone(distance['mean_correlation'])
        # An approximate API panel can clip only the optional reference. The
        # original measured candles/nulls must survive its one bounded reread.
        clipped={**reading,'plot_bounds':[.025,.09,.975,.31]}
        reviewed={'panel_kind':'price_candlestick','is_candlestick':True,
                  'start_to_end':'uncertain','trend':'OFFLINE exact crop','plot_bounds':[0,0,1,1]}
        for answer in (reviewed,server.APIError('offline unavailable',503)):
            with patch.object(server,'deepseek_key',return_value='offline-stub-only'), \
                 patch.object(server,'deepseek_read',side_effect=[clipped,answer])as api, \
                 patch.object(server,'api_price_calibration',side_effect=server.APIError('offline no anchors',422)):
                scoped=server.deepseek_extract(raw,None,'red')
            self.assertEqual(api.call_count,2)
            self.assertEqual(scoped['candles'],result['candles'])
            self.assertEqual(scoped['coverage'],result['coverage'])
            ref=scoped['image_reference'];server.validate_image_reference(scoped)
            self.assertEqual(ref['candles'],[None]*48)
            self.assertEqual(ref['pixel_evidence']['image_proof']['grid_provenance'],layout)
            if isinstance(answer,dict):
                self.assertEqual(ref['scope_status'],'recovered')
                self.assertEqual(ref['pixel_evidence']['slot_statistics'],evidence['slot_statistics'])
                self.assertEqual(ref['scope_review']['submitted_crop_bounds_px'],[25,38,976,152])
            else:
                self.assertEqual(ref['scope_status'],'partial')
                self.assertEqual(ref['scope_review']['status'],'unavailable')
                self.assertEqual(ref['scope_review']['error_status'],503)
        for edit in (lambda q:q.pop('forward_statistics'),lambda q:q.pop('forward_render_config'),
                     lambda q:q.update(forward_statistics='unknown'),
                     lambda q:q['slot_statistics'][0].update(pixel_count=1)):
            bad=copy.deepcopy(reference);edit(bad['pixel_evidence'])
            with self.assertRaises(ValueError):matcher._grid_forward_spec(bad['pixel_evidence'])
            with self.assertRaises(server.APIError):server.validate_image_analysis(bad)
        empty=Image.new('RGB',(1000,420),(25,25,25));stream=io.BytesIO();empty.save(stream,'PNG')
        with self.assertRaises(ValueError):matcher.image_ink_evidence(stream.getvalue(),[0,0,999,419],layout)
        server._ANALYSES.clear()

if __name__=='__main__':unittest.main()
