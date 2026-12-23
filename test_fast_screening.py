"""Exact k-nearest analog engine and frozen ranker checks against brute force."""
import unittest

import numpy as np
import screen_rank as sr


def brute(queries, query_rows, close, high, low, rows, ends, k):
    windows = sr.window_embeddings(close, high, low, rows, ends).astype(float)
    out = []
    for q, own in zip(queries.astype(float), query_rows):
        d = ((windows - q) ** 2).sum(1)
        best = {}
        for r, e, v in zip(rows, ends, d):
            if r != own and (r not in best or (v, e) < best[r]):
                best[r] = (v, e)
        ranked = sorted((v, r, e) for r, (v, e) in best.items())[:k]
        out.append([(int(r), int(e)) for _, r, e in ranked] + [(-1, -1)] * (k - len(ranked)))
    return out


class AnalogEngineTests(unittest.TestCase):
    def panel(self):
        rng = np.random.default_rng(7)
        close = 20 * np.exp(rng.normal(0, .02, (23, 420)).cumsum(1))
        close[3, 200:260] = close[5, 40:100] * 1.7  # a scaled copy must be found as a near-perfect analog
        high, low = close * (1 + rng.uniform(0, .02, close.shape)), close * (1 - rng.uniform(0, .02, close.shape))
        return close, high, low

    def test_matches_brute_force_with_self_exclusion_and_per_stock_best(self):
        close, high, low = self.panel()
        rows, ends = np.nonzero(np.ones((23, 300), bool)); keep = ends >= 59; rows, ends = rows[keep], ends[keep]
        query_rows = np.array([5, 3, 0, 22, 11])
        q_end = np.array([99, 259, 380, 410, 360])
        queries = sr.window_embeddings(close, high, low, query_rows, q_end)
        emb = lambda r, e: sr.window_embeddings(close, high, low, r, e)
        for k in (1, 7, 20, 30):
            R, E, D = sr.nearest_analogs(queries, query_rows, emb, rows, ends, k=k)
            expected = brute(queries, query_rows, close, high, low, rows, ends, k)
            self.assertEqual([list(zip(r.tolist(), e.tolist())) for r, e in zip(R, E)], expected)
            self.assertTrue(np.all(R != query_rows[:, None]))
            if k == 30:  # only 22 other stocks exist
                self.assertTrue(np.all(R[:, 22:] == -1)); self.assertTrue(np.all(np.isinf(D[:, 22:])))
        # stock 3's copied stretch is the best analog for stock 5's original window
        R, E, D = sr.nearest_analogs(queries[:1], query_rows[:1], emb, rows, ends, k=1)
        self.assertEqual((R[0, 0], E[0, 0]), (3, 259)); self.assertGreater(sr.similarity_score(D[0, 0]), 99)

    def test_stock_segmented_engine_matches_brute_force(self):
        close, high, low = self.panel()
        rows, ends = np.nonzero(np.ones((23, 300), bool)); keep = ends >= 59; rows, ends = rows[keep], ends[keep]
        rng = np.random.default_rng(1); drop = rng.random(len(rows)) < .3  # uneven window counts per stock
        rows, ends = rows[~drop], ends[~drop]
        query_rows = np.array([5, 3, 0, 22, 11]); q_end = np.array([99, 259, 380, 410, 360])
        emb = lambda r, e: sr.window_embeddings(close, high, low, r, e)
        queries = emb(query_rows, q_end)
        for k in (1, 7, 22, 30):
            R, E, D = sr.nearest_by_stock(queries, query_rows, emb, rows, ends, k=k, workers=3)
            expected = brute(queries, query_rows, close, high, low, rows, ends, k)
            self.assertEqual([list(zip(r.tolist(), e.tolist())) for r, e in zip(R, E)], expected)
            self.assertTrue(np.all(np.diff(D[:, :min(k, 22)], axis=1) >= 0))
        counter = {}
        sr.nearest_by_stock(queries, query_rows, emb, rows, ends, k=5, counter=counter)
        self.assertEqual(counter['analog_windows_done'], len(ends))

    def test_counter_reports_every_scored_window(self):
        close, high, low = self.panel()
        rows, ends = np.nonzero(np.ones((6, 200), bool)); keep = ends >= 59; rows, ends = rows[keep], ends[keep]
        counter = {}; calls = []
        sr.nearest_analogs(sr.window_embeddings(close, high, low, np.array([0]), np.array([150])), np.array([0]),
                           lambda r, e: sr.window_embeddings(close, high, low, r, e), rows, ends, k=3, counter=counter, on_block=lambda: calls.append(1))
        self.assertEqual(counter['analog_windows_done'], len(ends)); self.assertEqual(counter['scored_windows'], len(ends))
        self.assertTrue(calls)


class DescriptorTests(unittest.TestCase):
    def test_ranks_use_only_that_days_valid_windows_and_outcomes_remove_the_market(self):
        rng = np.random.default_rng(3)
        close = 10 * np.exp(rng.normal(0, .02, (6, 90)).cumsum(1))
        bars = np.stack([close * .99, close * 1.02, close * .98, close, rng.uniform(1e5, 1e6, (6, 90))], axis=2)
        valid = np.zeros((6, 90), bool); valid[:, 70] = True; valid[2, 70] = False; valid[:3, 80] = True
        ranks = sr.window_feature_ranks(bars, valid)
        expected = sr.cross_section_ranks(sr.features(bars[[0, 1, 3, 4, 5], 11:71])).astype(np.float16)
        np.testing.assert_array_equal(ranks[[0, 1, 3, 4, 5], 70], expected)
        self.assertTrue(np.isnan(ranks[2, 70]).all() and np.isnan(ranks[:, 69]).all())
        labelled = np.zeros((6, 90), bool); labelled[:, 60] = True
        shifted = close.copy(); shifted[:, 65] *= 1.5  # a market-wide jump leaves within-day ranks unchanged
        np.testing.assert_allclose(sr.outcome_ranks(close, labelled)[:, 60], sr.outcome_ranks(shifted, labelled)[:, 60])
        self.assertTrue(np.isnan(sr.outcome_ranks(close, labelled)[:, 61]).all())

    def test_t1_payoff_buys_next_open_sells_second_close_and_skips_limit_up_opens(self):
        close = np.array([[10., 10., 11., 12.], [10., 11., 12., 11.], [10., 10., 10., 10.]])
        open_ = np.array([[10., 10., 10., 11.], [10., 11., 11., 11.], [10., 12., 9., 10.]])
        labelled = np.zeros((3, 4), bool); labelled[:, 0] = True; labelled[0, 2] = True
        limits = sr.up_limits(['600000', '300001', '688001'], ['2020-08-21', '2020-08-24', '2020-08-25', '2020-08-26'])
        np.testing.assert_allclose(limits[:, :2], [[.1, .1], [.1, .2], [.2, .2]])
        payoff, excess = sr.t1_payoff(open_, close, labelled, limits)
        np.testing.assert_allclose(payoff[:, 0], [.1, 12/11-1, 0.], atol=1e-7)  # 300001 fills on Aug 24, 688001 is blocked
        np.testing.assert_allclose(excess[:, 0], payoff[:, 0] - payoff[:, 0].mean(), atol=1e-7)
        self.assertTrue(np.isnan(payoff[0, 2]) and np.isnan(payoff[:, 1]).all(), 'no second close yet, or not labelled')

    def test_ohlc_matches_60_aligned_candles_and_cannot_see_followup(self):
        rng=np.random.default_rng(17)
        points=rng.uniform(3,5,(4,65,5))
        points[1,:60,:4]=points[0,:60,:4]*2+6
        points[2,:60]=points[0,:60][::-1]
        points[3,:60]=points[0,:60]
        points[3,41,0]+=.5  # change just one open, keeping the closes
        rows=np.arange(4);ends=np.full(4,59)
        a=sr.ohlc_windows(points,rows,ends)
        self.assertEqual(a.shape,(4,240))
        np.testing.assert_allclose(a@a.T,np.corrcoef(points[:,:60,:4].reshape(4,240)),atol=1e-12)
        self.assertAlmostEqual(a[0]@a[1],1)
        self.assertLess(a[0]@a[2],.5);self.assertLess(a[0]@a[3],.99999)
        points[:,60:]*=100;points[:,:,4]*=30
        np.testing.assert_array_equal(a,sr.ohlc_windows(points,rows,ends))

    def test_index_requires_20_and_a_strict_majority_even_after_one_large_gain(self):
        model = sr.load_model()
        self.assertEqual(model['match']['k'],20)
        self.assertEqual(model['match']['embedding'],'ohlc60_centered_unit')
        self.assertNotIn('calibration',model)
        r=np.zeros((7,20))
        for row,(n,amount) in enumerate([(10,.3),(12,.05),(15,.03),(11,.08),(20,.2),(19,.3),(12,.05)]):
            r[row,:n]=amount
        r[5,-1]=np.nan
        r[6,-1]=-.1
        up,rate,gain,index,order=sr.rise_index(r,np.arange(len(r))==4)
        np.testing.assert_array_equal(order,[3,1,6,2])
        np.testing.assert_allclose([up[1],rate[1],gain[1],index[1]],[12,.6,5.,3.])
        np.testing.assert_allclose(index[[2,3]],[2.25,4.4])

    def test_buy_basis_undoes_later_dividends_and_limit_edge_is_inclusive(self):
        close=np.array([[.1,.2,.3]])
        opening=np.array([[.1,.1,.3]])
        pay,_=sr.t1_payoff(opening,close,np.array([[True,False,False]]),np.full((1,3),.1),np.full((1,3),-9.9))
        self.assertAlmostEqual(pay[0,0],.02)
        self.assertTrue(sr.t1_blocked(np.array([10.95,11.95,12.95]),10.,np.array([.1,.2,.3])).all())
        self.assertFalse(sr.t1_blocked(10.94,10.,.1))

    def test_similarity_floor_and_weight_dominate_gain_and_rise_rate(self):
        y=np.full((5,20),.25)
        y[0,:11]=.01;y[0,11:]=0.;y[3,10:]=-.1
        scores=np.full_like(y,99.)
        scores[1]=98.;scores[2,-1]=97.9999999
        up,rate,gain,index,order,points=sr.similarity_index(y,scores,np.arange(5)==4)
        np.testing.assert_array_equal(order,[0,1])
        np.testing.assert_allclose(points[:2],[[52.5,5,2.5],[17.5,15,7.5]])
        np.testing.assert_allclose(index[:2],[60,40])
        self.assertTrue(np.isnan(index[2:]).all())
        self.assertEqual(up[2],19)
        self.assertEqual(rate[3],.5)
        self.assertEqual(gain[1],25.)
        scores[0]=scores[1];y[0]=y[1]
        *_,idx,order,parts=sr.similarity_index(y,scores,np.arange(5)==4)
        np.testing.assert_allclose(idx[:2],[50,50])
        np.testing.assert_array_equal(order,[0,1])

    def test_holding_uses_same_entry_and_counts_losses_and_blocked_cases(self):
        entry=np.full(20,100.)
        closes=np.full((20,4),99.)
        closes[:11,0]=120.;closes[:15,1]=102.;closes[:15,2:]=103.
        blocked=np.arange(20)==0
        plan=sr.holding_period(entry,closes,blocked)
        self.assertEqual(plan['days'],4)  # 4 and 5 tied, day 3 has only small rises
        self.assertEqual([r['positive_count'] for r in plan['periods']],[10,14,14,14])
        self.assertAlmostEqual(plan['periods'][2]['mean_return_pct'],(14*3-5)/20)
        closes[15:,1:]=50.  # still a majority of rises, but losses dominate
        self.assertIsNone(sr.holding_period(entry,closes,blocked)['days'])
        self.assertIsNone(sr.holding_period(entry[:-1],closes[:-1],blocked[:-1]))
        closes[19,3]=np.nan
        self.assertIsNone(sr.holding_period(entry,closes,blocked))

    def test_v9_reranks_passing_windows_before_stock_deduplication(self):
        # The closer price path reverses every candle. The second window
        # preserves direction and wick ratios, and must win for that stock.
        c=np.arange(60.,dtype=float)+30
        base=np.column_stack([c-.1,c+.2,c-.3,c])
        reverse=base[:,[3,1,2,0]]
        local=base+(.45*np.sin(c))[:,None]
        examples=np.vstack([base,reverse,local,base*1.5,base[::-1]])
        p=examples.reshape(5,60,4)
        def embed(r,e):return sr.ohlc_windows(p,r+e,np.full(len(e),59))
        q=embed(np.array([0]),np.array([0]))
        rr=np.array([0,1,1,3,4]);ee=np.array([0,0,1,0,0])
        raw=sr.nearest_by_stock(q,[0],embed,rr,ee,k=3)
        got=sr.nearest_by_stock(q,[0],embed,rr,ee,k=3,candle_floor=98)
        self.assertEqual(raw[1][0,1],0)
        np.testing.assert_array_equal(got[0],[[3,1,4]])
        np.testing.assert_array_equal(got[1],[[0,1,0]])
        self.assertGreater(got[2][0,1],raw[2][0,1])
        self.assertLess(sr.similarity_score(got[2][0,2],2),98)
        _,candles,same,moves,wicks=sr.candle_fit(q,embed(rr[:3],ee[:3]),np.ones(3)*99,98)
        np.testing.assert_array_equal(same,[60,0,60])
        np.testing.assert_allclose([candles[0],candles[2],wicks[2],moves[2]],[100,100,100,59])

    def test_net_goal_sellable_days_price_ticks_drawdown_and_cash_basis(self):
        b=np.tile([10.,10.62,9.,10.],(6,20,1))
        b[:,0,1]=15.  # An entry-day spike is never sellable.
        b[0,1,1:3]=[10.63,2.]  # Low may be after the sale.
        b[1,19,1]=10.63
        b[2,2,1]=20.
        b[3,1,0]=8.;b[3,1,2]=7.;b[3,1,1]=11.
        # 1-for-1 bonus and 1 yuan cash on day 2: 4.81 misses and 4.82 clears.
        a=np.ones((6,20));off=np.zeros_like(a)
        a[4,0]=.5;off[4,0]=-.5
        b[4,1:]=[4.5,4.81,4.,4.5];b[4,2,1]=4.82
        b=b*a[...,None]+off[...,None]
        blocked=np.arange(6)==2
        first,worst,price=sr.net_goal_paths(b,a,off,blocked)
        np.testing.assert_array_equal(first,[2,20,0,2,3,0])
        self.assertTrue(np.isnan(worst[2]))
        np.testing.assert_allclose(price[[0,1,4]],[10.63,10.63,4.82])
        np.testing.assert_allclose(worst[[0,3,4]],100*(np.array([9,8,9])/10.01-1))
        b[0,0,0]=np.nan
        with self.assertRaises(ValueError):sr.net_goal_paths(b,a,off,blocked)

    def test_gain_floor_is_per_winner_and_precedes_percentiles(self):
        # An outlier cannot rescue 7/11. Both 8/11 and exactly 8/12 qualify.
        a=np.full((7,20),-.01)
        for k,(up,strong) in enumerate([(11,7),(11,8),(12,8),(12,7),(10,10),(20,14),(20,13)]):
            a[k,:up]=.029999
            a[k,:strong]=.03
        a[0,0]=.50
        a[1,11:]=0.
        raw=np.full_like(a,99.);fits=np.full_like(a,50.);fits[0]=99.
        days=np.zeros_like(a,dtype=int)
        up,_,_,score,order,parts=sr.goal_index(a,raw,np.zeros(7,bool),fits,days,early=np.zeros(7))
        self.assertEqual(up.tolist(),[11,11,12,12,10,20,20])
        self.assertEqual(sr.gain_floor_counts(a).tolist(),[7,8,8,7,10,14,13])
        self.assertEqual(set(order),{1,2,5})
        self.assertTrue(np.isnan(score[[0,3,4,6]]).all())
        np.testing.assert_allclose(parts[order,0],30.)
        self.assertEqual(sr.INDEX_POINTS['early'],15)
        self.assertGreater(sr.INDEX_POINTS['gain'],sr.INDEX_POINTS['rise'])
        self.assertEqual(sr.gain_floor_counts(np.array([.02999999,.03,.03000001,0.,np.nan])),2)
        for count in range(11,21):
            needed=(2*count+2)//3
            self.assertTrue(sr.sufficient_gains(count,needed))
            self.assertFalse(sr.sufficient_gains(count,needed-1))
        # Exact threshold after price division and flat/unfilled cases stay in the full 20.
        v=np.tile(np.array([103.,101.,103.,101.]),(20,1))
        v[8:11,0]=101.;v[11:,0]=100.
        plan=sr.holding_period(np.full(20,100.),v,np.zeros(20,bool))
        self.assertEqual(plan['periods'][0]['gain_floor_count'],8)
        self.assertEqual(plan['days'],4)
        self.assertEqual(plan['periods'][1]['positive_count'],20)
        self.assertEqual(plan['periods'][1]['gain_floor_count'],0)
        blocked=np.arange(20)==0
        self.assertEqual(sr.holding_period(np.full(20,100.),v,blocked)['periods'][0]['gain_floor_count'],7)

    def test_early_close_counts_each_stock_once_from_the_same_entry(self):
        second=np.array([[.06,.08,.0599999,.01,0.,-.05,np.nan]])
        third=np.array([[.12,-.01,.06,.0599999,0.,.11,np.nan]])
        a,b=sr.early_close_counts(second,third)
        self.assertEqual((a.item(),b.item()),(2,2))
        with self.assertRaises(ValueError):
            sr.early_close_counts(second,third[:,:-1])
        with self.assertRaises(ValueError):
            sr.early_close_counts(second,np.nan_to_num(third))
        # With equal shapes, gains and intraday paths, an earlier close carries twice the points.
        r=np.full((3,20),.04)
        _,_,_,_,order,parts=sr.goal_index(r,np.full_like(r,99.),np.zeros(3,bool),
            np.full_like(r,50.),np.zeros_like(r,dtype=int),early=np.array([0.,.5,1.]))
        np.testing.assert_array_equal(order,[2,1,0])
        np.testing.assert_array_equal(parts[:,-1],[0.,7.5,15.])

    def test_goal_index_counts_time_on_all_twenty_including_non_hits(self):
        u=np.full((6,20),.03);s=np.full_like(u,98.);fits=np.full_like(u,50.)
        times=np.zeros_like(u,dtype=int);times[0,:12]=2;times[1,:12]=20;times[2,0]=2
        times[4]=2;times[5]=2;s[4,-1]=97.99999999
        *_,index,order,parts=sr.goal_index(u,s,np.arange(6)==5,fits,times,early=np.zeros(6))
        np.testing.assert_array_equal(order,[0,1,2,3])
        np.testing.assert_allclose(parts[:4,1:3],[[3,3],[3,3/19],[.25,.25],[0,0]])
        self.assertTrue(np.isnan(index[4:]).all())
        self.assertGreater(sr.INDEX_POINTS['similarity'],sum(sr.INDEX_POINTS.values())/2)
        self.assertEqual(sum(sr.INDEX_POINTS.values()),100)
        lo=np.arange(20,dtype=float)*-.1
        h=sr.goal_summary(times[1],lo,np.arange(20)==19)
        self.assertEqual((h['majority_day'],h['waiting'],h['unfilled'],h['cumulative'][-2:]),(20,7,1,[0,12]))
        h=sr.goal_summary(times[3],lo,np.zeros(20,bool))
        self.assertIsNone(h['majority_day']);self.assertIsNone(h['median_days'])
        times[0,0]=1
        with self.assertRaises(ValueError):sr.goal_index(u,s,np.arange(6)==5,fits,times,early=np.zeros(6))


if __name__ == '__main__':
    unittest.main()
