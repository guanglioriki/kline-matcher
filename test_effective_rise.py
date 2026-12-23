"""Effective-rise labels and signed scores use only 20 actual future bars."""
import copy
from datetime import date, timedelta
import unittest

from matcher import _effective_rise, _followup_outcome


class EffectiveRiseTests(unittest.TestCase):
    def test_mean_uses_only_the_final_five_sessions_of_each_horizon(self):
        values=[100]+[80]*15+[104]*5
        rows=[dict(date=str(date(2020,1,1)+timedelta(days=i)),open=c,high=c,low=c,close=c)
              for i,c in enumerate(values)]
        five=_followup_outcome(rows,0,horizon=5)
        twenty=_followup_outcome(rows,0,horizon=20)
        self.assertFalse(five['qualified'])
        self.assertAlmostEqual(five['future5_mean_return_pct'],-20.)
        self.assertTrue(twenty['qualified'])
        self.assertAlmostEqual(twenty['last5_mean_return_pct'],4.)

    def test_user_selected_threshold_and_sustained_mean(self):
        self.assertTrue(_effective_rise(100,103,101)['qualified'])
        for final,mean in ((102.99,110),(104,99),(110,100)):
            self.assertFalse(_effective_rise(100,final,mean)['qualified'])
        pullback=_effective_rise(100,101.7741,99.747)
        self.assertFalse(pullback['qualified'])
        self.assertAlmostEqual(pullback['index_contribution_pct'],-.253)
        self.assertAlmostEqual(_effective_rise(100,95,97)['index_contribution_pct'],-5.)
        self.assertAlmostEqual(_effective_rise(100,102,101)['index_contribution_pct'],0.)
        self.assertAlmostEqual(_effective_rise(100,104,101)['index_contribution_pct'],4.)

    def test_day21_and_temporary_high_cannot_turn_loss_into_win(self):
        rows=[]
        for i in range(41):
            close=100 if i==0 else 95
            rows.append(dict(date=str(date(2020,1,1)+timedelta(days=i)),open=close,
                             high=close+1,low=close-1,close=close))
        rows[3]['high']=160
        outcome=_followup_outcome(rows,0)
        self.assertFalse(outcome['qualified'])
        self.assertAlmostEqual(outcome['day20_return_pct'],-5.)
        changed=copy.deepcopy(rows)
        for bar in changed[21:]:bar.update(open=1000,high=1001,low=999,close=1000)
        self.assertEqual(_followup_outcome(changed,0),outcome)
        self.assertIsNone(_followup_outcome(rows[:20],0)['qualified'])
        self.assertEqual(_followup_outcome(rows[:20],0)['status'],'insufficient_future')
        damaged=copy.deepcopy(rows);damaged[10]['close']=None
        self.assertEqual(_followup_outcome(damaged,0)['status'],'invalid_price')


if __name__=='__main__':unittest.main()
