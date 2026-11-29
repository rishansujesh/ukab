from datetime import date
import unittest

import numpy as np

from features import CUTOFF, neutral_targets, produce
from study import confidence, feedback

def bout(i,day,a,b,winner):
    return dict(id=i,day=day,a=a,b=b,winner=winner,rounds=1,seconds=180,
                time_format='3 Rnd (5-5-5)',weight_class='Lightweight',title=False)

def features_equal(left,right):
    return np.allclose(list(left.values()),list(right.values()),equal_nan=True)

class TimelineTests(unittest.TestCase):
    def test_historical_cards_update_only_later_dates(self):
        d1=date(2025,1,1)
        d2=date(2025,1,8)
        fights=[bout(1,d1,1,2,1),bout(2,d1,1,3,1),bout(3,d2,1,2,1)]
        target=[fights[0],fights[1],fights[2]]
        result=produce(fights,[],[],[],target)
        self.assertEqual(result[0][4],.5)
        self.assertEqual(result[1][4],.5)
        self.assertGreater(result[2][4],.5)

    def test_strict_snapshot_ignores_post_origin_history(self):
        d1=date(2025,1,1)
        d2=date(2025,1,8)
        d3=date(2025,1,15)
        early=bout(1,d1,1,2,1)
        target=[bout(3,d3,1,2,None)]
        one=produce([early,bout(2,d2,1,2,1)],[],[],[],target,freeze=d1)[0]
        two=produce([early,bout(2,d2,1,2,2)],[],[],[],target,freeze=d1)[0]
        self.assertTrue(features_equal(one[2],two[2]))
        self.assertTrue(features_equal(one[3],two[3]))
        self.assertEqual(one[4],two[4])

    def test_strict_external_targets_need_no_result_or_stats(self):
        d1=CUTOFF
        d2=date(2026,5,1)
        out=produce([bout(1,d1,1,2,1)],[],[],[],
                    [dict(id=2,day=d2,a=1,b=2,weight_class='Lightweight',title=False)],freeze=CUTOFF)
        self.assertEqual(len(out),1)
        self.assertGreater(out[0][4],.5)

    def test_neutral_orientation_uses_names(self):
        raw=[dict(id=1,a=10,b=11)]
        rows=neutral_targets(raw,[dict(id=10,full_name='Zed'),dict(id=11,full_name='Amy')])
        self.assertEqual((rows[0]['a'],rows[0]['b']),(11,10))

    def test_future_feedback_cannot_change_same_card_predictions(self):
        days=[1,1,2,3]
        p=np.array([.8,.3,.7,.6])
        a=feedback(p,np.array([1,0,1,0]),days)
        b=feedback(p,np.array([0,1,1,0]),days)
        self.assertTrue(np.allclose(a[:2],b[:2]))
        self.assertNotEqual(a[2],b[2])

    def test_confidence_for_both_sides(self):
        report=confidence([0,1,1],[.2,.7,.52])
        cut=report['cutoffs']['0.7']
        self.assertEqual((cut['n'],cut['correct']),(2,2))

if __name__=='__main__':
    unittest.main()
