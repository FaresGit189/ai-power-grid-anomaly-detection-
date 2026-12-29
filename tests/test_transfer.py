import unittest
import numpy as np
import pandas as pd
from gridstudy.transfer import context, threshold, metrics, select_snapshots, matched_pool, ROLES

class TransferTests(unittest.TestCase):
    def test_peer_context(self):
        residual, median, robust = context(1.03,np.array([.99,1.,1.01]))
        self.assertAlmostEqual(residual,.03)
        self.assertAlmostEqual(median,1.)
        self.assertAlmostEqual(robust,3.)
        self.assertAlmostEqual(context(1.01,np.ones(3))[2],10.)

    def test_threshold_and_ties(self):
        x=np.arange(100.)
        t=threshold(x,.05)
        self.assertLessEqual((x>t).mean(),.05)
        self.assertEqual(threshold(np.ones(20),.05),1.)
        with self.assertRaises(ValueError): threshold([], .05)

    def test_metrics(self):
        m=metrics([0,0,1,1],[.1,.7,.8,.9],.5)
        self.assertEqual(m['fpr'],.5)
        self.assertEqual(m['recall'],1.)
        self.assertEqual(m['auc'],1.)
        self.assertTrue(np.isnan(metrics([0,0],[.1,.2],.5)['ap']))

    def test_group_sampling(self):
        df=pd.DataFrame([(g,'fit',s,t,b) for g in ['a','b'] for s in range(4) for t in range(2) for b in range(3)],columns=['grid','role','scenario','step','bus'])
        sampled=select_snapshots(df,4,42)
        self.assertEqual(len(sampled),12)
        self.assertTrue((sampled.groupby(['grid','scenario','step']).size()==3).all())
        self.assertEqual(len(matched_pool(df,['a','b'],'fit',8,42)),24)
        self.assertEqual(sum(len(s) for s in ROLES.values()),len(set().union(*map(set,ROLES.values()))))

if __name__=='__main__': unittest.main()
