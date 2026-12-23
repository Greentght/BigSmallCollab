import unittest
from experiments.bidir import report_wcc_linear_pre_sweep as r
import numpy as np

class LinearPreSweepReportTests(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(len(r.ALPHAS),19)
        self.assertEqual((r.ALPHAS[0],r.ALPHAS[-1]),(.1,1.))
    def test_balanced_accuracy(self):
        y=np.array([0,0,0,1])
        logits=np.array([[2.,0.]]*4)
        self.assertEqual(r.ba(y,logits),50.)
    def test_ties(self):
        cs=[(1,.5),(0,.9),(0,.25),(0,.75),(0,.5)]
        self.assertEqual(r.choose(cs,{c:70. for c in cs}),(0,.5))
        self.assertEqual(r.choose([(0,.25),(0,.75)],{(0,.25):1.,(0,.75):1.}),(0,.25))
        self.assertEqual(r.choose([(0,.5),(1,.5)],{(0,.5):70.,(1,.5):70.+5e-11}),(0,.5))
    def test_heldout_all_seeds_excluded(self):
        a,b=(0,.5),(1,.5)
        v={1:{a:100.,b:0.},2:{a:0.,b:100.},3:{a:0.,b:100.}}
        self.assertEqual(r.select_folds(v,(1,2,3),(a,b))[1],b)
        v[1]={a:0.,b:100.}
        self.assertEqual(r.select_folds(v,(1,2,3),(a,b))[1],b)

if __name__=="__main__": unittest.main()

