import unittest
import numpy as np
from experiments.bidir.wcc_linear_scale_outer import scale,jobs
class ScaleTest(unittest.TestCase):
    def test_global_std(self):
        a=np.array([[1.,2.],[3.,7.]])
        b=np.array([[2.,3.],[4.,8.]])
        r=scale(a,b)
        self.assertAlmostEqual(r["scale"],a.std()/b.std())
        self.assertGreater(r["scale"],0)
        self.assertAlmostEqual(scale(a,2*a)["scale"],.5)
    def test_invalid(self):
        for a,b in [([[1,2]],[[0,0]]),([[1,1]],[[0,1]]),([[1,np.nan]],[[1,2]]),([[1,2]],[[1,np.inf]]),([[1,2]],[[1,2,3]])]:
            with self.assertRaises(ValueError):scale(a,b)
    def test_coverage(self):
        j=jobs()
        self.assertEqual(len(j),243)
        self.assertEqual(len(set(j)),243)
        self.assertEqual({t for t,_,_,_ in j},{"neurogpt","cbramod","mirepnet"})
if __name__=="__main__":unittest.main()

