import unittest
import numpy as np
from experiments.bidir.wcc_linear_scale_eval import fit_scale,fuse,evaluate
class FinalEvalTest(unittest.TestCase):
    def test_calibration_only(self):
        main=np.array([[0.,2.],[3.,-1.]])
        aux=main*2
        stats=fit_scale(main,aux)
        self.assertEqual(stats["scale"],.5)
        np.testing.assert_allclose(fuse(main,aux,stats),main)
        calls=[]
        def predictor(x):
            calls.append(x)
            return (main,aux) if x=="cal" else (main*3,aux*9)
        pred,s=evaluate(predictor,"cal","test")
        self.assertEqual(calls,["cal","test"])
        self.assertEqual(s,stats)
        np.testing.assert_allclose(pred,.5*main*3+.5*.5*aux*9)
    def test_invalid(self):
        with self.assertRaises(ValueError):fit_scale([[1,2]],[[0,0]])
        with self.assertRaises(ValueError):fit_scale([[1,np.nan]],[[1,2]])
        with self.assertRaises(ValueError):fuse([[1,2]],[[1,2]],dict(scale=-1,n_classes=2))
if __name__=="__main__":unittest.main()

