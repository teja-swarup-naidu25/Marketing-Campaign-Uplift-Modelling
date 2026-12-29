import unittest
import numpy as np
from src.evaluation import uplift_metrics, ate_with_ci
import pandas as pd


class UpliftMetricTests(unittest.TestCase):
    def test_uplift_metrics_are_finite(self):
        y = np.array([1,0,1,0,0,1,0,0], dtype=float)
        w = np.array([1,0,1,0,1,0,1,0])
        score = np.array([.9,.8,.7,.6,.5,.4,.3,.2])
        metrics, curve = uplift_metrics(y,w,score)
        self.assertTrue(np.isfinite(metrics["auuc"]))
        self.assertTrue(np.isfinite(metrics["qini_coefficient"]))
        self.assertEqual(len(curve[0]),len(y))

    def test_ate_zero_effect(self):
        d = pd.DataFrame({"segment":["T","T","C","C"],"y":[0,1,0,1]})
        out = ate_with_ci(d,"T","y","C")
        self.assertAlmostEqual(out["effect"],0.0)


if __name__ == "__main__":
    unittest.main()
