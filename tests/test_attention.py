"""无须原始研究数据即可运行的检查。"""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import attention as a


class AttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel, cls.daily = a.demo_data()
        cls.p, _ = a.clean_panel(cls.panel)
        cls.market = a.monthly_market(cls.daily)
        cls.d = a.build_features(cls.p, cls.market)
        cls.train, cls.valid, cls.test = a.split_time(cls.d)

    def test_panel_and_periods(self):
        self.assertEqual(self.p.iso3.nunique(), 8)
        self.assertEqual([len(x) for x in (self.train, self.valid, self.test)], [576, 192, 192])
        self.assertEqual(str(self.test.month.min()), "2023-12")
        self.assertEqual(str(self.test.target.min()), "2024-01")
        self.assertEqual(str(self.train.target.max()), "2021-12")
        self.assertFalse(self.d.duplicated(["iso3", "target"]).any())

    def test_reject_invalid_input(self):
        for panel in [self.panel.iloc[1:], pd.concat([self.panel, self.panel.iloc[:1]])]:
            with self.assertRaises(ValueError):
                a.clean_panel(panel)
        with self.assertRaises(ValueError):
            a.monthly_market(self.daily.drop(index=20))

    def test_daily_to_monthly(self):
        prices = self.daily.set_index("date").close
        expected = np.log(prices["2015-12-31"] / prices["2015-11-30"])
        self.assertAlmostEqual(self.market.loc["2015-12", "ret"], expected)

    def test_threshold_and_lag(self):
        first = self.d.iloc[0]
        self.assertAlmostEqual(first.q75, np.quantile(self.p.gt_btc.iloc[:12], .75))
        self.assertAlmostEqual(first.risk, np.log1p(self.p.gpr_all.iloc[10]))
        self.assertAlmostEqual(first.risk_change, first.risk - np.log1p(self.p.gpr_all.iloc[9]))
        const = self.p.assign(gt_btc=0)
        flat = a.build_features(const, self.market)
        self.assertEqual(flat.y.sum(), 0)
        self.assertFalse(flat.high.any())

    def test_future_change_does_not_modify_current_features(self):
        p = self.p.copy()
        p.loc[p.month >= "2024-01", ["gt_btc", "gpr_all"]] = [100, 999]
        other = a.build_features(p, self.market)
        rows = self.d.target <= "2024-01"
        pd.testing.assert_frame_equal(self.d.loc[rows, a.B], other.loc[rows, a.B])
        self.assertTrue((self.d.loc[rows, "y"] != other.loc[rows, "y"]).any())

    def test_evaluation(self):
        with self.assertRaises(ValueError):
            a.predict(self.test, self.train)
        out = a.predict(self.train, self.valid)
        expected = self.train.groupby("high").y.mean()
        self.assertTrue(np.allclose(out.M0, out.high.map(expected)))
        self.assertTrue(out[["M0", "A", "B"]].apply(lambda col: col.between(0, 1).all()).all())
        states, monthly = a.breakdown(out)
        self.assertEqual(len(monthly), 24)
        self.assertAlmostEqual(states.loc["整体", "改善量"], out.loss_A.mean() - out.loss_B.mean())
        self.assertAlmostEqual(monthly["改善量"].mean(), out.gain.mean())

    def test_saved_result_consistency(self):
        tables = Path(__file__).resolve().parents[1] / "reports/tables"
        scores = pd.read_csv(tables / "scores.csv")
        months = pd.read_csv(tables / "months.csv")
        test = scores[scores["阶段"] == "测试"].set_index("模型")
        self.assertEqual(months["样本数"].sum(), 1392)
        self.assertEqual(months["目标月份"].nunique(), 24)
        self.assertAlmostEqual(months["改善量"].mean(),
                               test.loc["A", "Brier"] - test.loc["B", "Brier"])


if __name__ == "__main__":
    unittest.main()
