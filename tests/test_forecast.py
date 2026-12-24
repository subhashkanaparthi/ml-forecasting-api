import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from forecast import (RidgeForecaster, backtest, metrics,  # noqa: E402
                      synthetic_series)


class ForecastTests(unittest.TestCase):
    def setUp(self):
        self.series = synthetic_series(180, seed=42)

    def test_synthetic_series_is_deterministic(self):
        self.assertEqual(synthetic_series(10), synthetic_series(10))
        self.assertEqual(len(self.series), 180)

    def test_forecast_length_and_type(self):
        model = RidgeForecaster().fit(self.series)
        out = model.forecast(self.series, horizon=14)
        self.assertEqual(len(out), 14)
        self.assertTrue(all(isinstance(v, float) for v in out))

    def test_unfitted_model_rejected(self):
        with self.assertRaises(ValueError):
            RidgeForecaster().forecast(self.series, 7)

    def test_short_series_rejected(self):
        with self.assertRaises(ValueError):
            RidgeForecaster().fit([1.0, 2.0, 3.0])

    def test_metrics_perfect_prediction(self):
        m = metrics([10.0, 20.0], [10.0, 20.0])
        self.assertEqual(m, {"mae": 0.0, "rmse": 0.0, "mape_pct": 0.0})

    def test_backtest_beats_seasonal_naive_on_synthetic(self):
        result = backtest(self.series, test_size=28)
        self.assertLess(result["model"]["mae"],
                        result["seasonal_naive_baseline"]["mae"])


if __name__ == "__main__":
    unittest.main()
