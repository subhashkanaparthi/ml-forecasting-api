"""Pure-Python time-series forecasting pipeline.

Portfolio project, dependency-free on purpose: ridge regression solved
via normal equations, lag + seasonal features, time-based (never random)
train/test split, and MAE / RMSE / MAPE reporting. The same pipeline
shape transfers directly to scikit-learn in production code.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass


def synthetic_series(n: int = 180, seed: int = 42) -> list[float]:
    """SYNTHETIC demo data: trend + weekly seasonality + noise.

    Clearly synthetic — generated, not observed from any real system.
    """
    rng = random.Random(seed)
    return [round(100 + 0.3 * t + 15 * math.sin(2 * math.pi * t / 7)
                  + rng.gauss(0, 4), 2) for t in range(n)]


def _features(series: list[float], t: int, season: int) -> list[float]:
    """Features for predicting series[t] from history before t."""
    return [1.0, float(t), series[t - 1], series[t - season],
            sum(series[t - season:t]) / season]


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-12:
            raise ValueError("Singular matrix; increase ridge penalty")
        m[col], m[pivot] = m[pivot], m[col]
        for r in range(col + 1, n):
            factor = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= factor * m[col][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (m[i][n] - sum(m[i][j] * x[j] for j in range(i + 1, n))) / m[i][i]
    return x


@dataclass
class RidgeForecaster:
    season: int = 7
    ridge: float = 1.0
    weights: list[float] | None = None

    def fit(self, series: list[float]) -> "RidgeForecaster":
        if len(series) <= self.season + 2:
            raise ValueError("Series too short for seasonal features")
        rows = [_features(series, t, self.season)
                for t in range(self.season, len(series))]
        targets = series[self.season:]
        dim = len(rows[0])
        xtx = [[sum(r[i] * r[j] for r in rows) + (self.ridge if i == j and i else 0)
                for j in range(dim)] for i in range(dim)]
        xty = [sum(r[i] * y for r, y in zip(rows, targets)) for i in range(dim)]
        self.weights = _solve(xtx, xty)
        return self

    def predict_next(self, history: list[float]) -> float:
        if self.weights is None:
            raise ValueError("Model is not fitted")
        feats = _features(history + [0.0], len(history), self.season)
        return sum(w * f for w, f in zip(self.weights, feats))

    def forecast(self, history: list[float], horizon: int) -> list[float]:
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        extended = list(history)
        out = []
        for _ in range(horizon):
            nxt = self.predict_next(extended)
            out.append(round(nxt, 2))
            extended.append(nxt)
        return out


def metrics(actual: list[float], predicted: list[float]) -> dict:
    if len(actual) != len(predicted) or not actual:
        raise ValueError("actual/predicted must be non-empty and equal length")
    errors = [a - p for a, p in zip(actual, predicted)]
    mae = sum(abs(e) for e in errors) / len(errors)
    rmse = math.sqrt(sum(e * e for e in errors) / len(errors))
    mape = sum(abs(e / a) for e, a in zip(errors, actual) if a != 0) / len(errors)
    return {"mae": round(mae, 3), "rmse": round(rmse, 3),
            "mape_pct": round(mape * 100, 2)}


def backtest(series: list[float], test_size: int = 28,
             season: int = 7) -> dict:
    """Time-based hold-out: train on the past, score on the future."""
    if not 0 < test_size < len(series) - season:
        raise ValueError("test_size out of range")
    train, test = series[:-test_size], series[-test_size:]
    model = RidgeForecaster(season=season).fit(train)
    predicted = model.forecast(train, test_size)
    # Seasonal-naive baseline: repeat last season. A model that cannot
    # beat this is not worth shipping.
    naive = [train[-season + (i % season)] for i in range(test_size)]
    return {"model": metrics(test, predicted),
            "seasonal_naive_baseline": metrics(test, naive),
            "test_size": test_size}
