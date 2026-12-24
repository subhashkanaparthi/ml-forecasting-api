# ML Forecasting API

**Portfolio project** by [Manu Subhash Kanaparthi](https://www.linkedin.com/in/subhashkanaparthi). All demo data is **synthetic** (generated, clearly labelled in code and API responses); not a production system.

A dependency-free time-series forecasting pipeline served over FastAPI. The model is ridge regression implemented from scratch (normal equations + Gaussian elimination) over trend, lag and seasonal features — the same pipeline shape used with scikit-learn in production, written out explicitly so the maths is visible.

## Design choices worth noting

- **Time-based validation only.** `backtest()` trains on the past and scores on a future hold-out window. Random splits leak the future into training and flatter the metrics.
- **Always compare to a baseline.** Every backtest also reports a seasonal-naive baseline (repeat last season). A model that cannot beat it is not worth shipping.
- **Metrics:** MAE, RMSE and MAPE, reported for both model and baseline.
- **Synthetic data is labelled as synthetic** everywhere it appears (`synthetic_series()`, `/demo/backtest` response, sample CSV header).

## Run it

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload   # from this directory
```

```bash
# Backtest on labelled synthetic data
curl localhost:8000/demo/backtest

# Forecast from your own history (>= 30 points)
curl -X POST localhost:8000/forecast -H 'Content-Type: application/json' \
  -d '{"history": [101, 115, 108, "..."], "horizon": 7, "season": 7}'
```

Sample data: [`data/synthetic_daily_series.csv`](data/synthetic_daily_series.csv) (synthetic).

## Tests

Core pipeline is standard-library only:

```bash
python -m unittest discover -s tests -v
```

Includes a test asserting the model beats the seasonal-naive baseline on the synthetic series.

## Skills demonstrated

Python, FastAPI, forecasting, feature engineering (lag/seasonal), ridge regression, time-series validation, baseline comparison, unit testing.
