"""FastAPI service for the forecasting pipeline.

Run:  uvicorn app.main:app --reload   (from the project root)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastapi import FastAPI  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from forecast import RidgeForecaster, backtest, synthetic_series  # noqa: E402

app = FastAPI(title="ML Forecasting API (portfolio project, synthetic data)")


class ForecastIn(BaseModel):
    history: list[float] = Field(min_length=30)
    horizon: int = Field(default=7, ge=1, le=90)
    season: int = Field(default=7, ge=2, le=366)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/forecast")
def forecast(body: ForecastIn) -> dict:
    model = RidgeForecaster(season=body.season).fit(body.history)
    return {"forecast": model.forecast(body.history, body.horizon),
            "horizon": body.horizon}


@app.get("/demo/backtest")
def demo_backtest() -> dict:
    """Backtest on clearly-labelled synthetic data."""
    return {"data": "synthetic (generated demo data)",
            **backtest(synthetic_series())}
