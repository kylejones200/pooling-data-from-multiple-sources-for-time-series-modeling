"""Pool FRED series, build lags, and fit a time-series CV LASSO for WTI (WTISPLC).

Replaces the broken notebook (placeholder *smith packages and invalid embedded
code strings). Dependencies: pandas, pandas_datareader, matplotlib, scikit-learn.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from pandas_datareader.data import DataReader
from sklearn.linear_model import LassoCV
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SERIES_LIST = ["WTISPLC", "CPIAUCNS", "INDPRO", "UNRATE", "T10Y2Y"]
START_DATE = "2000-01-01"
TARGET = "wtisplc"
LAGS = (1, 2, 3)
TS_SPLITS = 5


def fetch_fred(series_ids: list[str], start: str = START_DATE) -> pd.DataFrame:
    """Load multiple FRED codes and merge on the date index (lowercase column names)."""
    parts = []
    for sid in series_ids:
        chunk = DataReader(sid, "fred", start)
        parts.append(chunk.rename(columns={sid: sid.lower()}))
    return pd.concat(parts, axis=1).dropna()


def create_lag_features(df: pd.DataFrame, lags: tuple[int, ...] = LAGS) -> pd.DataFrame:
    """Append lag_k columns for each input column; drop rows with NaN from shifting."""
    out = df.copy()
    for col in df.columns:
        for lag in lags:
            out[f"{col}_lag{lag}"] = df[col].shift(lag)
    return out.dropna()


def main() -> None:
    root = Path(__file__).resolve().parent
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    df = fetch_fred(list(SERIES_LIST), START_DATE)
    df = df.resample("ME").mean().dropna()

    df_lagged = create_lag_features(df, LAGS)
    y = df_lagged[TARGET]
    X = df_lagged.drop(columns=[TARGET])

    tscv = TimeSeriesSplit(n_splits=TS_SPLITS)
    model = make_pipeline(
        StandardScaler(),
        LassoCV(cv=tscv, max_iter=10_000, random_state=42),
    )
    model.fit(X, y)
    pred = model.predict(X)
    mse = mean_squared_error(y, pred)
    print(f"Mean Squared Error (in-sample): {mse:.2f}")

    lasso: LassoCV = model.named_steps["lassocv"]
    coef = pd.Series(lasso.coef_, index=X.columns)
    selected = coef[coef != 0]
    print(f"Selected features: {len(selected)} of {len(X.columns)}")

    plt.figure(figsize=(10, 4))
    selected.sort_values().plot(kind="barh")
    plt.title("Selected features (non-zero LASSO coefficients)")
    plt.tight_layout()
    plt.savefig(img_dir / "lasso_selected_features.png", dpi=150)
    plt.show()

    plt.figure(figsize=(12, 4))
    plt.plot(y.index, y, label="Actual")
    plt.plot(y.index, pred, label="LASSO forecast", alpha=0.7)
    plt.title("Crude oil (WTI) — sparse regression vs actual (in-sample)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(img_dir / "lasso_forecast.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
