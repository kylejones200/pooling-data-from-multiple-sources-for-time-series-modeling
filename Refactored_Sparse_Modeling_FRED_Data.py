"""Generated from Jupyter notebook: Sparse Modeling for Time Series Forecasting with timesmith and plotsmith

Magics and shell lines are commented out. Run with a normal Python interpreter."""

import numpy as np
import pandas as pd
import plotsmith as ps
import timesmith as ts
from sklearn.linear_model import LassoCV
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler


def main():
    print("Libraries loaded successfully!")
    print("timesmith: unified time series operations")
    print("plotsmith: enhanced visualizations")
    df_monthly = pd.DataFrame()
    for col in df.columns:
        series_resampled = ts.resample_ts(df[col], freq="ME", method="mean")
        df_monthly[col] = series_resampled
    df = df_monthly.dropna()
    print(f"After resampling: {len(df)} monthly observations")
    print(df.head())
    target = "wtisplc"
    X = df_lagged.drop(columns=[target])
    y = df_lagged[target]
    print(f"Features (X): {X.shape}")
    print(f"Target (y): {y.shape}")
    print(f"\nFeature columns ({len(X.columns)}):")
    print(X.columns.tolist()[:10], "...")
    tscv = TimeSeriesSplit(n_splits=5)
    lasso_model = LassoCV(cv=tscv, max_iter=10000, random_state=42)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    lasso_model.fit(X_scaled, y)
    y_pred = lasso_model.predict(X_scaled)
    mse = mean_squared_error(y, y_pred)
    print(f"Mean Squared Error: {mse:.2f}")
    print(f"R² Score: {lasso_model.score(X_scaled, y):.4f}")
    print(
        f"Number of features selected: {np.sum(lasso_model.coef_ != 0)} out of {len(X.columns)}"
    )
    coef_series = pd.Series(lasso_model.coef_, index=X.columns)
    selected_features = coef_series[coef_series != 0].sort_values()
    print(f"Selected features ({len(selected_features)}):")
    print(selected_features)
    ps.plot_bar(
        x=selected_features.index,
        height=selected_features.values,
        title="Selected Features (Non-Zero Coefficients)",
        xlabel="Feature",
        ylabel="Coefficient Value",
        horizontal=True,
        figsize=(10, max(6, len(selected_features) * 0.3)),
    )
    y_pred_series = pd.Series(y_pred, index=y.index)
    ps.plot_model_comparison(
        data=y,
        models={"LASSO Forecast": y_pred_series},
        title="Crude Oil Price Forecast with Sparse Regression",
        xlabel="Date",
        ylabel="Price (USD)",
        figsize=(12, 6),
    )
    forecast_comparison = pd.DataFrame(
        {"Actual": y, "LASSO Forecast": y_pred_series}, index=y.index
    )
    ps.plot_timeseries(
        forecast_comparison,
        title="Crude Oil Price: Actual vs LASSO Forecast",
        xlabel="Date",
        ylabel="Price (USD)",
        figsize=(14, 6),
    )


def main() -> None:
    main()


if __name__ == "__main__":
    main()
