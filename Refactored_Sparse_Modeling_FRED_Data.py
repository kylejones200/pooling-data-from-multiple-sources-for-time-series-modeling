"""Generated from Jupyter notebook: Sparse Modeling for Time Series Forecasting with timesmith and plotsmith

Magics and shell lines are commented out. Run with a normal Python interpreter."""


# --- code cell ---

import numpy as np
import pandas as pd
import plotsmith as ps
import timesmith as ts
from sklearn.linear_model import LassoCV
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler


def main():
    # timesmith provides unified API for time series operations
    # plotsmith provides enhanced visualization capabilities

    print("Libraries loaded successfully!")
    print("timesmith: unified time series operations")
    print("plotsmith: enhanced visualizations")


    # --- code cell ---

    # Define the economic series we want to analyzeseries_list = ['WTISPLC', 'CPIAUCNS', 'INDPRO', 'UNRATE', 'T10Y2Y']start_date = '2000-01-01'# Load multiple FRED series# Load multiple FRED series using timesmith# timesmith simplifies loading multiple seriesdf_dict = {}for series_id in series_list:    df_dict[series_id] = ts.load_fred(series_id, start=start_date)# Combine into a single DataFramedf = pd.DataFrame()for series_id, series_data in df_dict.items():    if not series_data.empty:        # Rename column to lowercase for consistency        series_data = series_data.to_frame(name=series_id.lower())        df = pd.concat([df, series_data], axis=1)df = df.dropna()print(f"Loaded {len(df)} observations for {len(df.columns)} series")print(df.head())print("\nSeries:", df.columns.tolist())


    # --- code cell ---

    # Resample to monthly frequency using timesmith
    # timesmith provides resample_ts() for resampling time series
    # Convert DataFrame columns to Series and resample each
    # Note: Use 'ME' (Month End) instead of 'M' (deprecated in newer pandas)
    df_monthly = pd.DataFrame()
    for col in df.columns:
        series_resampled = ts.resample_ts(df[col], freq="ME", method="mean")
        df_monthly[col] = series_resampled

    df = df_monthly.dropna()
    print(f"After resampling: {len(df)} monthly observations")
    print(df.head())


    # --- code cell ---

    # timesmith provides built-in lag feature creation using LagFeaturizer# Create lag features for all columnslag_feat = ts.LagFeaturizer(lags=[1, 2, 3])# Apply to each column and combinedf_lagged = pd.DataFrame()for col in df.columns:    lagged_col = lag_feat.fit_transform(df[col])    # Add lagged features to the dataframe    for lag_col in lagged_col.columns:        df_lagged[f'{col}_{lag_col}'] = lagged_col[lag_col]# Also keep original columnsfor col in df.columns:    df_lagged[col] = df[col]df_lagged = df_lagged.dropna()print(f"Created {len(df_lagged.columns)} features (including {len(df.columns)} original)")print(df_lagged.head())# Let's create a DataFrame with all lag features manually using the timesmith patterndf_lagged = df.copy()# Create lag features for each columnfor col in df.columns:    for lag in [1, 2, 3]:        df_lagged[f'{col}_lag{lag}'] = df[col].shift(lag)df_lagged = df_lagged.dropna()print(f"After creating lag features: {len(df_lagged)} observations, {len(df_lagged.columns)} features")print("Feature columns:", [c for c in df_lagged.columns if 'lag' in c][:10])


    # --- code cell ---

    # Set target variable for crude oil price prediction
    target = "wtisplc"  # WTI Spot Price
    X = df_lagged.drop(columns=[target])
    y = df_lagged[target]

    print(f"Features (X): {X.shape}")
    print(f"Target (y): {y.shape}")
    print(f"\nFeature columns ({len(X.columns)}):")
    print(X.columns.tolist()[:10], "...")


    # --- code cell ---

    # timesmith doesn't have a built-in sparse_forecast function, so we use scikit-learn directly
    # However, timesmith provides TimeSeriesSplit which we can use
    # Note: timesmith has SlidingWindowSplit and ExpandingWindowSplit for time series cross-validation

    # Use TimeSeriesSplit for proper time series cross-validation
    tscv = TimeSeriesSplit(n_splits=5)

    # Create LASSO model with cross-validation
    # timesmith pattern: use standard scikit-learn but with timesmith's splitter
    lasso_model = LassoCV(cv=tscv, max_iter=10000, random_state=42)

    # Scale features (timesmith doesn't have a built-in scaler, so we use sklearn's StandardScaler)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Fit the model
    lasso_model.fit(X_scaled, y)

    # Make predictions
    y_pred = lasso_model.predict(X_scaled)

    # Calculate MSE
    mse = mean_squared_error(y, y_pred)
    print(f"Mean Squared Error: {mse:.2f}")
    print(f"R² Score: {lasso_model.score(X_scaled, y):.4f}")
    print(
        f"Number of features selected: {np.sum(lasso_model.coef_ != 0)} out of {len(X.columns)}"
    )


    # --- code cell ---

    # Extract selected features (non-zero coefficients)
    coef_series = pd.Series(lasso_model.coef_, index=X.columns)
    selected_features = coef_series[coef_series != 0].sort_values()

    print(f"Selected features ({len(selected_features)}):")
    print(selected_features)

    # plotsmith makes it easy to visualize selected features
    # plot_bar needs x and height parameters separately
    ps.plot_bar(
        x=selected_features.index,
        height=selected_features.values,
        title="Selected Features (Non-Zero Coefficients)",
        xlabel="Feature",
        ylabel="Coefficient Value",
        horizontal=True,  # Horizontal bars for better feature name readability
        figsize=(10, max(6, len(selected_features) * 0.3)),
    )


    # --- code cell ---

    # Visualize the forecast with plotsmith
    # Create forecast predictions as a Series with same index as y
    y_pred_series = pd.Series(y_pred, index=y.index)

    # Use plotsmith's plot_model_comparison for comparing forecasts
    # plot_model_comparison expects: data (actual), models (dict of name: predictions)
    ps.plot_model_comparison(
        data=y,
        models={"LASSO Forecast": y_pred_series},
        title="Crude Oil Price Forecast with Sparse Regression",
        xlabel="Date",
        ylabel="Price (USD)",
        figsize=(12, 6),
    )

    # Alternatively, use plot_timeseries for a cleaner view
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


if __name__ == "__main__":
    main()
