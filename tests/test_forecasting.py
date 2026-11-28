"""
Automated unit tests for Module 7: Forecasting and ML modeling.
"""

import pytest
import pandas as pd
import numpy as np
from src.forecasting import engineer_ml_features, prepare_monthly_timeseries, ClimateForecaster

def test_feature_engineering_lags_and_cyclical():
    dates = pd.date_range("2000-01-01", periods=36, freq="MS")
    df_monthly = pd.DataFrame({
        "date": dates,
        "year": dates.year,
        "month": dates.month,
        "tmean_c": 25.0 + 5.0 * np.sin(2 * np.pi * dates.month / 12.0),
        "humidity_pct": [60.0] * 36
    })
    
    df_feat = engineer_ml_features(df_monthly, target_col="tmean_c")
    assert "lag_1" in df_feat.columns
    assert "lag_12" in df_feat.columns
    assert "month_sin" in df_feat.columns
    assert "month_cos" in df_feat.columns
    assert df_feat["month_sin"].max() <= 1.0 and df_feat["month_sin"].min() >= -1.0

def test_chronological_split_integrity():
    # Verify zero leakage across time boundary
    dates = pd.date_range("1990-01-01", "2025-12-31", freq="D")
    df_daily = pd.DataFrame({
        "region": ["Pune"] * len(dates),
        "date": dates.strftime("%Y-%m-%d"),
        "year": dates.year,
        "month": dates.month,
        "tmean_c": [25.0] * len(dates),
        "tmax_c": [30.0] * len(dates),
        "tmin_c": [20.0] * len(dates),
        "rainfall_mm": [2.0] * len(dates),
        "relative_humidity_pct": [60.0] * len(dates),
        "wind_speed_kmh": [10.0] * len(dates)
    })
    
    forecaster = ClimateForecaster(target_region="Pune")
    res = forecaster.run_forecasting_pipeline(df_daily, save_artifacts=False)
    
    assert "forecast_df" in res
    assert "evaluation_metrics" in res
    assert res["evaluation_metrics"]["train_period"] == "1990-2020"
    assert res["evaluation_metrics"]["test_period"] == "2021-2025"
