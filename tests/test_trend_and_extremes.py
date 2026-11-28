"""
Automated unit tests for Module 4 (Trends) and Module 5 (Extreme Weather).
"""

import pytest
import numpy as np
import pandas as pd
from src.trend_analysis import calculate_mann_kendall, analyze_climate_trends
from src.extreme_weather import ExtremeWeatherDetector

def test_mann_kendall_monotonic_trend():
    x = np.arange(1990, 2025)
    # Monotonic increasing sequence
    y = 20.0 + 0.05 * (x - 1990)
    mk_res = calculate_mann_kendall(x, y)
    
    assert mk_res["sen_slope"] > 0
    assert mk_res["p_value"] < 0.05
    assert "Statistically Significant Upward" in mk_res["trend"]

def test_extreme_detection_adaptive_percentiles():
    np.random.seed(42)
    n = 1000
    df = pd.DataFrame({
        "region": ["Pune"] * n,
        "date": pd.date_range("2000-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
        "year": pd.date_range("2000-01-01", periods=n, freq="D").year,
        "agro_climatic_zone": ["Western Ghats"] * n,
        "tmax_c": np.random.normal(30.0, 3.0, n),
        "tmin_c": np.random.normal(18.0, 2.0, n),
        "rainfall_mm": np.where(np.random.rand(n) > 0.8, np.random.exponential(25.0, n), 0.0)
    })
    
    detector = ExtremeWeatherDetector()
    detector.fit_thresholds(df)
    assert "Pune" in detector.thresholds
    assert detector.thresholds["Pune"]["rain_p95"] > 0

    flagged_obs, annual_etccdi, baseline_comp = detector.detect_extremes(df, save_artifacts=False)
    assert len(annual_etccdi) > 0
    assert "TX90p_days" in annual_etccdi.columns
