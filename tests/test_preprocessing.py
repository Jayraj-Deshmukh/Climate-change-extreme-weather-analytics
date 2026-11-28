"""
Automated unit tests for Module 2: Data Preprocessing.
"""

import pytest
import pandas as pd
import numpy as np
from src.preprocessing import ClimateDataPreprocessor

def test_preprocessing_duplicates_and_dates():
    preprocessor = ClimateDataPreprocessor()
    df_raw = pd.DataFrame({
        "region": ["Pune", "Pune", "Pune"],
        "date": ["1995-01-01", "1995-01-01", "1995-01-02"],
        "tmin_c": [12.0, 12.0, 13.0],
        "tmax_c": [28.0, 28.0, 29.0],
        "rainfall_mm": [0.0, 0.0, 5.0]
    })
    
    cleaned = preprocessor.process(df_raw)
    assert len(cleaned) == 2, "Duplicates should be removed based on region and date"
    assert "year" in cleaned.columns
    assert "season" in cleaned.columns
    assert cleaned.iloc[0]["season"] == "Winter"

def test_preprocessing_negative_rain_and_temp_bounds():
    preprocessor = ClimateDataPreprocessor()
    df_flawed = pd.DataFrame({
        "region": ["Nagpur", "Nagpur"],
        "date": ["2005-05-01", "2005-05-02"],
        "tmin_c": [25.0, 30.0],
        "tmax_c": [42.0, 75.0],  # 75°C is physically impossible
        "rainfall_mm": [-99.0, 10.0]  # Negative rainfall artifact
    })
    
    cleaned = preprocessor.process(df_flawed)
    assert cleaned.iloc[0]["rainfall_mm"] == 0.0, "Negative rainfall should be flagged and imputed"
    assert cleaned.iloc[1]["tmax_c"] <= 55.0, "Impossible temperature must be replaced or interpolated"
