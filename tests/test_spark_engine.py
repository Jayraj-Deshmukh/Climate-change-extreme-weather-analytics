"""
Automated unit tests for Module 3: Big Data Spark Engine and SQL aggregations.
"""

import pytest
import pandas as pd
from pathlib import Path
from src.spark_engine import SparkClimateEngine
from config import BASELINE_START_YEAR, BASELINE_END_YEAR

def test_spark_engine_aggregation_and_partitioning(tmp_path):
    engine = SparkClimateEngine()
    df_sample = pd.DataFrame({
        "region": ["Pune"] * 365 + ["Mumbai"] * 365,
        "date": [f"2000-01-01"] * 730,
        "year": [2000] * 730,
        "month": [1] * 730,
        "season": ["Winter"] * 730,
        "tmin_c": [15.0] * 730,
        "tmax_c": [30.0] * 730,
        "tmean_c": [22.5] * 730,
        "rainfall_mm": [2.0] * 730,
        "relative_humidity_pct": [60.0] * 730,
        "wind_speed_kmh": [10.0] * 730
    })

    # Test SQL Aggregations
    res = engine.run_spark_sql_aggregations(df_sample)
    annual_df = res["annual_summary"]
    
    assert len(annual_df) == 2
    assert "annual_rainfall_mm" in annual_df.columns
    assert annual_df[annual_df["region"] == "Pune"]["annual_rainfall_mm"].iloc[0] == 730.0
    
    # Test query method
    query_res = engine.query("SELECT COUNT(*) AS cnt FROM annual_summary")
    assert query_res.iloc[0]["cnt"] >= 2
    engine.stop()
