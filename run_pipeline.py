"""
Master End-to-End Pipeline Runner.
Executes Modules 1 through 9 sequentially with automated runtime benchmarking,
data integrity validation, and Parquet artifact generation.

Usage:
    python run_pipeline.py
"""

import sys
import time
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent))

from config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    PARTITIONED_PARQUET_DIR,
    AGGREGATES_DIR,
    OUTPUTS_DIR
)
from src.utils import logger
from src.ingestion import stage_raw_data
from src.preprocessing import ClimateDataPreprocessor
from src.spark_engine import SparkClimateEngine
from src.trend_analysis import analyze_climate_trends
from src.extreme_weather import ExtremeWeatherDetector
from src.regional_comparison import build_regional_comparison
from src.forecasting import ClimateForecaster
from src.evaluation import run_evaluation_suite
import pandas as pd

def run_pipeline():
    total_start = time.time()
    timings = {}
    
    print("\n" + "="*80)
    print("CLIMATE CHANGE AND EXTREME WEATHER ANALYTICS USING APACHE SPARK & ML")
    print("DKTE, Shivaji University | AIDS Department (2026-27)")
    print("="*80 + "\n")

    # -------------------------------------------------------------
    # Module 1: Data Collection and Ingestion
    # -------------------------------------------------------------
    t0 = time.time()
    logger.info(">>> STEP 1: Staging Multi-Decade Observation Records (1990-2025)...")
    raw_csv_path = stage_raw_data()
    timings["Module 1: Ingestion"] = time.time() - t0

    # -------------------------------------------------------------
    # Module 2: Data Preprocessing & Quality Assurance
    # -------------------------------------------------------------
    t0 = time.time()
    logger.info(">>> STEP 2: Preprocessing, Quality Flags, and Imputation...")
    df_raw = pd.read_csv(raw_csv_path)
    preprocessor = ClimateDataPreprocessor()
    df_cleaned = preprocessor.process(df_raw)
    
    cleaned_parquet_path = PROCESSED_DATA_DIR / "climate_cleaned.parquet"
    df_cleaned.to_parquet(cleaned_parquet_path, index=False)
    timings["Module 2: Preprocessing"] = time.time() - t0

    # -------------------------------------------------------------
    # Module 3: Big Data Spark SQL Processing & Columnar Partitioning
    # -------------------------------------------------------------
    t0 = time.time()
    logger.info(">>> STEP 3: Apache Spark & Partitioned Parquet Distributed Aggregation...")
    spark_engine = SparkClimateEngine()
    spark_engine.write_partitioned_parquet(df_cleaned, PARTITIONED_PARQUET_DIR)
    aggregates = spark_engine.run_spark_sql_aggregations(df_cleaned)
    annual_df = aggregates["annual_summary"]
    seasonal_df = aggregates["seasonal_summary"]
    timings["Module 3: Big Data Engine"] = time.time() - t0

    # -------------------------------------------------------------
    # Module 4: Climate Trend Analysis (Anomalies & Mann-Kendall)
    # -------------------------------------------------------------
    t0 = time.time()
    logger.info(">>> STEP 4: Climate Trend Analysis & Climatological Anomaly Derivation...")
    trend_results = analyze_climate_trends(annual_df, seasonal_df)
    annual_with_anomalies = trend_results["annual_with_anomalies"]
    timings["Module 4: Trend Analysis"] = time.time() - t0

    # -------------------------------------------------------------
    # Module 5: Extreme Weather Detection (ETCCDI Percentile Indices)
    # -------------------------------------------------------------
    t0 = time.time()
    logger.info(">>> STEP 5: Extreme Weather Detection & ETCCDI Anomaly Indices...")
    detector = ExtremeWeatherDetector(df_cleaned)
    flagged_obs, annual_etccdi, baseline_comp = detector.detect_extremes(df_cleaned)
    timings["Module 5: Extreme Weather"] = time.time() - t0

    # -------------------------------------------------------------
    # Module 6: Regional Climate Comparison & Spatial Mapping
    # -------------------------------------------------------------
    t0 = time.time()
    logger.info(">>> STEP 6: Regional Climate Indicators & Spatial Profile Comparison...")
    comparison_df = build_regional_comparison(annual_with_anomalies, annual_etccdi)
    timings["Module 6: Regional Comparison"] = time.time() - t0

    # -------------------------------------------------------------
    # Module 7: Forecasting and Machine Learning Models
    # -------------------------------------------------------------
    t0 = time.time()
    logger.info(">>> STEP 7: Training SARIMA, Random Forest & XGBoost Forecasting Models...")
    forecaster = ClimateForecaster(target_region="Pune")
    forecast_results = forecaster.run_forecasting_pipeline(df_cleaned)
    timings["Module 7: ML Forecasting"] = time.time() - t0

    # -------------------------------------------------------------
    # Module 9: Evaluation and Reporting
    # -------------------------------------------------------------
    t0 = time.time()
    logger.info(">>> STEP 9: System Evaluation, Integrity Auditing & Report Synthesis...")
    eval_report = run_evaluation_suite(
        df_cleaned,
        annual_with_anomalies,
        baseline_comp,
        forecast_results["evaluation_metrics"]
    )
    timings["Module 9: Model Evaluation"] = time.time() - t0

    total_time = time.time() - total_start

    print("\n" + "="*80)
    print("PIPELINE EXECUTION SUMMARY & BENCHMARKS")
    print("="*80)
    for module_name, elapsed in timings.items():
        print(f"  • {module_name:<38} : {elapsed:6.2f} sec")
    print(f"  {'TOTAL PIPELINE RUNTIME':<40} : {total_time:6.2f} sec")
    print("="*80)
    print(f"Audit Status: {eval_report['internal_consistency']['status']} | Engine: {aggregates['engine_mode']}")
    print(f"Artifacts successfully written to: {OUTPUTS_DIR.resolve()}")
    print("Ready to launch interactive Streamlit Dashboard (Module 8):")
    print("  Command: streamlit run app.py")
    print("="*80 + "\n")

    spark_engine.stop()
    return eval_report

if __name__ == "__main__":
    run_pipeline()
