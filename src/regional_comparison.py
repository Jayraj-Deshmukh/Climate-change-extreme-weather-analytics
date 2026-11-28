"""
Module 6: Regional Climate Comparison.
Synthesizes and contrasts climate indicators (mean temperature, rainfall totals,
variability CV%, and extreme event frequencies) across Maharashtra districts and agro-climatic zones.
Prepares datasets for comparative tables, charts, and spatial geo-visualizations.
"""

from pathlib import Path
import pandas as pd
import numpy as np
from config import OUTPUTS_DIR, AGGREGATES_DIR
from src.utils import logger, get_district_dataframe

def build_regional_comparison(annual_df: pd.DataFrame, extreme_indices_df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes cross-regional comparison metrics:
    - Multi-decade mean temperature and standard deviation
    - Multi-decade annual rainfall and Coefficient of Variation (CV%)
    - Average annual frequency of extreme precipitation days (R95p) and warm days (TX90p)
    - Maximum recorded single-day rainfall (Rx1day) and consecutive dry days (CDD)
    """
    logger.info("Executing Module 6: Regional Climate Comparison...")
    
    meta_df = get_district_dataframe()

    # Aggregate annual stats
    annual_stats = annual_df.groupby("region").agg(
        mean_rainfall_mm=("annual_rainfall_mm", "mean"),
        std_rainfall_mm=("annual_rainfall_mm", "std"),
        min_annual_rain_mm=("annual_rainfall_mm", "min"),
        max_annual_rain_mm=("annual_rainfall_mm", "max"),
        mean_tmean_c=("annual_tmean_c", "mean"),
        mean_tmax_c=("annual_tmax_c", "mean"),
        mean_tmin_c=("annual_tmin_c", "mean"),
        avg_heatwave_days=("heatwave_days_count", "mean")
    ).reset_index()

    # Coefficient of Variation (CV% = std / mean * 100)
    annual_stats["rainfall_cv_pct"] = np.round(
        (annual_stats["std_rainfall_mm"] / annual_stats["mean_rainfall_mm"]) * 100.0, 2
    )

    # Aggregate extreme indices
    extreme_stats = extreme_indices_df.groupby("region").agg(
        avg_TX90p_days=("TX90p_days", "mean"),
        avg_R95p_days=("R95p_days", "mean"),
        avg_R99p_days=("R99p_days", "mean"),
        all_time_max_rx1day_mm=("Rx1day_mm", "max"),
        avg_cdd_days=("CDD_consecutive_dry_days", "mean"),
        max_cdd_days=("CDD_consecutive_dry_days", "max")
    ).reset_index()

    # Merge everything with geographic metadata
    comparison_df = meta_df.merge(annual_stats, left_on="district", right_on="region", how="inner")
    comparison_df = comparison_df.merge(extreme_stats, on="region", how="inner")
    comparison_df = comparison_df.drop(columns=["district"])

    # Round figures for clear presentation
    comparison_df["mean_rainfall_mm"] = np.round(comparison_df["mean_rainfall_mm"], 1)
    comparison_df["std_rainfall_mm"] = np.round(comparison_df["std_rainfall_mm"], 1)
    comparison_df["mean_tmean_c"] = np.round(comparison_df["mean_tmean_c"], 2)
    comparison_df["mean_tmax_c"] = np.round(comparison_df["mean_tmax_c"], 2)
    comparison_df["mean_tmin_c"] = np.round(comparison_df["mean_tmin_c"], 2)
    comparison_df["avg_heatwave_days"] = np.round(comparison_df["avg_heatwave_days"], 1)
    comparison_df["avg_TX90p_days"] = np.round(comparison_df["avg_TX90p_days"], 1)
    comparison_df["avg_R95p_days"] = np.round(comparison_df["avg_R95p_days"], 1)
    comparison_df["avg_R99p_days"] = np.round(comparison_df["avg_R99p_days"], 1)
    comparison_df["avg_cdd_days"] = np.round(comparison_df["avg_cdd_days"], 1)

    # Add descriptive vulnerability classification
    conditions = [
        (comparison_df["zone"].str.contains("Konkan")),
        (comparison_df["zone"].str.contains("Marathwada")),
        (comparison_df["zone"].str.contains("Vidarbha")),
        (comparison_df["zone"].str.contains("Ghats"))
    ]
    choices = [
        "High Flood & Extreme Deluge Risk (Maritime)",
        "High Drought & Rainfall Variability Risk (Rain-shadow)",
        "Severe Summer Heatwave & High Thermal Stress Risk",
        "Moderate Rainfall / Transitional Ghats Climate"
    ]
    comparison_df["climate_risk_profile"] = np.select(conditions, choices, default="Regional Agro-Climatic Zone")

    # Save artifact
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison_df.to_parquet(OUTPUTS_DIR / "regional_comparison_indicators.parquet", index=False)
    comparison_df.to_json(OUTPUTS_DIR / "regional_comparison_indicators.json", orient="records", indent=2)

    logger.info(f"Module 6 Regional Comparison complete for {len(comparison_df)} districts.")
    return comparison_df
