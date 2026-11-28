"""
Module 4: Climate Trend Analysis.
Computes annual and seasonal temperature averages, climatological anomalies relative to baseline (1991-2010),
rainfall variability (Coefficient of Variation CV%), OLS linear trends (°C/decade, mm/decade),
and non-parametric Mann-Kendall trend tests with Sen's slope estimator.
"""

from pathlib import Path
import pandas as pd
import numpy as np
from scipy import stats
from config import BASELINE_START_YEAR, BASELINE_END_YEAR, AGGREGATES_DIR, OUTPUTS_DIR
from src.utils import logger

def calculate_mann_kendall(x: np.ndarray, y: np.ndarray) -> dict:
    """
    Computes the non-parametric Mann-Kendall trend test and Sen's slope estimator.
    Tests null hypothesis H0: no monotonic trend vs H1: monotonic trend exists.
    """
    n = len(y)
    if n < 4:
        return {"trend": "Insufficient Data", "p_value": 1.0, "tau": 0.0, "sen_slope": 0.0}

    # Calculate Kendall's S
    s = 0
    slopes = []
    for k in range(n - 1):
        for j in range(k + 1, n):
            diff = y[j] - y[k]
            s += np.sign(diff)
            dx = x[j] - x[k]
            if dx != 0:
                slopes.append(diff / dx)

    # Variance of S (assuming no ties for continuous climate records)
    var_s = (n * (n - 1) * (2 * n + 5)) / 18.0

    if s > 0:
        z = (s - 1) / np.sqrt(var_s)
    elif s < 0:
        z = (s + 1) / np.sqrt(var_s)
    else:
        z = 0.0

    p_value = 2.0 * (1.0 - stats.norm.cdf(abs(z)))
    tau, _ = stats.kendalltau(x, y)
    sen_slope = np.median(slopes) if slopes else 0.0

    if p_value < 0.05:
        trend = "Statistically Significant Upward" if sen_slope > 0 else "Statistically Significant Downward"
    else:
        trend = "No Statistically Significant Trend"

    return {
        "trend": trend,
        "p_value": float(np.round(p_value, 4)),
        "tau": float(np.round(tau, 4)),
        "sen_slope": float(np.round(sen_slope, 4)),
        "z_score": float(np.round(z, 3))
    }

def analyze_climate_trends(
    annual_df: pd.DataFrame,
    seasonal_df: pd.DataFrame,
    baseline_start: int = BASELINE_START_YEAR,
    baseline_end: int = BASELINE_END_YEAR
) -> dict:
    """
    Computes comprehensive multi-decade trend analysis for each district:
    - Baseline temperature and rainfall reference averages
    - Annual temperature anomalies (°C) and rainfall percentage departures (%)
    - Linear trend slopes (°C/decade, mm/decade)
    - Mann-Kendall significance tests
    """
    logger.info("Executing Module 4: Climate Trend & Anomaly Analysis...")
    
    annual_df = annual_df.copy()
    seasonal_df = seasonal_df.copy()

    # 1. Compute baseline normals (1991-2010 default)
    baseline_mask = (annual_df["year"] >= baseline_start) & (annual_df["year"] <= baseline_end)
    baselines = annual_df[baseline_mask].groupby("region").agg(
        baseline_tmean=("annual_tmean_c", "mean"),
        baseline_tmax=("annual_tmax_c", "mean"),
        baseline_tmin=("annual_tmin_c", "mean"),
        baseline_rain=("annual_rainfall_mm", "mean"),
        baseline_rain_std=("annual_rainfall_mm", "std")
    ).reset_index()

    baselines["baseline_rain_cv_pct"] = np.round(
        (baselines["baseline_rain_std"] / baselines["baseline_rain"]) * 100.0, 2
    )

    # 2. Merge baselines and compute anomalies
    annual_df = annual_df.merge(baselines, on="region", how="left")
    annual_df["temp_anomaly_c"] = np.round(annual_df["annual_tmean_c"] - annual_df["baseline_tmean"], 2)
    annual_df["temp_max_anomaly_c"] = np.round(annual_df["annual_tmax_c"] - annual_df["baseline_tmax"], 2)
    annual_df["temp_min_anomaly_c"] = np.round(annual_df["annual_tmin_c"] - annual_df["baseline_tmin"], 2)
    annual_df["rain_anomaly_mm"] = np.round(annual_df["annual_rainfall_mm"] - annual_df["baseline_rain"], 1)
    annual_df["rain_departure_pct"] = np.round(
        ((annual_df["annual_rainfall_mm"] - annual_df["baseline_rain"]) / annual_df["baseline_rain"]) * 100.0, 2
    )

    # 3. Compute Linear Trend and Mann-Kendall statistics per district
    trend_records = []
    for region, grp in annual_df.groupby("region"):
        years = grp["year"].values
        tmean = grp["annual_tmean_c"].values
        rain = grp["annual_rainfall_mm"].values

        # Linear regression for temperature (per decade)
        res_temp = stats.linregress(years, tmean)
        temp_slope_decade = res_temp.slope * 10.0
        
        # Linear regression for rainfall (per decade)
        res_rain = stats.linregress(years, rain)
        rain_slope_decade = res_rain.slope * 10.0

        # Mann-Kendall for Temperature
        mk_temp = calculate_mann_kendall(years, tmean)
        # Mann-Kendall for Rainfall
        mk_rain = calculate_mann_kendall(years, rain)

        # Baseline info
        b_row = baselines[baselines["region"] == region].iloc[0]

        trend_records.append({
            "region": region,
            "zone": grp["zone"].iloc[0] if "zone" in grp.columns else "N/A",
            "baseline_period": f"{baseline_start}-{baseline_end}",
            "baseline_tmean_c": np.round(b_row["baseline_tmean"], 2),
            "baseline_rain_mm": np.round(b_row["baseline_rain"], 1),
            "rainfall_cv_pct": b_row["baseline_rain_cv_pct"],
            "temp_trend_degC_per_decade": np.round(temp_slope_decade, 3),
            "temp_trend_pvalue": np.round(res_temp.pvalue, 4),
            "temp_mk_trend": mk_temp["trend"],
            "temp_sen_slope_decade": np.round(mk_temp["sen_slope"] * 10.0, 3),
            "rain_trend_mm_per_decade": np.round(rain_slope_decade, 2),
            "rain_trend_pvalue": np.round(res_rain.pvalue, 4),
            "rain_mk_trend": mk_rain["trend"],
            "rain_sen_slope_decade": np.round(mk_rain["sen_slope"] * 10.0, 2),
        })

    trend_summary_df = pd.DataFrame(trend_records)

    # Save trend outputs
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    annual_df.to_parquet(OUTPUTS_DIR / "annual_with_anomalies.parquet", index=False)
    trend_summary_df.to_parquet(OUTPUTS_DIR / "climate_trend_summary.parquet", index=False)
    trend_summary_df.to_json(OUTPUTS_DIR / "climate_trend_summary.json", orient="records", indent=2)

    logger.info(f"Module 4 Trend analysis complete. Evaluated {len(trend_summary_df)} districts.")
    return {
        "annual_with_anomalies": annual_df,
        "trend_summary": trend_summary_df
    }

if __name__ == "__main__":
    annual_df = pd.read_parquet(AGGREGATES_DIR / "annual_summary.parquet")
    seasonal_df = pd.read_parquet(AGGREGATES_DIR / "seasonal_summary.parquet")
    res = analyze_climate_trends(annual_df, seasonal_df)
    print(res["trend_summary"].head())
