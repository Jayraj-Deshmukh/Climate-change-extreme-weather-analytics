"""
Module 5: Extreme Weather Detection.
Calculates documented ETCCDI-style extreme climate indices (TX90p, TN90p, TX10p, TN10p, R95p, R99p,
R10mm, R20mm, Rx1day, Rx5day, CDD) using adaptive percentile thresholds per agro-climatic region.
Explicitly benchmarks against fixed non-adaptive cutoffs and labels all events as exploratory statistical anomalies.
"""

from pathlib import Path
import pandas as pd
import numpy as np
from config import OUTPUTS_DIR, ETCCDI_INDICES
from src.utils import logger

class ExtremeWeatherDetector:
    def __init__(self, baseline_df: pd.DataFrame = None):
        self.thresholds = {}
        if baseline_df is not None:
            self.fit_thresholds(baseline_df)

    def fit_thresholds(self, df: pd.DataFrame):
        """
        Derives regional empirical percentile thresholds (10th, 90th, 95th, 99th)
        for temperature and wet-day precipitation (rainfall >= 1.0 mm).
        """
        logger.info("Computing region-adaptive statistical percentiles...")
        for region, grp in df.groupby("region"):
            wet_days = grp[grp["rainfall_mm"] >= 1.0]["rainfall_mm"]
            self.thresholds[region] = {
                "tmax_p90": float(np.round(np.percentile(grp["tmax_c"].dropna(), 90), 2)),
                "tmax_p10": float(np.round(np.percentile(grp["tmax_c"].dropna(), 10), 2)),
                "tmin_p90": float(np.round(np.percentile(grp["tmin_c"].dropna(), 90), 2)),
                "tmin_p10": float(np.round(np.percentile(grp["tmin_c"].dropna(), 10), 2)),
                "rain_p95": float(np.round(np.percentile(wet_days, 95), 2)) if len(wet_days) > 10 else 50.0,
                "rain_p99": float(np.round(np.percentile(wet_days, 99), 2)) if len(wet_days) > 10 else 100.0
            }
        logger.info(f"Derived adaptive thresholds for {len(self.thresholds)} regions.")

    def detect_extremes(self, df: pd.DataFrame, save_artifacts: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Identifies extreme observations and calculates annual ETCCDI summary statistics.
        Returns:
            1. flagged_observations_df (detailed flagged records)
            2. annual_indices_df (annual counts/sums of indices per region)
            3. baseline_comparison_df (adaptive percentile vs fixed non-adaptive baseline)
        """
        logger.info("Executing Module 5 Extreme Weather Anomaly Detection...")
        if not self.thresholds:
            self.fit_thresholds(df)

        df = df.copy().sort_values(by=["region", "date"]).reset_index(drop=True)

        # Apply flags row-by-row based on regional thresholds
        flagged_records = []
        
        # Vectorized tagging
        df["flag_TX90p"] = False
        df["flag_TN90p"] = False
        df["flag_TX10p"] = False
        df["flag_TN10p"] = False
        df["flag_R95p"] = False
        df["flag_R99p"] = False
        df["flag_R10mm"] = df["rainfall_mm"] >= 10.0
        df["flag_R20mm"] = df["rainfall_mm"] >= 20.0

        # Non-adaptive fixed national thresholds baseline (Table 7 in synopsis)
        # Fixed national threshold: Tmax > 42.0°C and Rain > 100.0 mm
        FIXED_TMAX_CUTOFF = 42.0
        FIXED_RAIN_CUTOFF = 100.0
        df["baseline_fixed_temp_extreme"] = df["tmax_c"] >= FIXED_TMAX_CUTOFF
        df["baseline_fixed_rain_extreme"] = df["rainfall_mm"] >= FIXED_RAIN_CUTOFF

        for region, th in self.thresholds.items():
            mask = df["region"] == region
            df.loc[mask & (df["tmax_c"] > th["tmax_p90"]), "flag_TX90p"] = True
            df.loc[mask & (df["tmin_c"] > th["tmin_p90"]), "flag_TN90p"] = True
            df.loc[mask & (df["tmax_c"] < th["tmax_p10"]), "flag_TX10p"] = True
            df.loc[mask & (df["tmin_c"] < th["tmin_p10"]), "flag_TN10p"] = True
            df.loc[mask & (df["rainfall_mm"] >= 1.0) & (df["rainfall_mm"] > th["rain_p95"]), "flag_R95p"] = True
            df.loc[mask & (df["rainfall_mm"] >= 1.0) & (df["rainfall_mm"] > th["rain_p99"]), "flag_R99p"] = True

        # Calculate Consecutive Dry Days (CDD) and Rx5day per region and year
        annual_indices = []
        for (region, year), grp in df.groupby(["region", "year"]):
            grp = grp.sort_values(by="date")
            
            # Rx1day (Max 1-day rainfall)
            rx1day = grp["rainfall_mm"].max()
            
            # Rx5day (Max 5-day rolling rainfall)
            rx5day = grp["rainfall_mm"].rolling(window=5, min_periods=1).sum().max()
            
            # CDD (Consecutive Dry Days: rain < 1.0 mm)
            dry_days_series = (grp["rainfall_mm"] < 1.0).astype(int)
            # Count consecutive ones
            cdd = 0
            current_cdd = 0
            for val in dry_days_series:
                if val == 1:
                    current_cdd += 1
                    if current_cdd > cdd:
                        cdd = current_cdd
                else:
                    current_cdd = 0

            annual_indices.append({
                "region": region,
                "year": year,
                "zone": grp["agro_climatic_zone"].iloc[0] if "agro_climatic_zone" in grp.columns else "N/A",
                "TX90p_days": int(grp["flag_TX90p"].sum()),
                "TN90p_days": int(grp["flag_TN90p"].sum()),
                "TX10p_days": int(grp["flag_TX10p"].sum()),
                "TN10p_days": int(grp["flag_TN10p"].sum()),
                "R10mm_days": int(grp["flag_R10mm"].sum()),
                "R20mm_days": int(grp["flag_R20mm"].sum()),
                "R95p_days": int(grp["flag_R95p"].sum()),
                "R99p_days": int(grp["flag_R99p"].sum()),
                "R95p_total_precip_mm": float(np.round(grp[grp["flag_R95p"]]["rainfall_mm"].sum(), 1)),
                "Rx1day_mm": float(np.round(rx1day, 1)),
                "Rx5day_mm": float(np.round(rx5day, 1)),
                "CDD_consecutive_dry_days": cdd,
                "baseline_fixed_temp_events": int(grp["baseline_fixed_temp_extreme"].sum()),
                "baseline_fixed_rain_events": int(grp["baseline_fixed_rain_extreme"].sum())
            })

        annual_indices_df = pd.DataFrame(annual_indices)

        # Create notable flagged event list (R99p extreme rainfall or extreme heat anomalies)
        notable_mask = df["flag_R99p"] | (df["tmax_c"] >= 43.0) | ((df["region"].isin(["Mumbai", "Ratnagiri"])) & (df["tmax_c"] >= 37.0))
        potential_cols = [
            "date", "station_id", "region", "agro_climatic_zone",
            "tmin_c", "tmax_c", "rainfall_mm", "relative_humidity_pct",
            "flag_TX90p", "flag_R95p", "flag_R99p"
        ]
        available_cols = [c for c in potential_cols if c in df.columns]
        flagged_obs = df[notable_mask][available_cols].copy()

        flagged_obs["event_category"] = np.where(
            flagged_obs["flag_R99p"], "Extreme Precipitation (>= 99th Percentile)",
            np.where(flagged_obs["flag_TX90p"], "Unusual Warm Temperature Anomaly", "Statistical Weather Spike")
        )
        flagged_obs["classification_nature"] = "Exploratory Statistical Anomaly (Non-Official)"

        # Comparison with baseline (Table 7 of synopsis)
        baseline_comparison = annual_indices_df.groupby("region").agg(
            mean_adaptive_R95p_days=("R95p_days", "mean"),
            mean_adaptive_TX90p_days=("TX90p_days", "mean"),
            mean_fixed_rain_events=("baseline_fixed_rain_events", "mean"),
            mean_fixed_temp_events=("baseline_fixed_temp_events", "mean")
        ).reset_index()

        # Save artifacts if requested
        if save_artifacts:
            OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
            flagged_obs.to_parquet(OUTPUTS_DIR / "extreme_flagged_observations.parquet", index=False)
            annual_indices_df.to_parquet(OUTPUTS_DIR / "annual_etccdi_indices.parquet", index=False)
            baseline_comparison.to_parquet(OUTPUTS_DIR / "extreme_detection_baseline_comparison.parquet", index=False)

        logger.info(f"Module 5 Complete: Flagged {len(flagged_obs)} notable records. Computed {len(annual_indices_df)} annual ETCCDI entries.")
        return flagged_obs, annual_indices_df, baseline_comparison
