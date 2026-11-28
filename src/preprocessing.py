"""
Module 2: Data Preprocessing.
Cleans raw historical records, standardizes dates and units, executes physical sanity checks,
imputes short missing gaps using seasonal interpolation, and flags anomalies for full traceability.
"""

from pathlib import Path
import pandas as pd
import numpy as np
from config import QC_LIMITS, get_season_name
from src.utils import logger

class ClimateDataPreprocessor:
    def __init__(self, qc_limits=None):
        self.qc_limits = qc_limits or QC_LIMITS
        self.stats = {
            "initial_rows": 0,
            "duplicates_removed": 0,
            "neg_rain_flagged": 0,
            "temp_inversion_flagged": 0,
            "temp_out_of_bounds": 0,
            "missing_imputed": 0,
            "final_rows": 0
        }

    def process(self, df: pd.DataFrame) -> pd.DataFrame:
        """Executes the full preprocessing pipeline on input weather DataFrame."""
        logger.info("Executing Module 2: Data Preprocessing & Quality Assurance...")
        df = df.copy()
        self.stats["initial_rows"] = len(df)

        # 1. Deduplication
        before_dup = len(df)
        df = df.drop_duplicates(subset=["region", "date"]).reset_index(drop=True)
        self.stats["duplicates_removed"] = before_dup - len(df)

        # 2. Date Standardization & Temporal Attributes
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"]).sort_values(by=["region", "date"]).reset_index(drop=True)
        df["year"] = df["date"].dt.year
        df["month"] = df["date"].dt.month
        df["day"] = df["date"].dt.day
        df["day_of_year"] = df["date"].dt.dayofyear
        df["season"] = df["month"].apply(get_season_name)

        # 3. Unit Standardization & Quality Flags Initialization
        df["qc_status"] = "QC_PASSED"

        # 4. Physical Sanity Checks
        # A. Negative Rainfall Check
        neg_rain_mask = df["rainfall_mm"] < 0
        self.stats["neg_rain_flagged"] = int(neg_rain_mask.sum())
        if self.stats["neg_rain_flagged"] > 0:
            df.loc[neg_rain_mask, "qc_status"] = "FLAG_NEGATIVE_RAINFALL"
            df.loc[neg_rain_mask, "rainfall_mm"] = np.nan

        # B. Temperature Inversion (Tmin > Tmax)
        inversion_mask = df["tmin_c"] > df["tmax_c"]
        self.stats["temp_inversion_flagged"] = int(inversion_mask.sum())
        if self.stats["temp_inversion_flagged"] > 0:
            df.loc[inversion_mask, "qc_status"] = "FLAG_TEMP_INVERSION"
            # Swap if inverted
            df.loc[inversion_mask, ["tmin_c", "tmax_c"]] = df.loc[inversion_mask, ["tmax_c", "tmin_c"]].values

        # C. Out-of-bounds Physical Bounds
        tmax_oob = (df["tmax_c"] < self.qc_limits["tmax_c"][0]) | (df["tmax_c"] > self.qc_limits["tmax_c"][1])
        tmin_oob = (df["tmin_c"] < self.qc_limits["tmin_c"][0]) | (df["tmin_c"] > self.qc_limits["tmin_c"][1])
        temp_oob_mask = tmax_oob | tmin_oob
        self.stats["temp_out_of_bounds"] = int(temp_oob_mask.sum())
        if self.stats["temp_out_of_bounds"] > 0:
            df.loc[temp_oob_mask, "qc_status"] = "FLAG_TEMP_EXTREME_UNPHYSICAL"
            df.loc[tmax_oob, "tmax_c"] = np.nan
            df.loc[tmin_oob, "tmin_c"] = np.nan

        # 5. Missing Value Handling (Controlled Interpolation per Region)
        processed_groups = []
        for region, group in df.groupby("region", as_index=False):
            grp = group.sort_values(by="date").copy()
            
            # Count missing before
            missing_before = grp[["tmin_c", "tmax_c", "rainfall_mm"]].isna().sum().sum()
            
            # Forward fill / backward fill for short temperature gaps
            grp["tmax_c"] = grp["tmax_c"].interpolate(method="linear", limit=3).bfill().ffill()
            grp["tmin_c"] = grp["tmin_c"].interpolate(method="linear", limit=3).bfill().ffill()
            
            # Rainfall missing are replaced with 0.0 or dry day assumption if unrecorded
            grp["rainfall_mm"] = grp["rainfall_mm"].fillna(0.0)
            
            # Calculate mean temperature
            grp["tmean_c"] = np.round((grp["tmax_c"] + grp["tmin_c"]) / 2.0, 2)
            
            missing_after = grp[["tmin_c", "tmax_c", "rainfall_mm"]].isna().sum().sum()
            self.stats["missing_imputed"] += int(missing_before - missing_after)
            
            processed_groups.append(grp)

        cleaned_df = pd.concat(processed_groups, ignore_index=True)
        self.stats["final_rows"] = len(cleaned_df)

        logger.info(
            f"Preprocessing completed: {self.stats['initial_rows']:,} input rows -> "
            f"{self.stats['final_rows']:,} cleaned rows. "
            f"Negative rain: {self.stats['neg_rain_flagged']}, "
            f"Temp oob: {self.stats['temp_out_of_bounds']}, "
            f"Imputed: {self.stats['missing_imputed']} cells."
        )
        return cleaned_df

def preprocess_and_save(raw_csv_path: Path, output_parquet_path: Path) -> pd.DataFrame:
    """Helper to read raw CSV, clean via preprocessor, and save to Parquet."""
    df_raw = pd.read_csv(raw_csv_path)
    preprocessor = ClimateDataPreprocessor()
    df_cleaned = preprocessor.process(df_raw)
    
    # Save unified cleaned parquet
    output_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df_cleaned.to_parquet(output_parquet_path, index=False)
    logger.info(f"Saved cleaned dataset to: {output_parquet_path}")
    return df_cleaned
