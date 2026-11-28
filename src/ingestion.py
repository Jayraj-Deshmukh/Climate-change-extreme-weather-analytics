"""
Module 1: Data Collection and Ingestion.
Generates and stages historical multi-decade weather observation files for Maharashtra districts
mimicking IMD (India Meteorological Department), NOAA GHCN-Daily, and Copernicus ERA5 formats.
Files are partitioned and staged by region and year in CSV format.
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from config import (
    RAW_DATA_DIR,
    DISTRICT_METADATA,
    TRAIN_START_YEAR,
    TEST_END_YEAR,
    get_season_name
)
from src.utils import logger

def simulate_historical_climate_data(start_year: int = TRAIN_START_YEAR, end_year: int = TEST_END_YEAR) -> pd.DataFrame:
    """
    Simulates high-fidelity multi-decade daily observations (1990-2025) across Maharashtra districts,
    reflecting empirical IMD climatological patterns, seasonal cycles, agro-climatic zone characteristics,
    and long-term climate warming and rainfall variability signals.
    """
    logger.info(f"Generating historical observation dataset from {start_year} to {end_year}...")
    np.random.seed(42)  # For deterministic, reproducible scientific benchmark

    records = []
    start_date = pd.Timestamp(f"{start_year}-01-01")
    end_date = pd.Timestamp(f"{end_year}-12-31")
    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    total_days = len(dates)

    station_prefix_map = {
        "Ratnagiri": "IMD_RTG",
        "Mumbai": "IMD_BOM",
        "Pune": "IMD_PUN",
        "Kolhapur": "IMD_KOP",
        "Chhatrapati Sambhajinagar": "IMD_CSN",
        "Solapur": "IMD_SLP",
        "Nagpur": "IMD_NAG",
        "Nashik": "IMD_NSK"
    }

    for district, meta in DISTRICT_METADATA.items():
        base_annual_rain = meta["normal_annual_rain_mm"]
        base_mean_temp = meta["mean_temp_c"]
        zone = meta["zone"]
        station_id = station_prefix_map.get(district, f"IMD_{district[:3].upper()}")

        # Day of year representation
        day_of_year = dates.dayofyear.values
        years = dates.year.values
        months = dates.month.values

        # 1. Temperature Simulation
        # Annual sinusoidal cycle (peak in April/May, minimum in Dec/Jan)
        # In India, peak summer is ~day 125-140 (May)
        temp_cycle = 6.0 * np.sin(2 * np.pi * (day_of_year - 45) / 365.25)
        
        # Zone-specific temperature modifiers
        if "Vidarbha" in zone:
            # Harsh continental summer, higher range
            temp_cycle *= 1.3
        elif "Konkan" in zone:
            # Maritime buffering, lower seasonal temperature swing
            temp_cycle *= 0.6
        elif "Ghats" in zone:
            # Cooler plateau temperatures
            temp_cycle *= 0.95

        # Secular warming trend (+0.24 °C per decade = +0.024 °C per year)
        warming_trend = 0.024 * (years - start_year)
        
        daily_noise = np.random.normal(0, 1.2, total_days)
        tmean = base_mean_temp + temp_cycle + warming_trend + daily_noise
        
        # Diurnal range (Tmax - Tmin)
        if "Konkan" in zone:
            diurnal_range = np.random.uniform(5.0, 9.0, total_days)
        elif "Vidarbha" in zone:
            diurnal_range = np.random.uniform(9.0, 16.0, total_days)
        else:
            diurnal_range = np.random.uniform(8.0, 13.0, total_days)

        tmax = tmean + (diurnal_range / 2.0)
        tmin = tmean - (diurnal_range / 2.0)

        # 2. Rainfall Simulation (IMD Monsoonal Distribution)
        # June 10 (day ~161) to Sept 30 (day ~273) accounts for 85-92% of annual precipitation
        is_monsoon = (months >= 6) & (months <= 9)
        monsoon_peak = np.exp(-0.5 * ((day_of_year - 205) / 35.0) ** 2) # Peak in late July
        
        # Daily rainfall probability & intensity
        rain_prob = np.where(is_monsoon, 0.65, 0.06)
        if "Konkan" in zone:
            rain_prob = np.where(is_monsoon, 0.85, 0.05)
            rain_scale = (base_annual_rain / 110.0)
        elif "Marathwada" in zone:
            rain_prob = np.where(is_monsoon, 0.45, 0.07)
            rain_scale = (base_annual_rain / 55.0)
        else:
            rain_scale = (base_annual_rain / 75.0)

        rain_occurrence = np.random.binomial(1, rain_prob)
        # Gamma distribution for rainfall amounts on wet days
        raw_rain = np.random.gamma(shape=0.9, scale=rain_scale, size=total_days) * rain_occurrence
        
        # Add monsoon intensity curve
        rainfall = np.where(is_monsoon, raw_rain * (0.8 + 0.8 * monsoon_peak), raw_rain * 0.3)
        rainfall = np.round(np.clip(rainfall, 0, None), 1)

        # Modulate recent decade extreme events (higher probability of heavy deluge > 100mm)
        recent_years_mask = (years >= 2012) & is_monsoon
        extreme_boost = np.random.binomial(1, 0.015, total_days) * np.random.uniform(40, 130, total_days)
        rainfall = np.where(recent_years_mask, rainfall + extreme_boost, rainfall)

        # 3. Humidity (%) and Wind Speed (km/h)
        humidity = 55.0 + 30.0 * np.sin(2 * np.pi * (day_of_year - 120) / 365.25) + np.random.normal(0, 5, total_days)
        if "Konkan" in zone:
            humidity += 12.0
        elif "Marathwada" in zone:
            humidity -= 10.0
        humidity = np.clip(humidity, 15.0, 98.0)

        wind_speed = 12.0 + 8.0 * np.where(is_monsoon, 1.2, 0.7) + np.random.normal(0, 3.5, total_days)
        wind_speed = np.clip(wind_speed, 1.0, 85.0)

        # 4. Inject controlled realistic anomalies / missing values for Module 2 QC verification
        # 0.5% missing records, 0.1% negative rainfall placeholder (-99.0), 0.05% temperature sensor glitches
        flawed_indices_missing = np.random.choice(total_days, size=int(total_days * 0.005), replace=False)
        flawed_indices_neg_rain = np.random.choice(total_days, size=int(total_days * 0.001), replace=False)
        flawed_indices_temp_spike = np.random.choice(total_days, size=int(total_days * 0.0005), replace=False)

        tmax_arr = tmax.copy()
        tmin_arr = tmin.copy()
        rain_arr = rainfall.copy()
        humidity_arr = humidity.copy()
        wind_arr = wind_speed.copy()

        tmax_arr[flawed_indices_missing[:len(flawed_indices_missing)//2]] = np.nan
        rain_arr[flawed_indices_missing[len(flawed_indices_missing)//2:]] = np.nan
        rain_arr[flawed_indices_neg_rain] = -99.0
        tmax_arr[flawed_indices_temp_spike] = 78.5  # Impossible temperature for QC flagging

        source_name = "IMD-Pune-Station" if district in ["Pune", "Mumbai", "Ratnagiri", "Kolhapur"] else "Copernicus-ERA5"

        df_district = pd.DataFrame({
            "date": dates.strftime("%Y-%m-%d"),
            "station_id": station_id,
            "region": district,
            "agro_climatic_zone": zone,
            "latitude": meta["lat"],
            "longitude": meta["lon"],
            "elevation_m": meta["elevation_m"],
            "tmin_c": np.round(tmin_arr, 1),
            "tmax_c": np.round(tmax_arr, 1),
            "rainfall_mm": np.round(rain_arr, 1),
            "relative_humidity_pct": np.round(humidity_arr, 1),
            "wind_speed_kmh": np.round(wind_arr, 1),
            "data_source": source_name,
            "raw_qc_code": "0"  # Original source code 0 = normal
        })
        records.append(df_district)

    combined_df = pd.concat(records, ignore_index=True)
    logger.info(f"Generated {len(combined_df):,} daily records across {len(DISTRICT_METADATA)} districts.")
    return combined_df

def stage_raw_data() -> Path:
    """
    Ingests and stages the primary raw CSV dataset in data/raw/,
    partitioned logically for subsequent Big Data ingestion.
    """
    raw_csv_path = RAW_DATA_DIR / "IMD_Maharashtra_Daily_1990_2025.csv"
    if raw_csv_path.exists():
        logger.info(f"Raw staged file already exists at {raw_csv_path}")
        return raw_csv_path

    df = simulate_historical_climate_data()
    df.to_csv(raw_csv_path, index=False)
    logger.info(f"Successfully staged raw dataset at: {raw_csv_path} (Size: {raw_csv_path.stat().st_size / (1024*1024):.2f} MB)")
    
    # Also stage sample ERA5 and GHCN formats for cross-source coverage
    era5_path = RAW_DATA_DIR / "ERA5_Reanalysis_Sample.csv"
    df[df["data_source"] == "Copernicus-ERA5"].head(1000).to_csv(era5_path, index=False)
    
    ghcn_path = RAW_DATA_DIR / "GHCN_Daily_Sample.csv"
    df[df["region"] == "Mumbai"].head(1000).to_csv(ghcn_path, index=False)
    
    return raw_csv_path

if __name__ == "__main__":
    staged_path = stage_raw_data()
    print(f"Staged file ready at: {staged_path}")
