"""
Configuration module for Climate Change and Extreme Weather Analytics.
Defines directories, district metadata, baseline climatology periods,
standard IMD seasonal definitions, and ETCCDI threshold parameters.
"""

from pathlib import Path
import os

# Base paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
PARTITIONED_PARQUET_DIR = PROCESSED_DATA_DIR / "partitioned_parquet"
AGGREGATES_DIR = PROCESSED_DATA_DIR / "aggregates"
OUTPUTS_DIR = DATA_DIR / "outputs"
SAVED_MODELS_DIR = OUTPUTS_DIR / "saved_models"

# Ensure runtime directories exist
for p in [RAW_DATA_DIR, PROCESSED_DATA_DIR, PARTITIONED_PARQUET_DIR, AGGREGATES_DIR, OUTPUTS_DIR, SAVED_MODELS_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# Baseline Climatological Period (as recommended by WMO & IMD)
BASELINE_START_YEAR = 1991
BASELINE_END_YEAR = 2010

# Chronological Train-Test Split (strictly chronological to respect temporal ordering)
TRAIN_START_YEAR = 1990
TRAIN_END_YEAR = 2020
TEST_START_YEAR = 2021
TEST_END_YEAR = 2025

# IMD Standard Seasons in India
IMD_SEASONS = {
    "Winter": [1, 2],
    "Summer": [3, 4, 5],            # Pre-monsoon / Hot weather
    "Monsoon": [6, 7, 8, 9],        # South-West Monsoon
    "Post-Monsoon": [10, 11, 12]    # North-East / Retreating Monsoon
}

def get_season_name(month: int) -> str:
    """Map a calendar month (1-12) to IMD standard season."""
    for season, months in IMD_SEASONS.items():
        if month in months:
            return season
    return "Unknown"

# Maharashtra Districts Metadata (Representative Agro-Climatic Zones)
DISTRICT_METADATA = {
    "Ratnagiri": {
        "zone": "Konkan Coastal (High Rainfall)",
        "lat": 16.9902,
        "lon": 73.3120,
        "elevation_m": 11,
        "normal_annual_rain_mm": 3200,
        "mean_temp_c": 27.2
    },
    "Mumbai": {
        "zone": "Konkan Coastal (Urban / Marine)",
        "lat": 18.9220,
        "lon": 72.8347,
        "elevation_m": 14,
        "normal_annual_rain_mm": 2400,
        "mean_temp_c": 27.8
    },
    "Pune": {
        "zone": "Western Ghats / Desh Transition",
        "lat": 18.5204,
        "lon": 73.8567,
        "elevation_m": 560,
        "normal_annual_rain_mm": 750,
        "mean_temp_c": 25.0
    },
    "Kolhapur": {
        "zone": "Western Ghats / Southern Desh",
        "lat": 16.7050,
        "lon": 74.2433,
        "elevation_m": 569,
        "normal_annual_rain_mm": 1100,
        "mean_temp_c": 25.4
    },
    "Chhatrapati Sambhajinagar": {
        "zone": "Marathwada (Rain-Shadow / Semi-Arid)",
        "lat": 19.8762,
        "lon": 75.3433,
        "elevation_m": 568,
        "normal_annual_rain_mm": 725,
        "mean_temp_c": 26.5
    },
    "Solapur": {
        "zone": "Marathwada / Drought-Prone Plain",
        "lat": 17.6599,
        "lon": 75.9064,
        "elevation_m": 458,
        "normal_annual_rain_mm": 670,
        "mean_temp_c": 27.5
    },
    "Nagpur": {
        "zone": "Vidarbha (Continental / Heatwave-Prone)",
        "lat": 21.1458,
        "lon": 79.0882,
        "elevation_m": 310,
        "normal_annual_rain_mm": 1150,
        "mean_temp_c": 27.1
    },
    "Nashik": {
        "zone": "North Maharashtra (Ghats Fringe)",
        "lat": 19.9975,
        "lon": 73.7898,
        "elevation_m": 600,
        "normal_annual_rain_mm": 810,
        "mean_temp_c": 24.8
    }
}

# ETCCDI-Style Extreme Weather Indices Configuration
ETCCDI_INDICES = {
    "TX90p": "Warm Days: Percentage of days when Daily Tmax > 90th percentile of baseline calendar day",
    "TN90p": "Warm Nights: Percentage of days when Daily Tmin > 90th percentile of baseline calendar day",
    "TX10p": "Cold Days: Percentage of days when Daily Tmax < 10th percentile of baseline calendar day",
    "TN10p": "Cold Nights: Percentage of days when Daily Tmin < 10th percentile of baseline calendar day",
    "R10mm": "Heavy Precipitation Days: Annual count of days with Daily Rainfall >= 10 mm",
    "R20mm": "Very Heavy Precipitation Days: Annual count of days with Daily Rainfall >= 20 mm",
    "R95p": "Very Wet Days: Total precipitation on days exceeding 95th percentile of wet days (Rain >= 1mm)",
    "R99p": "Extremely Wet Days: Total precipitation on days exceeding 99th percentile of wet days",
    "Rx1day": "Monthly/Annual Maximum 1-Day Precipitation (mm)",
    "Rx5day": "Monthly/Annual Maximum Consecutive 5-Day Precipitation (mm)",
    "CDD": "Consecutive Dry Days: Maximum consecutive days with daily rainfall < 1.0 mm"
}

# Quality Control Physical Bounds (Maharashtra Meteorological Sanity Range)
QC_LIMITS = {
    "tmin_c": (-5.0, 42.0),
    "tmax_c": (10.0, 52.0),
    "rainfall_mm": (0.0, 1100.0),    # Dapoli/Mahabaleshwar single-day peak record
    "humidity_pct": (2.0, 100.0),
    "wind_speed_kmh": (0.0, 180.0)
}
