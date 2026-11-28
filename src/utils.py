"""
Utility functions, logging setup, and spatial mapping helpers.
"""

import logging
import sys
import json
import pandas as pd
import numpy as np
from pathlib import Path
from config import DISTRICT_METADATA

def setup_logger(name: str = "ClimateAnalytics", level: int = logging.INFO) -> logging.Logger:
    """Configures a standardized, clean console logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(level)
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)
        formatter = logging.Formatter(
            fmt="[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger

logger = setup_logger()

def get_district_dataframe() -> pd.DataFrame:
    """Returns a pandas DataFrame of all districts with coordinates and agro-climatic zones."""
    rows = []
    for district, meta in DISTRICT_METADATA.items():
        rows.append({
            "district": district,
            "zone": meta["zone"],
            "lat": meta["lat"],
            "lon": meta["lon"],
            "elevation_m": meta["elevation_m"],
            "normal_annual_rain_mm": meta["normal_annual_rain_mm"],
            "mean_temp_c": meta["mean_temp_c"]
        })
    return pd.DataFrame(rows)

def generate_maharashtra_geojson():
    """
    Returns a GeoJSON FeatureCollection containing polygon bounding representations
    for the primary Maharashtra districts for choropleth and spatial visualization.
    """
    features = []
    # Simplified regional bounding polygons representing district administrative centers
    offsets = {
        "Ratnagiri": [(16.6, 73.1), (17.4, 73.2), (17.3, 73.6), (16.5, 73.5)],
        "Mumbai": [(18.89, 72.77), (19.27, 72.82), (19.20, 72.98), (18.88, 72.93)],
        "Pune": [(18.15, 73.40), (19.00, 73.65), (18.80, 74.80), (18.10, 74.40)],
        "Kolhapur": [(16.30, 73.70), (17.00, 73.90), (16.90, 74.60), (16.20, 74.40)],
        "Chhatrapati Sambhajinagar": [(19.40, 74.80), (20.30, 75.10), (20.10, 76.00), (19.50, 75.80)],
        "Solapur": [(17.20, 75.20), (18.10, 75.50), (17.90, 76.40), (17.10, 76.20)],
        "Nagpur": [(20.70, 78.50), (21.50, 78.70), (21.40, 79.60), (20.60, 79.40)],
        "Nashik": [(19.60, 73.40), (20.50, 73.70), (20.40, 74.70), (19.70, 74.40)]
    }

    for district, coords in offsets.items():
        # GeoJSON uses [lon, lat] coordinates
        polygon_coords = [[lon, lat] for lat, lon in coords]
        polygon_coords.append(polygon_coords[0]) # Close loop
        
        feature = {
            "type": "Feature",
            "id": district,
            "properties": {
                "name": district,
                "zone": DISTRICT_METADATA[district]["zone"]
            },
            "geometry": {
                "type": "Polygon",
                "coordinates": [polygon_coords]
            }
        }
        features.append(feature)

    return {
        "type": "FeatureCollection",
        "features": features
    }

def format_metric(value: float, unit: str = "", precision: int = 2) -> str:
    """Format floating point numbers cleanly with units."""
    if value is None or np.isnan(value):
        return "N/A"
    return f"{value:.{precision}f} {unit}".strip()
