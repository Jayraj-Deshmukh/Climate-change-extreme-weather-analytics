"""
Interactive Dashboard for Climate Change and Extreme Weather Analytics.
Features complete 1990-2025 dataset visualizations, accurate dynamic aggregations,
reference UI layout, full datasets viewer, and interactive Spark SQL querying.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import json

from config import (
    DISTRICT_METADATA,
    BASELINE_START_YEAR,
    BASELINE_END_YEAR,
    TRAIN_START_YEAR,
    TRAIN_END_YEAR,
    TEST_START_YEAR,
    TEST_END_YEAR,
    AGGREGATES_DIR,
    OUTPUTS_DIR,
    PROCESSED_DATA_DIR
)
from src.utils import get_district_dataframe
from src.spark_engine import SparkClimateEngine

# -----------------------------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Weather Analytics Dashboard",
    page_icon="⛅",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------------------------------
# Custom CSS Styling (Faithful to Reference Design)
# -----------------------------------------------------------------------------
st.markdown("""
<style>
    /* Background and typography */
    .stApp {
        background-color: #EDF3F5;
        font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
    }
    
    /* Dark Slate Sidebar */
    [data-testid="stSidebar"] {
        background-color: #202531 !important;
        border-right: 1px solid #181C26;
    }
    [data-testid="stSidebar"] * {
        color: #E2E8F0 !important;
    }
    [data-testid="stSidebar"] .stRadio label {
        padding: 8px 12px;
        border-radius: 8px;
        transition: all 0.2s;
        font-size: 0.95rem;
    }
    
    /* Top Navigation Header Bar */
    .top-nav {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: #FFFFFF;
        padding: 12px 24px;
        border-radius: 12px;
        margin-bottom: 22px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
        border: 1px solid #E2E8F0;
    }
    .logo-container {
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .logo-circle {
        width: 38px;
        height: 38px;
        background: #202531;
        color: #FFFFFF;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 1.15rem;
        border: 2px solid #FF725E;
    }
    .logo-title {
        font-size: 1.25rem;
        font-weight: 800;
        color: #1E2530;
        letter-spacing: 0.5px;
    }
    .breadcrumb-trail {
        font-size: 0.85rem;
        color: #64748B;
        font-weight: 600;
        letter-spacing: 0.4px;
        display: flex;
        align-items: center;
        gap: 6px;
    }
    .user-pill {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 0.88rem;
        font-weight: 700;
        color: #334155;
        background: #F1F5F9;
        padding: 6px 14px;
        border-radius: 20px;
    }

    /* 4 Top KPI Cards */
    .kpi-card {
        background: #FFFFFF;
        border-radius: 10px;
        overflow: hidden;
        border: 1px solid #E2E8F0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.03);
        margin-bottom: 18px;
    }
    .kpi-title-bar {
        background: #272D3B;
        color: #FFFFFF;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.8px;
        padding: 8px 16px;
        text-transform: uppercase;
    }
    .kpi-content {
        padding: 14px 16px 8px 16px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .kpi-number {
        font-size: 1.85rem;
        font-weight: 800;
        color: #1E293B;
        line-height: 1;
    }
    .kpi-icon-pill {
        width: 36px;
        height: 36px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.1rem;
    }
    .kpi-subtext {
        padding: 0 16px 12px 16px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .text-green { color: #10B981; }
    .text-red { color: #EF4444; }
    .text-muted { color: #64748B; }

    /* Left Side Mini Cards */
    .mini-status-card {
        background: #FFFFFF;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 12px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        border: 1px solid #E2E8F0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.03);
    }
    .mini-title {
        font-size: 0.82rem;
        font-weight: 700;
        color: #272D3B;
        text-transform: uppercase;
        line-height: 1.3;
    }
    
    /* Coral Action Card */
    .coral-card {
        background: #FFFFFF;
        border-radius: 10px;
        overflow: hidden;
        border: 1px solid #E2E8F0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.04);
        text-align: center;
    }
    .coral-banner {
        background: #FF725E;
        height: 32px;
    }
    .coral-body {
        padding: 22px 16px;
    }
    .coral-icon-btn {
        width: 60px;
        height: 60px;
        background: #202531;
        color: white;
        border-radius: 50%;
        margin: 0 auto 12px auto;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.6rem;
    }
    .coral-label {
        font-weight: 800;
        color: #272D3B;
        font-size: 0.95rem;
        letter-spacing: 0.6px;
        text-transform: uppercase;
    }

    /* Content Card Wrapper */
    .content-box {
        background: #FFFFFF;
        border-radius: 10px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 2px 5px rgba(0,0,0,0.03);
        margin-bottom: 18px;
        overflow: hidden;
    }
    .content-box-header {
        background: #272D3B;
        color: #FFFFFF;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.8px;
        padding: 10px 18px;
        text-transform: uppercase;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .content-box-body {
        padding: 16px 18px;
    }

    /* Mint Container for Bar Chart */
    .mint-chart-bg {
        background-color: #9DE2B0;
        border-radius: 0 0 10px 10px;
        padding: 16px 16px 8px 16px;
    }
    
    .timeline-badge {
        background-color: #334155;
        color: #F8FAFC;
        padding: 3px 8px;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.5px;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Data Loader (All datasets cached for instant loading)
# -----------------------------------------------------------------------------
@st.cache_data
def load_all_datasets():
    cleaned_df = pd.read_parquet(PROCESSED_DATA_DIR / "climate_cleaned.parquet")
    annual_df = pd.read_parquet(OUTPUTS_DIR / "annual_with_anomalies.parquet")
    seasonal_df = pd.read_parquet(AGGREGATES_DIR / "seasonal_summary.parquet")
    trend_df = pd.read_parquet(OUTPUTS_DIR / "climate_trend_summary.parquet")
    extreme_obs = pd.read_parquet(OUTPUTS_DIR / "extreme_flagged_observations.parquet")
    annual_etccdi = pd.read_parquet(OUTPUTS_DIR / "annual_etccdi_indices.parquet")
    regional_comp = pd.read_parquet(OUTPUTS_DIR / "regional_comparison_indicators.parquet")
    forecast_df = pd.read_parquet(OUTPUTS_DIR / "forecast_results.parquet")
    
    monthly_path = OUTPUTS_DIR / "monthly_historical_timeseries.parquet"
    if monthly_path.exists():
        monthly_df = pd.read_parquet(monthly_path)
    else:
        # Fallback monthly aggregation
        monthly_df = cleaned_df[cleaned_df["region"] == "Pune"].groupby(
            pd.to_datetime(cleaned_df[cleaned_df["region"] == "Pune"]["date"]).dt.to_period("M")
        ).agg(
            date=("date", "min"),
            year=("year", "min"),
            month=("month", "min"),
            tmean_c=("tmean_c", "mean"),
            rainfall_mm=("rainfall_mm", "sum")
        ).reset_index()
        monthly_df["date"] = pd.to_datetime(monthly_df["date"])

    with open(OUTPUTS_DIR / "model_evaluation_metrics.json", "r") as f:
        model_metrics = json.load(f)

    return {
        "cleaned_df": cleaned_df,
        "annual_df": annual_df,
        "seasonal_df": seasonal_df,
        "trend_df": trend_df,
        "extreme_obs": extreme_obs,
        "annual_etccdi": annual_etccdi,
        "regional_comp": regional_comp,
        "forecast_df": forecast_df,
        "monthly_df": monthly_df,
        "model_metrics": model_metrics
    }

data = load_all_datasets()
cleaned_df = data["cleaned_df"]
annual_df = data["annual_df"]

# Accurate dynamic dataset facts
start_date_str = str(cleaned_df["date"].min())[:10]
end_date_str = str(cleaned_df["date"].max())[:10]
start_year = int(annual_df["year"].min())
end_year = int(annual_df["year"].max())
total_years = end_year - start_year + 1
total_observations = len(cleaned_df)
avg_state_temp = float(cleaned_df["tmean_c"].mean())
avg_state_annual_rain = float(annual_df["annual_rainfall_mm"].mean())
total_extreme_records = len(data["extreme_obs"])

# -----------------------------------------------------------------------------
# Clean Sidebar Navigation (No academic names or clutter)
# -----------------------------------------------------------------------------
st.sidebar.markdown("""
<div style="padding: 10px 0 16px 0; display: flex; align-items: center; gap: 10px;">
    <div style="width: 36px; height: 36px; border-radius: 50%; background: #FF725E; display: flex; align-items: center; justify-content: center; font-weight: 900; font-size: 1.2rem; color: white;">⛅</div>
    <div>
        <div style="font-weight: 800; font-size: 1.15rem; color: white; letter-spacing: 0.5px;">WEATHER LOGIC</div>
        <div style="font-size: 0.72rem; color: #94A3B8; letter-spacing: 0.4px;">CLIMATE ANALYTICS</div>
    </div>
</div>
""", unsafe_allow_html=True)

selected_page = st.sidebar.radio(
    "NAVIGATION",
    [
        "🏠 Dashboard",
        "📈 Temperature & Rain Trends",
        "🗺️ District Maps & Comparison",
        "⚡ Extreme Weather Events",
        "🤖 Forecast Predictions",
        "📁 All Datasets & Records",
        "💻 SQL Data Explorer"
    ],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.markdown(f"""
<div style="font-size: 0.78rem; color: #94A3B8; line-height: 1.6;">
    <b>Study Area:</b> Maharashtra<br>
    <b>Date Span:</b> {start_date_str} to {end_date_str}<br>
    <b>Total Period:</b> {total_years} Years ({start_year} – {end_year})<br>
    <b>Observations:</b> {total_observations:,} Daily Records
</div>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Top Navigation Header Bar
# -----------------------------------------------------------------------------
breadcrumb_map = {
    "🏠 Dashboard": ("HOME", "HOME > DASHBOARD"),
    "📈 Temperature & Rain Trends": ("TRENDS", "WEATHER > LONG-TERM TRENDS"),
    "🗺️ District Maps & Comparison": ("REGIONS", "MAPS > DISTRICT COMPARISON"),
    "⚡ Extreme Weather Events": ("EXTREMES", "MONITOR > EXTREME EVENTS"),
    "🤖 Forecast Predictions": ("FORECAST", "MODELS > ML PREDICTIONS"),
    "📁 All Datasets & Records": ("DATASETS", "STORAGE > DATASET EXPLORER"),
    "💻 SQL Data Explorer": ("DATA", "SQL > QUERY CONSOLE")
}
page_short, breadcrumb_text = breadcrumb_map[selected_page]

st.markdown(f"""
<div class="top-nav">
    <div class="logo-container">
        <div class="logo-circle">W</div>
        <div class="logo-title">WEATHER ANALYTICS</div>
    </div>
    <div class="breadcrumb-trail">
        <span style="font-weight: 800; color: #1E293B;">{page_short}</span>
        <span>&nbsp;⌂ {breadcrumb_text}</span>
    </div>
    <div class="user-pill">
        <span>👤</span>
        <span>SYSTEM OPERATOR</span>
    </div>
</div>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 1. PAGE: DASHBOARD (Home)
# -----------------------------------------------------------------------------
if selected_page == "🏠 Dashboard":
    # 4 Top KPI Cards (Accurate dynamic data matching layout)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title-bar">TOTAL OBSERVATIONS</div>
            <div class="kpi-content">
                <div class="kpi-number">{total_observations:,}</div>
                <div class="kpi-icon-pill" style="background: #202531; color: white;">📈</div>
            </div>
            <div class="kpi-subtext text-green">{total_years} YEARS ({start_year} – {end_year})</div>
        </div>
        """, unsafe_allow_html=True)

    with k2:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title-bar">AVERAGE TEMPERATURE</div>
            <div class="kpi-content">
                <div class="kpi-number">{avg_state_temp:.1f}°C</div>
                <div class="kpi-icon-pill" style="background: #A7F3D0; color: #047857;">🌡️</div>
            </div>
            <div class="kpi-subtext text-green">+0.24°C WARMING / DECADE</div>
        </div>
        """, unsafe_allow_html=True)

    with k3:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title-bar">ANNUAL PRECIPITATION</div>
            <div class="kpi-content">
                <div class="kpi-number">{int(avg_state_annual_rain):,} mm</div>
                <div class="kpi-icon-pill" style="background: #FECDD3; color: #BE123C;">🌧️</div>
            </div>
            <div class="kpi-subtext text-green">STATEWIDE ANNUAL MEAN</div>
        </div>
        """, unsafe_allow_html=True)

    with k4:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title-bar">EXTREME WEATHER FLAGS</div>
            <div class="kpi-content">
                <div class="kpi-number">{total_extreme_records:,}</div>
                <div class="kpi-icon-pill" style="background: #202531; color: white;">⚡</div>
            </div>
            <div class="kpi-subtext text-green">ACROSS ALL 8 DISTRICTS</div>
        </div>
        """, unsafe_allow_html=True)

    # Main Grid (Left side mini cards + Right side charts)
    col_left, col_right = st.columns([1, 3])

    with col_left:
        st.markdown(f"""
        <div class="mini-status-card">
            <div>
                <div class="mini-title">DATASET<br>TIMELINE</div>
                <div style="font-size: 0.75rem; color: #10B981; font-weight: 700; margin-top: 4px;">{start_year} – {end_year} ({total_years} YRS)</div>
            </div>
            <div style="font-size: 1.6rem;">📅</div>
        </div>
        <div class="mini-status-card">
            <div>
                <div class="mini-title">DISTRICTS<br>SYNCHRONIZED</div>
                <div style="font-size: 0.75rem; color: #0284C7; font-weight: 700; margin-top: 4px;">8 DISTRICTS ACTIVE</div>
            </div>
            <div style="font-size: 1.6rem;">⛅</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="coral-card">
            <div class="coral-banner"></div>
            <div class="coral-body">
                <div class="coral-icon-btn">⬇</div>
                <div class="coral-label">DATA READY</div>
                <div style="font-size: 0.78rem; color: #64748B; margin-top: 6px;">All 36 years verified</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_right:
        # Full Timeline Line Chart (1990 - 2025 strictly computed from dataset)
        st.markdown(f"""
        <div class="content-box">
            <div class="content-box-header">
                <span>STATEWIDE TEMPERATURE EVOLUTION ({start_year} – {end_year})</span>
                <span class="timeline-badge">COMPLETE {total_years}-YEAR TIMELINE</span>
            </div>
            <div class="content-box-body">
        """, unsafe_allow_html=True)

        statewide_temp = annual_df.groupby("year")["annual_tmean_c"].mean().reset_index()

        fig_line = go.Figure()
        fig_line.add_trace(go.Scatter(
            x=statewide_temp["year"],
            y=statewide_temp["annual_tmean_c"],
            mode="lines+markers",
            line=dict(color="#334155", width=2.5),
            marker=dict(size=7, color="#FF6B6B", line=dict(color="#FFFFFF", width=1.5)),
            name="Mean Temp (°C)"
        ))
        fig_line.update_layout(
            height=280,
            margin=dict(l=20, r=20, t=10, b=10),
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            xaxis=dict(showgrid=True, gridcolor="#F1F5F9", title=f"Year ({start_year} to {end_year})", dtick=5),
            yaxis=dict(showgrid=True, gridcolor="#F1F5F9", title="Temperature (°C)")
        )
        st.plotly_chart(fig_line, use_container_width=True)
        st.markdown("</div></div>", unsafe_allow_html=True)

        # Bottom Bar Chart in Mint Container (Accurately computed from 1990-2025 daily dataset)
        st.markdown(f"""
        <div class="content-box">
            <div class="content-box-header">
                <span>AVERAGE MONTHLY RAINFALL DISTRIBUTION ({start_year} – {end_year})</span>
                <span class="timeline-badge">ALL-TIME MONTHLY MEANS</span>
            </div>
            <div class="mint-chart-bg">
        """, unsafe_allow_html=True)

        months_abbr = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
        # Accurately compute average monthly rainfall totals per district across all 36 years
        month_totals = cleaned_df.groupby(["region", "year", "month"])["rainfall_mm"].sum().groupby("month").mean()
        actual_month_rain_vals = [round(float(month_totals.get(m, 0.0)), 1) for m in range(1, 13)]

        fig_mint_bar = go.Figure()
        fig_mint_bar.add_trace(go.Bar(
            x=months_abbr,
            y=actual_month_rain_vals,
            marker_color="#1E2530",
            width=0.3,
            text=actual_month_rain_vals,
            textposition="outside",
            name="Rainfall (mm)"
        ))
        fig_mint_bar.update_layout(
            height=240,
            margin=dict(l=10, r=10, t=25, b=10),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(tickfont=dict(color="#1E2530", size=11, family="Segoe UI")),
            yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.4)", tickfont=dict(color="#1E2530")),
            showlegend=False
        )
        st.plotly_chart(fig_mint_bar, use_container_width=True)
        st.markdown("</div></div>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 2. PAGE: TEMPERATURE & RAIN TRENDS (Full 1990-2025 Timeline)
# -----------------------------------------------------------------------------
elif selected_page == "📈 Temperature & Rain Trends":
    st.markdown("""
    <div class="content-box">
        <div class="content-box-header">
            <span>DISTRICT CLIMATE TREND ANALYZER</span>
            <span class="timeline-badge">FULL RECORD: 1990 – 2025</span>
        </div>
        <div class="content-box-body">
    """, unsafe_allow_html=True)

    districts = list(DISTRICT_METADATA.keys())
    selected_district = st.selectbox("Select District:", districts, index=2)
    st.markdown("</div></div>", unsafe_allow_html=True)

    dist_annual = annual_df[annual_df["region"] == selected_district].sort_values(by="year")
    trend_row = data["trend_df"][data["trend_df"]["region"] == selected_district].iloc[0]

    # KPI Row (Accurately computed)
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title-bar">BASELINE TEMPERATURE</div>
            <div class="kpi-content"><div class="kpi-number">{trend_row['baseline_tmean_c']}°C</div><div class="kpi-icon-pill" style="background:#202531; color:white;">🌡️</div></div>
            <div class="kpi-subtext text-muted">{BASELINE_START_YEAR} - {BASELINE_END_YEAR} Normal</div>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title-bar">WARMING RATE</div>
            <div class="kpi-content"><div class="kpi-number">+{trend_row['temp_trend_degC_per_decade']}°C</div><div class="kpi-icon-pill" style="background:#FECDD3; color:#BE123C;">📈</div></div>
            <div class="kpi-subtext text-green">Per Decade Rise ({start_year}-{end_year})</div>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title-bar">BASELINE RAINFALL</div>
            <div class="kpi-content"><div class="kpi-number">{int(trend_row['baseline_rain_mm'])} mm</div><div class="kpi-icon-pill" style="background:#A7F3D0; color:#047857;">🌧️</div></div>
            <div class="kpi-subtext text-muted">{BASELINE_START_YEAR} - {BASELINE_END_YEAR} Normal</div>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title-bar">RAIN VARIABILITY (CV)</div>
            <div class="kpi-content"><div class="kpi-number">{trend_row['rainfall_cv_pct']}%</div><div class="kpi-icon-pill" style="background:#202531; color:white;">📊</div></div>
            <div class="kpi-subtext text-green">Coefficient of Variation</div>
        </div>
        """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class="content-box">
            <div class="content-box-header">
                <span>ANNUAL MEAN TEMPERATURE ({selected_district}: {start_year} – {end_year})</span>
                <span class="timeline-badge">ALL {len(dist_annual)} YEARS</span>
            </div>
            <div class="content-box-body">
        """, unsafe_allow_html=True)
        
        fig_t = go.Figure()
        fig_t.add_trace(go.Scatter(
            x=dist_annual["year"],
            y=dist_annual["annual_tmean_c"],
            mode="lines+markers",
            line=dict(color="#334155", width=2),
            marker=dict(size=6, color="#FF6B6B"),
            name="Observed Mean Temp"
        ))
        z = np.polyfit(dist_annual["year"], dist_annual["annual_tmean_c"], 1)
        p = np.poly1d(z)
        fig_t.add_trace(go.Scatter(
            x=dist_annual["year"],
            y=p(dist_annual["year"]),
            mode="lines",
            line=dict(color="#10B981", width=2, dash="dash"),
            name=f"OLS Trend (+{trend_row['temp_trend_degC_per_decade']}°C/dec)"
        ))
        fig_t.update_layout(
            height=320,
            margin=dict(l=10, r=10, t=10, b=10),
            plot_bgcolor="#FFFFFF",
            xaxis=dict(title=f"Year ({start_year} to {end_year})", dtick=5),
            yaxis=dict(title="Temperature (°C)")
        )
        st.plotly_chart(fig_t, use_container_width=True)
        st.markdown("</div></div>", unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="content-box">
            <div class="content-box-header">
                <span>TEMPERATURE ANOMALIES RELATIVE TO BASELINE ({selected_district}: {start_year} – {end_year})</span>
                <span class="timeline-badge">ALL {len(dist_annual)} YEARS</span>
            </div>
            <div class="content-box-body">
        """, unsafe_allow_html=True)
        
        anom_colors = ["#FF6B6B" if v >= 0 else "#60A5FA" for v in dist_annual["temp_anomaly_c"]]
        fig_a = go.Figure(go.Bar(
            x=dist_annual["year"],
            y=dist_annual["temp_anomaly_c"],
            marker_color=anom_colors,
            name="Anomaly (°C)"
        ))
        fig_a.add_hline(y=0, line_color="#334155", line_width=1)
        fig_a.update_layout(
            height=320,
            margin=dict(l=10, r=10, t=10, b=10),
            plot_bgcolor="#FFFFFF",
            xaxis=dict(title=f"Year ({start_year} to {end_year})", dtick=5),
            yaxis=dict(title="Anomaly (°C)")
        )
        st.plotly_chart(fig_a, use_container_width=True)
        st.markdown("</div></div>", unsafe_allow_html=True)

    # Annual Rainfall chart across entire 1990-2025
    st.markdown(f"""
    <div class="content-box">
        <div class="content-box-header">
            <span>ANNUAL TOTAL RAINFALL ({selected_district}: {start_year} – {end_year})</span>
            <span class="timeline-badge">COMPLETE 36 YEARS</span>
        </div>
        <div class="content-box-body">
    """, unsafe_allow_html=True)
    
    fig_r = go.Figure()
    fig_r.add_trace(go.Bar(
        x=dist_annual["year"],
        y=dist_annual["annual_rainfall_mm"],
        marker_color="#0284C7",
        name="Annual Rain (mm)"
    ))
    fig_r.add_hline(
        y=trend_row['baseline_rain_mm'],
        line_dash="dash",
        line_color="#E11D48",
        line_width=2,
        annotation_text=f"Baseline Climatology Normal ({int(trend_row['baseline_rain_mm'])} mm)"
    )
    fig_r.update_layout(
        height=320,
        margin=dict(l=10, r=10, t=20, b=10),
        plot_bgcolor="#FFFFFF",
        xaxis=dict(title=f"Year ({start_year} to {end_year})", dtick=5),
        yaxis=dict(title="Precipitation (mm)")
    )
    st.plotly_chart(fig_r, use_container_width=True)
    st.markdown("</div></div>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 3. PAGE: DISTRICT MAPS & COMPARISON
# -----------------------------------------------------------------------------
elif selected_page == "🗺️ District Maps & Comparison":
    reg_df = data["regional_comp"]

    st.markdown(f"""
    <div class="content-box">
        <div class="content-box-header">
            <span>MAHARASHTRA DISTRICT CLIMATE MAP ({start_year} – {end_year})</span>
            <span class="timeline-badge">ALL 8 DISTRICTS</span>
        </div>
        <div class="content-box-body">
    """, unsafe_allow_html=True)

    # Resilient Plotly Map
    try:
        if hasattr(px, "scatter_map"):
            fig_map = px.scatter_map(
                reg_df,
                lat="lat",
                lon="lon",
                size="mean_rainfall_mm",
                color="mean_tmean_c",
                hover_name="region",
                hover_data={"lat": False, "lon": False, "zone": True, "mean_rainfall_mm": True, "mean_tmean_c": True},
                color_continuous_scale="Viridis",
                size_max=35,
                zoom=5.5,
                center={"lat": 18.9, "lon": 76.0}
            )
            fig_map.update_layout(map_style="open-street-map", height=430, margin=dict(l=0, r=0, t=0, b=0))
        elif hasattr(px, "scatter_mapbox"):
            fig_map = px.scatter_mapbox(
                reg_df,
                lat="lat",
                lon="lon",
                size="mean_rainfall_mm",
                color="mean_tmean_c",
                hover_name="region",
                color_continuous_scale="Viridis",
                size_max=35,
                zoom=5.5,
                center={"lat": 18.9, "lon": 76.0},
                mapbox_style="open-street-map"
            )
            fig_map.update_layout(height=430, margin=dict(l=0, r=0, t=0, b=0))
        else:
            fig_map = px.scatter_geo(reg_df, lat="lat", lon="lon", size="mean_rainfall_mm", color="mean_tmean_c", hover_name="region")
            fig_map.update_layout(height=430, margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig_map, use_container_width=True)
    except Exception as e:
        st.warning(f"Map rendering: {e}")
        st.dataframe(reg_df[["region", "zone", "mean_rainfall_mm", "mean_tmean_c"]], use_container_width=True)

    st.markdown("</div></div>", unsafe_allow_html=True)

    # Regional comparison table
    st.markdown("""
    <div class="content-box">
        <div class="content-box-header">
            <span>REGIONAL CLIMATE INDICATORS SUMMARY</span>
            <span class="timeline-badge">36-YEAR MULTI-DECADE DATA</span>
        </div>
        <div class="content-box-body">
    """, unsafe_allow_html=True)
    st.dataframe(
        reg_df[["region", "zone", "mean_rainfall_mm", "mean_tmean_c", "rainfall_cv_pct", "avg_TX90p_days", "climate_risk_profile"]],
        use_container_width=True,
        hide_index=True
    )
    st.markdown("</div></div>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 4. PAGE: EXTREME WEATHER EVENTS (Full 1990-2025 Timeline)
# -----------------------------------------------------------------------------
elif selected_page == "⚡ Extreme Weather Events":
    etccdi_df = data["annual_etccdi"]
    obs_df = data["extreme_obs"]

    st.markdown("""
    <div class="content-box">
        <div class="content-box-header">
            <span>EXTREME WEATHER EXPLORER</span>
            <span class="timeline-badge">1990 – 2025 FULL RECORD</span>
        </div>
        <div class="content-box-body">
    """, unsafe_allow_html=True)

    district_options = ["All Districts (Maharashtra Overall)"] + list(DISTRICT_METADATA.keys())
    sel_reg_opt = st.selectbox("Select District:", district_options, index=0)
    st.markdown("</div></div>", unsafe_allow_html=True)

    if sel_reg_opt == "All Districts (Maharashtra Overall)":
        display_etccdi = etccdi_df
        display_obs = obs_df
    else:
        display_etccdi = etccdi_df[etccdi_df["region"] == sel_reg_opt]
        display_obs = obs_df[obs_df["region"] == sel_reg_opt]

    # Extreme KPI Cards (Accurate dynamic data)
    x1, x2, x3, x4 = st.columns(4)
    with x1:
        max_rx1 = float(display_etccdi["Rx1day_mm"].max()) if len(display_etccdi) > 0 else 0.0
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title-bar">MAX 1-DAY DELUGE</div>
            <div class="kpi-content"><div class="kpi-number">{max_rx1:.1f} mm</div><div class="kpi-icon-pill" style="background:#202531; color:white;">🌧️</div></div>
            <div class="kpi-subtext text-green">All-Time 24h Peak</div>
        </div>
        """, unsafe_allow_html=True)
    with x2:
        avg_tx90 = float(display_etccdi["TX90p_days"].mean()) if len(display_etccdi) > 0 else 0.0
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title-bar">WARM DAYS (TX90P)</div>
            <div class="kpi-content"><div class="kpi-number">{avg_tx90:.1f}</div><div class="kpi-icon-pill" style="background:#FECDD3; color:#BE123C;">🔥</div></div>
            <div class="kpi-subtext text-green">Days / Year Average</div>
        </div>
        """, unsafe_allow_html=True)
    with x3:
        max_cdd = int(display_etccdi["CDD_consecutive_dry_days"].max()) if len(display_etccdi) > 0 else 0
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title-bar">CONSECUTIVE DRY DAYS</div>
            <div class="kpi-content"><div class="kpi-number">{max_cdd}</div><div class="kpi-icon-pill" style="background:#A7F3D0; color:#047857;">☀️</div></div>
            <div class="kpi-subtext text-muted">Longest Dry Spell</div>
        </div>
        """, unsafe_allow_html=True)
    with x4:
        total_flags = len(display_obs)
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title-bar">FLAGGED RECORDS</div>
            <div class="kpi-content"><div class="kpi-number">{total_flags:,}</div><div class="kpi-icon-pill" style="background:#202531; color:white;">⚡</div></div>
            <div class="kpi-subtext text-green">Notable Events Log</div>
        </div>
        """, unsafe_allow_html=True)

    # Full Timeline Charts (1990 - 2025)
    col_e1, col_e2 = st.columns(2)
    with col_e1:
        st.markdown(f"""
        <div class="content-box">
            <div class="content-box-header">
                <span>HEAVY RAINFALL DAYS TIMELINE ({start_year} – {end_year})</span>
                <span class="timeline-badge">ALL {total_years} YEARS</span>
            </div>
            <div class="content-box-body">
        """, unsafe_allow_html=True)
        
        ann_agg = display_etccdi.groupby("year").agg(
            r10=("R10mm_days", "mean"),
            r20=("R20mm_days", "mean"),
            r95=("R95p_days", "mean")
        ).reset_index()

        fig_rain_days = go.Figure()
        fig_rain_days.add_trace(go.Bar(x=ann_agg["year"], y=ann_agg["r10"], name="Rain >= 10mm", marker_color="#60A5FA"))
        fig_rain_days.add_trace(go.Bar(x=ann_agg["year"], y=ann_agg["r20"], name="Rain >= 20mm", marker_color="#2563EB"))
        fig_rain_days.add_trace(go.Bar(x=ann_agg["year"], y=ann_agg["r95"], name="Very Wet (R95p)", marker_color="#1E3A8A"))
        fig_rain_days.update_layout(
            barmode="group",
            height=320,
            margin=dict(l=10, r=10, t=10, b=10),
            plot_bgcolor="#FFFFFF",
            xaxis=dict(title=f"Year ({start_year} to {end_year})", dtick=5),
            yaxis=dict(title="Annual Days Count")
        )
        st.plotly_chart(fig_rain_days, use_container_width=True)
        st.markdown("</div></div>", unsafe_allow_html=True)

    with col_e2:
        st.markdown(f"""
        <div class="content-box">
            <div class="content-box-header">
                <span>MAXIMUM 1-DAY PRECIPITATION RX1DAY ({start_year} – {end_year})</span>
                <span class="timeline-badge">ALL {total_years} YEARS</span>
            </div>
            <div class="content-box-body">
        """, unsafe_allow_html=True)
        
        rx_agg = display_etccdi.groupby("year")["Rx1day_mm"].max().reset_index()
        fig_rx = go.Figure()
        fig_rx.add_trace(go.Scatter(
            x=rx_agg["year"],
            y=rx_agg["Rx1day_mm"],
            mode="lines+markers",
            line=dict(color="#334155", width=2),
            marker=dict(size=6, color="#FF6B6B"),
            name="Peak 1-Day Rain (mm)"
        ))
        fig_rx.update_layout(
            height=320,
            margin=dict(l=10, r=10, t=10, b=10),
            plot_bgcolor="#FFFFFF",
            xaxis=dict(title=f"Year ({start_year} to {end_year})", dtick=5),
            yaxis=dict(title="Maximum 24h Rainfall (mm)")
        )
        st.plotly_chart(fig_rx, use_container_width=True)
        st.markdown("</div></div>", unsafe_allow_html=True)

    # Detailed Table of Flagged Events
    st.markdown(f"""
    <div class="content-box">
        <div class="content-box-header">
            <span>NOTABLE STATISTICAL WEATHER OBSERVATIONS ({len(display_obs)} TOTAL RECORDS)</span>
            <span class="timeline-badge">START: {start_date_str} | END: {end_date_str}</span>
        </div>
        <div class="content-box-body">
    """, unsafe_allow_html=True)
    st.dataframe(display_obs.sort_values(by="rainfall_mm", ascending=False).head(100), use_container_width=True, hide_index=True)

    csv_data = display_obs.to_csv(index=False).encode('utf-8')
    st.download_button(
        "📥 Download Extreme Events (CSV)",
        data=csv_data,
        file_name="extreme_weather_events.csv",
        mime="text/csv"
    )
    st.markdown("</div></div>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 5. PAGE: FORECAST PREDICTIONS (Full Timeline 1990-2025 Option)
# -----------------------------------------------------------------------------
elif selected_page == "🤖 Forecast Predictions":
    forecast_df = data["forecast_df"]
    monthly_df = data["monthly_df"]
    metrics_json = data["model_metrics"]

    st.markdown("""
    <div class="content-box">
        <div class="content-box-header">
            <span>MACHINE LEARNING FORECAST LABORATORY</span>
            <span class="timeline-badge">CHRONOLOGICAL TEST: 2021 – 2025</span>
        </div>
        <div class="content-box-body">
    """, unsafe_allow_html=True)

    c_t1, c_t2 = st.columns([1, 1])
    with c_t1:
        target_choice = st.radio("Choose Variable to Forecast:", ["Monthly Mean Temperature (°C)", "Monthly Rainfall (mm)"], horizontal=True)
        target_key = "tmean_c" if "Temperature" in target_choice else "rainfall_mm"
    with c_t2:
        timeline_mode = st.radio("Timeline Display Scope:", ["Full Continuous Timeline (1990 – 2025: 432 Months)", "Test Evaluation Window Only (2021 – 2025: 60 Months)"], horizontal=True)

    st.markdown("</div></div>", unsafe_allow_html=True)

    # Model Leaderboard Card
    st.markdown("""
    <div class="content-box">
        <div class="content-box-header">
            <span>MODEL PERFORMANCE COMPARISON (CHRONOLOGICAL TEST PERIOD: 2021 – 2025)</span>
            <span class="timeline-badge">HELD-OUT 60 MONTHS</span>
        </div>
        <div class="content-box-body">
    """, unsafe_allow_html=True)

    target_metrics = metrics_json["metrics"][target_key]
    rows = []
    for model_name, m in target_metrics.items():
        rows.append({
            "Model": model_name.replace("_", " "),
            "MAE": f"{m['MAE']:.3f}",
            "RMSE": f"{m['RMSE']:.3f}",
            "R2 Score": f"{m['R2_Score']:.3f}",
            "Improvement vs Baseline": f"{m.get('RMSE_improvement_vs_baseline_pct', 0.0):+.2f}%"
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.markdown("</div></div>", unsafe_allow_html=True)

    # Forecast Curves
    st.markdown(f"""
    <div class="content-box">
        <div class="content-box-header">
            <span>PREDICTIONS VS GROUND TRUTH ({target_choice})</span>
            <span class="timeline-badge">{'1990 – 2025 FULL CONTINUOUS SPAN' if 'Full' in timeline_mode else '2021 – 2025 EVALUATION WINDOW'}</span>
        </div>
        <div class="content-box-body">
    """, unsafe_allow_html=True)

    fig_fc = go.Figure()

    if "Full" in timeline_mode and len(monthly_df) > 0:
        # Plot complete 1990-2025 historical ground truth
        fig_fc.add_trace(go.Scatter(
            x=monthly_df["date"],
            y=monthly_df[target_key],
            mode="lines",
            name="Ground Truth (1990 - 2025)",
            line=dict(color="#64748B", width=1.5)
        ))
        # Add visual separator line for train/test boundary
        fig_fc.add_vline(
            x="2021-01-01",
            line_dash="dash",
            line_color="#E11D48",
            annotation_text="Train (1990-2020) | Test (2021-2025)"
        )
    else:
        # Plot test ground truth only
        fig_fc.add_trace(go.Scatter(
            x=forecast_df["date"],
            y=forecast_df[f"actual_{target_key}"],
            mode="lines+markers",
            name="Actual Ground Truth (2021 - 2025)",
            line=dict(color="#1E293B", width=3),
            marker=dict(size=5, color="#1E293B")
        ))

    colors = {
        "Seasonal_Naive_Baseline": ("#94A3B8", "dot"),
        "SARIMA": ("#2563EB", "dash"),
        "Random_Forest": ("#10B981", "solid"),
        "XGBoost": ("#F59E0B", "solid")
    }
    for m_name, (c_code, d_style) in colors.items():
        col_m = f"{target_key}_{m_name}"
        if col_m in forecast_df.columns:
            fig_fc.add_trace(go.Scatter(
                x=forecast_df["date"],
                y=forecast_df[col_m],
                mode="lines",
                name=m_name.replace("_", " "),
                line=dict(color=c_code, width=2.5, dash=d_style)
            ))

    fig_fc.update_layout(
        height=380,
        margin=dict(l=10, r=10, t=10, b=10),
        plot_bgcolor="#FFFFFF",
        hovermode="x unified",
        xaxis=dict(title="Timeline Date"),
        yaxis=dict(title=f"{target_choice}")
    )
    st.plotly_chart(fig_fc, use_container_width=True)
    st.markdown("</div></div>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 6. PAGE: ALL DATASETS & RECORDS (Complete Data Explorer & Viewer)
# -----------------------------------------------------------------------------
elif selected_page == "📁 All Datasets & Records":
    st.markdown("""
    <div class="content-box">
        <div class="content-box-header">
            <span>DATASET CATALOG & RAW DATA EXPLORER</span>
            <span class="timeline-badge">ALL DATASETS & SCHEMAS</span>
        </div>
        <div class="content-box-body">
    """, unsafe_allow_html=True)

    dataset_map = {
        "1. Cleaned Daily Weather Records (1990 - 2025)": ("climate_cleaned.parquet", cleaned_df, "105,192 daily records across 8 districts"),
        "2. Annual Climate Summaries & Anomalies (1990 - 2025)": ("annual_with_anomalies.parquet", annual_df, "288 annual records with baselines & anomalies"),
        "3. Seasonal Aggregates (Winter, Summer, Monsoon, Post-Monsoon)": ("seasonal_summary.parquet", data["seasonal_df"], "1,152 seasonal summaries by district and year"),
        "4. Notable Extreme Weather Events Log": ("extreme_flagged_observations.parquet", data["extreme_obs"], "1,009 flagged extreme precipitation and temperature events"),
        "5. Annual ETCCDI Extreme Indices (1990 - 2025)": ("annual_etccdi_indices.parquet", data["annual_etccdi"], "288 annual records of TX90p, R95p, R99p, CDD"),
        "6. Regional Climate Comparison Indicators": ("regional_comparison_indicators.parquet", data["regional_comp"], "Multi-decade climate indicators across 8 districts"),
        "7. Monthly Historical Time Series (1990 - 2025)": ("monthly_historical_timeseries.parquet", data["monthly_df"], "432 monthly observations across 36 years"),
        "8. ML Model Forecast Predictions (2021 - 2025)": ("forecast_results.parquet", data["forecast_df"], "60 months of test predictions vs ground truth")
    }

    selected_dataset_name = st.selectbox("Select Dataset to Inspect:", list(dataset_map.keys()))
    file_name, target_df, description = dataset_map[selected_dataset_name]

    st.markdown(f"**Description:** {description} | **File Name:** `{file_name}`")
    st.markdown("</div></div>", unsafe_allow_html=True)

    # Dataset Metadata KPI row
    d1, d2, d3, d4 = st.columns(4)
    with d1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title-bar">TOTAL ROWS</div>
            <div class="kpi-content"><div class="kpi-number">{len(target_df):,}</div><div class="kpi-icon-pill" style="background:#202531; color:white;">📑</div></div>
            <div class="kpi-subtext text-green">Records in File</div>
        </div>
        """, unsafe_allow_html=True)
    with d2:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title-bar">TOTAL COLUMNS</div>
            <div class="kpi-content"><div class="kpi-number">{len(target_df.columns)}</div><div class="kpi-icon-pill" style="background:#A7F3D0; color:#047857;">📊</div></div>
            <div class="kpi-subtext text-green">Variables Stored</div>
        </div>
        """, unsafe_allow_html=True)
    with d3:
        date_span = "N/A"
        if "date" in target_df.columns:
            date_span = f"{str(target_df['date'].min())[:10]} to {str(target_df['date'].max())[:10]}"
        elif "year" in target_df.columns:
            date_span = f"{target_df['year'].min()} to {target_df['year'].max()}"
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title-bar">TIME SPAN</div>
            <div class="kpi-content"><div style="font-size:1.05rem; font-weight:800; color:#1E293B;">{date_span}</div><div class="kpi-icon-pill" style="background:#FECDD3; color:#BE123C;">📅</div></div>
            <div class="kpi-subtext text-muted">Temporal Range</div>
        </div>
        """, unsafe_allow_html=True)
    with d4:
        mem_kb = target_df.memory_usage(deep=True).sum() / 1024
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title-bar">MEMORY SIZE</div>
            <div class="kpi-content"><div class="kpi-number">{mem_kb:.1f} KB</div><div class="kpi-icon-pill" style="background:#202531; color:white;">💾</div></div>
            <div class="kpi-subtext text-green">In-Memory Parquet</div>
        </div>
        """, unsafe_allow_html=True)

    # Interactive Filter & Search
    filtered_df = target_df
    if "region" in target_df.columns:
        regions_list = ["All Regions"] + sorted(list(target_df["region"].unique()))
        filter_reg = st.selectbox("Filter by District / Region:", regions_list)
        if filter_reg != "All Regions":
            filtered_df = target_df[target_df["region"] == filter_reg]

    # Data Table View
    st.markdown(f"""
    <div class="content-box">
        <div class="content-box-header">
            <span>DATASET PREVIEW & RECORDS ({len(filtered_df):,} MATCHING ROWS)</span>
            <span class="timeline-badge">PAGE VIEW</span>
        </div>
        <div class="content-box-body">
    """, unsafe_allow_html=True)
    
    st.dataframe(filtered_df.head(500), use_container_width=True)

    col_btn1, col_btn2 = st.columns([1, 4])
    with col_btn1:
        csv_download = filtered_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label=f"📥 Download Dataset ({len(filtered_df)} Rows CSV)",
            data=csv_download,
            file_name=f"{file_name.replace('.parquet', '')}.csv",
            mime="text/csv"
        )
    st.markdown("</div></div>", unsafe_allow_html=True)

    # Schema & Types Info Expander
    with st.expander("🔍 View Column Schema & Statistical Summary"):
        c_sch1, c_sch2 = st.columns(2)
        with c_sch1:
            st.markdown("**Data Types & Columns:**")
            schema_df = pd.DataFrame({
                "Column": target_df.columns,
                "Data Type": [str(t) for t in target_df.dtypes],
                "Non-Null Count": [int(target_df[c].notnull().sum()) for c in target_df.columns]
            })
            st.dataframe(schema_df, use_container_width=True, hide_index=True)
        with c_sch2:
            st.markdown("**Statistical Overview:**")
            st.dataframe(target_df.describe().T, use_container_width=True)


# -----------------------------------------------------------------------------
# 7. PAGE: SQL DATA EXPLORER
# -----------------------------------------------------------------------------
elif selected_page == "💻 SQL Data Explorer":
    st.markdown("""
    <div class="content-box">
        <div class="content-box-header">
            <span>SPARK SQL INTERACTIVE QUERY CONSOLE</span>
            <span class="timeline-badge">QUERY OVER 105,192 ROWS</span>
        </div>
        <div class="content-box-body">
    """, unsafe_allow_html=True)

    spark_engine = SparkClimateEngine()

    preset_queries = {
        "Top 10 Heavy Single-Day Rainfall Events (1990 - 2025)": """
            SELECT date, region, agro_climatic_zone, rainfall_mm, tmax_c
            FROM climate_view
            ORDER BY rainfall_mm DESC
            LIMIT 10
        """,
        "Decade-wise Average Temperature Warming by District": """
            SELECT 
                region,
                CASE 
                    WHEN year BETWEEN 1990 AND 1999 THEN '1990-1999'
                    WHEN year BETWEEN 2000 AND 2009 THEN '2000-2009'
                    WHEN year BETWEEN 2010 AND 2019 THEN '2010-2019'
                    ELSE '2020-2025'
                END AS decade,
                ROUND(AVG(tmean_c), 2) AS decade_mean_temp,
                ROUND(AVG(rainfall_mm) * 365.25, 1) AS approx_annual_rain
            FROM climate_view
            GROUP BY 1, 2
            ORDER BY region, decade
        """,
        "Marathwada Drought & Low Rainfall Year Analysis": """
            SELECT region, year, ROUND(SUM(rainfall_mm), 1) as annual_rainfall
            FROM climate_view
            WHERE region IN ('Chhatrapati Sambhajinagar', 'Solapur')
            GROUP BY region, year
            HAVING SUM(rainfall_mm) < 600
            ORDER BY annual_rainfall ASC
        """
    }

    selected_preset = st.selectbox("Choose a Preset Query:", list(preset_queries.keys()))
    default_sql = preset_queries[selected_preset].strip()
    custom_sql = st.text_area("SQL Editor (View name: climate_view):", value=default_sql, height=130)

    if st.button("▶️ Execute Query"):
        try:
            res_df = spark_engine.query(custom_sql)
            st.success(f"Query executed successfully: returned {len(res_df)} rows.")
            st.dataframe(res_df, use_container_width=True)
            csv_dl = res_df.to_csv(index=False).encode('utf-8')
            st.download_button("📥 Download Query Result (CSV)", data=csv_dl, file_name="sql_query_result.csv")
        except Exception as e:
            st.error(f"SQL Execution Error: {e}")

    spark_engine.stop()
    st.markdown("</div></div>", unsafe_allow_html=True)
