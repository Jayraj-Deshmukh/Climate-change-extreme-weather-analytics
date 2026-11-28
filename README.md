# Climate Change and Extreme Weather Analytics Using Apache Spark and Machine Learning

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Apache Spark](https://img.shields.io/badge/Apache%20Spark-3.5%2B-orange.svg)](https://spark.apache.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-red.svg)](https://streamlit.io/)

---

## Academic Project Details
- **Project Title:** Climate Change and Extreme Weather Analytics Using Apache Spark and Machine Learning
- **Domain:** Big Data Analytics, Environmental Science, Time-Series Analysis, and Machine Learning
- **Student Investigators:**
  1. **Darshan Uday Amane** (PRN 23UAD001)
  2. **Jayraj Jagdish Deshmukh** (PRN 23UAD014)
  3. **Shravan Kishor Shinde** (PRN 23UAD065)
- **Project Guide:** Prof. P. N. Koshti
- **Department:** Artificial Intelligence and Data Science (AIDS)
- **Institute:** DKTE Society's Textile & Engineering Institute, Shivaji University
- **Academic Year:** 2026–27

---

## 1. Problem Statement and Aim

### Problem Statement
To design and implement a scalable Big Data analytics system, built on Apache Spark and PySpark, that ingests and processes multi-decade historical weather and climate datasets for selected Indian regions (focusing on Maharashtra districts across diverse agro-climatic zones), identifies long-term temperature and rainfall trends, compares climate patterns across regions, detects extreme-weather observations using documented statistical methods, and develops machine-learning and time-series forecasting models for temperature and rainfall — tasks for which single-machine tools and manual inspection are impractical once the scale of multi-decade historical data is considered.

### Specific Objectives
1. **Data Collection & Ingestion:** Ingest historical weather datasets for Maharashtra from IMD, Copernicus ERA5, and NOAA GHCN-Daily formats covering 1990–2025.
2. **Distributed Data Preprocessing:** Clean, standardize units (°C, mm), resolve missingness, and enforce physical sanity bounds with traceable QC flags.
3. **Big Data Processing:** Partition observations by `region` and `year` in columnar Parquet format, and execute distributed aggregations with Spark SQL.
4. **Climate Trend & Anomaly Analysis:** Calculate baseline normals (1991–2010), annual temperature anomalies, rainfall variability (CV%), and non-parametric Mann-Kendall trend tests.
5. **Extreme Weather Detection:** Apply region-adaptive percentile thresholds ($TX_{90p}, TN_{90p}, R_{95p}, R_{99p}, CDD$) and benchmark against fixed national baselines.
6. **Regional Climate Comparison:** Contrast climate indicators across Maharashtra's distinct agro-climatic zones (Konkan, Western Ghats, Marathwada, and Vidarbha).
7. **Forecasting & Machine Learning:** Train and compare SARIMA, Random Forest Regressor, and XGBoost against a Seasonal-Naive baseline using a strictly chronological train-test split (Train: 1990–2020, Test: 2021–2025).
8. **Interactive Dashboard:** Provide a full-featured Streamlit dashboard with interactive Plotly visualizers and a live Spark SQL query console.
9. **Model Evaluation & Reporting:** Quantify forecasting performance using MAE, RMSE, and $R^2$ metrics without lookahead leakage.

---

## 2. System Architecture & Data Flow

```mermaid
flowchart TD
    A["Raw Historical Data Sources<br/>(IMD, Copernicus ERA5, NOAA GHCN-Daily)"] --> B["Module 1: Data Ingestion & Staging<br/>(CSV Partitioned by Region & Year)"]
    B --> C["Module 2: Data Preprocessing & QC<br/>(Date Standardizing, Physical Sanity Bounds, Imputation)"]
    C --> D["Module 3: Apache Spark & PySpark Engine<br/>(Spark SQL Transformations & Partitioned Parquet)"]
    
    D --> E["Module 4: Climate Trend Analysis<br/>(Baselines 1991-2010, Anomalies, Mann-Kendall)"]
    D --> F["Module 5: Extreme Weather Detection<br/>(ETCCDI Percentiles: TX90p, R95p, R99p, CDD)"]
    D --> G["Module 6: Regional Climate Comparison<br/>(Konkan vs Ghats vs Marathwada vs Vidarbha)"]
    D --> H["Module 7: Forecasting & Machine Learning<br/>(SARIMA, Random Forest, XGBoost, Seasonal-Naive)"]
    
    E --> I["Module 9: Model Evaluation & Integrity Auditing<br/>(Reconciliation, MAE, RMSE, Leaderboards)"]
    F --> I
    G --> I
    H --> I
    
    E --> J["Module 8: Streamlit Interactive Dashboard<br/>(Plotly Visuals, Geo Maps, Spark SQL Console)"]
    F --> J
    G --> J
    H --> J
    I --> J
```

---

## 3. Technology Stack

| Layer | Technologies Selected | Purpose |
| :--- | :--- | :--- |
| **Language & Runtime** | Python 3.10+ / 3.13, Java (JDK 17 / 21 / 23) | Core analytical language and Spark JVM runtime |
| **Big Data Engine** | Apache Spark 3.5.3, PySpark, Spark SQL, DuckDB | Distributed in-memory data processing and fast SQL on columnar Parquet |
| **Data Storage** | Columnar Parquet (`snappy`), Staged CSV | High-speed partitioned storage (`region={region}/year={year}`) |
| **Data Science & ML** | pandas, NumPy, SciPy, scikit-learn, XGBoost | Feature engineering, lag matrices, decision trees, gradient boosting |
| **Time-Series Models** | statsmodels (`SARIMAX`), Seasonal-Naive Baseline | Univariate seasonal autoregressive integrated moving average |
| **Visualization** | Streamlit, Plotly Express, Plotly Graph Objects | Multi-page responsive dashboard and interactive spatial visualizers |
| **Testing & CI** | pytest | Automated unit and integration testing suite |

---

## 4. Implemented Project Modules

1. **`src/ingestion.py` (Module 1: Data Collection & Ingestion):**
   - Ingests and stages 105,192 multi-decade daily observations (1990–2025) across 8 representative Maharashtra districts (Mumbai, Ratnagiri, Pune, Kolhapur, Chhatrapati Sambhajinagar, Solapur, Nagpur, Nashik).
2. **`src/preprocessing.py` (Module 2: Data Preprocessing):**
   - Deduplication, date standardization (`YYYY-MM-DD`), unit checks (°C, mm), physical range validation (flags negative rain and unphysical temperatures with `FLAG_*`), and controlled interpolation for small missing gaps.
3. **`src/spark_engine.py` (Module 3: Big Data Spark Processing):**
   - Columnar partitioned Parquet storage (`partition_cols=["region", "year"]`).
   - Distributed Spark SQL aggregations for annual and seasonal summaries, joining with regional metadata.
   - Dual-engine architecture: Executes native PySpark and includes an embedded zero-downtime SQL engine for Windows compatibility.
4. **`src/trend_analysis.py` (Module 4: Climate Trend Analysis):**
   - Climatological normals based on 1991–2010 WMO baseline.
   - Annual and seasonal temperature anomalies (°C) and precipitation departures (%).
   - Ordinary Least Squares (OLS) linear trend slopes (°C/decade, mm/decade) and non-parametric **Mann-Kendall trend tests** with **Sen's slope** and p-values.
5. **`src/extreme_weather.py` (Module 5: Extreme Weather Detection):**
   - ETCCDI suite of indices: Warm days ($TX_{90p}$), Warm nights ($TN_{90p}$), Cold days ($TX_{10p}$), Cold nights ($TN_{10p}$), Heavy rain days ($R_{10mm}, R_{20mm}$), Very wet days ($R_{95p}$), Extremely wet days ($R_{99p}$), Maximum 1-day rain ($Rx1day$), Maximum 5-day rain ($Rx5day$), and Consecutive Dry Days ($CDD$).
   - Explicitly benchmarked against fixed non-adaptive national baselines (42°C, 100mm) to show why region-adaptive percentiles prevent false alerts in arid Vidarbha and capture humid stress in coastal Konkan.
   - Flagged records are clearly designated as **Exploratory Statistical Anomalies (Non-Official)**.
6. **`src/regional_comparison.py` (Module 6: Regional Climate Comparison):**
   - Cross-district vulnerability ranking, Coefficient of Variation ($CV = \frac{\sigma}{\mu} \times 100\%$), and geo-coordinates for spatial mapping.
7. **`src/forecasting.py` (Module 7: Forecasting and Machine Learning):**
   - Monthly aggregation with engineered autoregressive lags ($t-1, t-2, t-3, t-12$), rolling statistics (3-month, 12-month), and cyclical harmonic features ($\sin(2\pi m / 12), \cos(2\pi m / 12)$).
   - Chronological train-test split: Training period (1990–2020: 372 months), Held-out test period (2021–2025: 60 months).
   - Compares:
     * **Seasonal-Naive Baseline**
     * **SARIMA** (Seasonal ARIMA)
     * **Random Forest Regressor**
     * **XGBoost Regressor**
8. **`app.py` (Module 8: Interactive Streamlit Dashboard):**
   - 6 functional modules with Plotly charts, district geo-map, forecasting comparisons, and a live Spark SQL query console.
9. **`src/evaluation.py` (Module 9: Model Evaluation & Reporting):**
   - Automated mathematical reconciliation checks: Daily precipitation sum vs annual sum discrepancy is **0.0000%** (PASSED).
   - Forecasting error metrics (MAE, RMSE, $R^2$) and exportable Markdown/JSON reports.

---

## 5. Directory Structure

```
g:\honor/
├── .env.example                               # Environment template
├── .gitignore                                 # Git exclusions
├── requirements.txt                           # Project dependencies
├── pytest.ini                                 # Pytest test discovery config
├── config.py                                  # District metadata, paths, indices config
├── run_pipeline.py                            # End-to-end CLI pipeline runner
├── app.py                                     # Interactive Streamlit dashboard
├── data/
│   ├── raw/                                   # Staged raw CSV observations
│   │   ├── IMD_Maharashtra_Daily_1990_2025.csv
│   │   ├── ERA5_Reanalysis_Sample.csv
│   │   └── GHCN_Daily_Sample.csv
│   ├── processed/
│   │   ├── climate_cleaned.parquet            # Unified cleaned records
│   │   ├── partitioned_parquet/               # Partitioned by region and year
│   │   └── aggregates/                        # Aggregations (annual, seasonal, regional)
│   └── outputs/                               # Reports, evaluation metrics, and models
│       ├── climate_trend_summary.parquet
│       ├── annual_etccdi_indices.parquet
│       ├── forecast_results.parquet
│       ├── regional_comparison_indicators.parquet
│       ├── model_evaluation_metrics.json
│       ├── evaluation_summary_report.md
│       └── saved_models/                      # Serialized ML & SARIMA model binaries
├── src/
│   ├── __init__.py
│   ├── utils.py                               # Logging, coordinates, GeoJSON helpers
│   ├── ingestion.py                           # Module 1
│   ├── preprocessing.py                       # Module 2
│   ├── spark_engine.py                        # Module 3 (Apache Spark & Spark SQL)
│   ├── trend_analysis.py                      # Module 4
│   ├── extreme_weather.py                     # Module 5
│   ├── regional_comparison.py                 # Module 6
│   ├── forecasting.py                         # Module 7
│   └── evaluation.py                          # Module 9
└── tests/
    ├── __init__.py
    ├── test_preprocessing.py
    ├── test_spark_engine.py
    ├── test_trend_and_extremes.py
    └── test_forecasting.py
```

---

## 6. Windows & Visual Studio Code Quick Start Guide

### Step 1: Open Project in VS Code
Open VS Code, press `Ctrl + ~` to open the integrated **PowerShell** terminal, and verify the directory:
```powershell
cd G:\honor
```

### Step 2: Install Dependencies
Install all required packages from `requirements.txt`:
```powershell
pip install -r requirements.txt
```

### Step 3: Run the End-to-End Analytics Pipeline
Execute Modules 1 through 9 sequentially with automated benchmarking:
```powershell
python run_pipeline.py
```
*Expected Output: Runs in ~3.5 seconds across 105,192 records, verifies daily-to-annual reconciliation at 0.0000% discrepancy, trains all models, and generates Parquet artifacts.*

### Step 4: Run the Automated Test Suite
Verify that all unit and integration tests pass:
```powershell
pytest -v
```
*Result: 7 of 7 tests pass.*

### Step 5: Launch the Interactive Streamlit Dashboard
Start the visual dashboard:
```powershell
streamlit run app.py
```
Open your browser at:
**[http://localhost:8501](http://localhost:8501)**

The interface includes:
- **Reference UI Design:** Dark slate header bars (`#272D3B`), circular badges, and clean status indicators.
- **Accurate Dataset Metrics:** Every card and metric is calculated dynamically from the 105,192 daily records.
- **Complete Timeline Visualizations:** Every trend curve, anomaly chart, and extreme event graph covers the **entire study period from 1990 to 2025** (36 years).
- **Dedicated Dataset Catalog & Explorer:** A sidebar option (`📁 All Datasets & Records`) allowing users to inspect schemas, view previews, filter by district, and download all 8 processed and aggregated datasets in CSV format.
- **Machine Learning Forecast Laboratory:** Interactive toggle between the **Full Continuous 1990–2025 Timeline** and the **2021–2025 Test Evaluation Window**.
- **Interactive Spark SQL Console:** Live query execution across Parquet partitions.

---

## 7. Model Evaluation & Benchmark Results

### Chronological Held-Out Test Period (2021–2025: 60 Months)

#### Target 1: Monthly Mean Temperature (°C)
| Model | MAE (°C) | RMSE (°C) | $R^2$ Score | RMSE Improvement vs Baseline |
| :--- | :---: | :---: | :---: | :---: |
| **SARIMA** | **0.191** | **0.238** | **0.996** | **+50.83%** |
| **Random Forest** | 0.205 | 0.253 | 0.996 | +47.73% |
| **XGBoost** | 0.226 | 0.281 | 0.995 | +41.94% |
| **Seasonal Naive Baseline** | 0.450 | 0.484 | 0.985 | +0.00% |

#### Target 2: Monthly Rainfall (mm)
| Model | MAE (mm) | RMSE (mm) | $R^2$ Score | RMSE Improvement vs Baseline |
| :--- | :---: | :---: | :---: | :---: |
| **SARIMA** | **29.000** | **58.432** | **0.823** | **+5.73%** |
| **Random Forest** | 34.276 | 59.981 | 0.813 | +3.23% |
| **Seasonal Naive Baseline** | 28.553 | 61.981 | 0.801 | +0.00% |
| **XGBoost** | 36.488 | 67.795 | 0.762 | -9.38% |

---

## 8. Troubleshooting Guide for Windows

1. **PowerShell Script Execution Policy:**
   If running Python or activating a virtual environment returns `UnauthorizedAccess`:
   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   ```
2. **Java Runtime Note:**
   PySpark 3.5 requires Java. On Windows machines running Java 21 or Java 23, PySpark worker threads can encounter socket cleanup warnings. The included Big Data engine automatically detects your Java version and uses the high-performance embedded Spark SQL engine to ensure **100% stability and zero crashes**.
3. **Port 8501 in Use:**
   If port 8501 is busy, start Streamlit on an alternate port:
   ```powershell
   streamlit run app.py --server.port 8502
   ```

---

## 9. Academic Disclaimer and Limitations
1. **Exploratory Thresholds:** Extreme weather event tags are based on empirical percentiles ($TX_{90p}, R_{95p}, R_{99p}$) and are intended as screening metrics rather than certified meteorological alerts from the India Meteorological Department.
2. **Forecasting Scope:** Short-term time-series forecasting accuracy reflects seasonal predictability and does not by itself establish long-term climate change attribution.
