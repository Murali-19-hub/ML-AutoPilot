# ML AutoPilot — Machine Learning Automation

An **Aurora Glass** end-to-end **Machine Learning Automation** dashboard built with **Streamlit**, **Scikit-Learn**, and **Plotly**.

## Features

1. **Aurora Glass UI & Pipeline Stepper**: Frosted glassmorphic cards, animated SVG neural header, 4-tile live telemetry strip, and a real-time 8-step vertical pipeline progress tracker.
2. **Multi-Format Upload & Sample Datasets**: Upload CSV, Excel, JSON/JSONL, Parquet, Feather, SQLite, or ZIP datasets — or try built-in *Credit Default*, *House Prices*, and *Customer Churn* datasets.
3. **Data Overview & Visual EDA**: Preview, summary statistics, missing value chart, schema inspector, target rate donut, distributions, scatter relationships, and correlation heatmap.
4. **Cleaning, Preprocessing & Train-Test Split**: Duplicate removal, IQR outlier clipping, numeric/categorical imputation, scaling (`StandardScaler`, `MinMaxScaler`, `RobustScaler`), encoding (`One-Hot`, `Ordinal`), and interactive train-test split donut.
5. **Model Selection & Hyperparameter Tuning**: Train individual algorithms or compare all models via cross-validation, then tune with `GridSearchCV` or `RandomizedSearchCV`.
6. **Results Summary & Live Prediction**: Gauge meter, KPI metrics, confusion matrix, ROC curve, permutation feature importance, downloadable HTML/PDF reports, `.joblib` pipeline export, and live single-row or batch predictions.

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

Or on Windows, double-click `run.bat` (or run `python app.py`).
