# ✨ Smart Auto-EDA & Data Cleaner

An interactive Streamlit app that turns messy CSV/Excel spreadsheets into clean, analysis-ready data: it diagnoses quality issues, cleans with one click (or custom rules), explores the data automatically, forecasts trends, and exports an executive report.

> **Live Demo:** _add your Streamlit Community Cloud URL here_

## Screenshots
_Add screenshots here (e.g. `assets/screenshots/overview.png`, `cleaner.png`, `forecast.png`)._

## Features
- **Ingestion** – `.csv`, `.xlsx`, `.xls` (≤ 50 MB). CSV encodings tried in order: `utf-8`, `utf-8-sig`, `cp1256` (Arabic Windows), `latin1`. Built-in *Load Sample Dirty Dataset* demo.
- **Health Profiler** – 0–100% health score (weighted penalties for missing cells, duplicates, malformed text columns, outliers), KPIs and a column-level issue table.
- **Cleaning Engine** – one-click Auto-Clean plus granular controls: duplicates, text trimming/casing, numeric strings (`$`, `,`, `%`, `EGP`), mixed-format date parsing, missing-value strategies, IQR outlier capping/removal. Full audit trail, before/after metrics and *Reset to Original*.
- **Auto-EDA** – plain-English insights, histograms with boxplots, top-10 category bars, correlation heatmap.
- **Forecasting** – Holt-Winters (statsmodels) with a scikit-learn linear fallback, daily/weekly/monthly aggregation, 1–12 period horizon, confidence band and growth KPIs.
- **Export** – CSV (`utf-8-sig` or `cp1256` for Arabic), styled multi-sheet Excel, and a standalone HTML executive report with embedded Plotly charts.

## Project Structure
```text
app.py              Streamlit UI only
src/                sample_data, profiler, cleaner, analyzer, forecaster, exporter
tests/              pytest suites for profiler and cleaner
assets/style.css    SaaS-style theme
data/sample_dirty.csv
```

## Local Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m src.sample_data      # (re)generate data/sample_dirty.csv
pytest -q                      # run tests
streamlit run app.py
```

## Tech Stack
Streamlit · pandas · NumPy · Plotly · statsmodels · scikit-learn · openpyxl · pytest. No heavy or C++-build dependencies, so it deploys in one click on Streamlit Community Cloud.

## License
MIT
