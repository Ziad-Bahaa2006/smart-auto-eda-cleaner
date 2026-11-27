"""Smart Auto-EDA & Data Cleaner — Streamlit UI (all business logic lives in src/)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import analyzer, cleaner, exporter, forecaster, profiler, sample_data

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="Smart Auto-EDA & Cleaner", page_icon=":material/analytics:", layout="wide")
st.markdown(f"<style>{(ROOT / 'assets' / 'style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


# ------------------------------------------------------------------ caching
@st.cache_data(show_spinner=False)
def cached_read(data: bytes, filename: str) -> tuple[pd.DataFrame, str]:
    return sample_data.read_tabular(data, filename)


@st.cache_data(show_spinner=False)
def cached_sample() -> pd.DataFrame:
    return sample_data.generate_dirty_dataset()


@st.cache_data(show_spinner=False)
def cached_profile(df: pd.DataFrame) -> dict:
    return profiler.profile_dataframe(df)


@st.cache_data(show_spinner=False)
def cached_aggregate(df: pd.DataFrame, date_col: str, metric: str, freq: str) -> pd.Series:
    return forecaster.aggregate_series(df, date_col, metric, freq)


@st.cache_data(show_spinner=False)
def cached_excel(df: pd.DataFrame, before: dict, after: dict, log: list[str]) -> bytes:
    return exporter.to_excel_bytes(df, before, after, log)


@st.cache_data(show_spinner=False)
def cached_html(df: pd.DataFrame, before: dict, after: dict, log: list[str]) -> bytes:
    return exporter.build_html_report(df, before, after, log)


# ------------------------------------------------------------ session state
def init_state() -> None:
    defaults = {"raw_df": None, "cleaned_df": None, "cleaning_log": [], "source": None, "encoding": ""}
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def load_dataset(df: pd.DataFrame, source: str, encoding: str = "") -> None:
    st.session_state.update(raw_df=df, cleaned_df=None, cleaning_log=[], source=source, encoding=encoding)


def reset_dataset() -> None:
    st.session_state.update(cleaned_df=None, cleaning_log=[])


def active_df() -> pd.DataFrame:
    s = st.session_state
    return s.cleaned_df if s.cleaned_df is not None else s.raw_df


init_state()


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("## :material/analytics: Smart Auto-EDA")
    st.caption("Upload messy data, diagnose issues, clean, explore, forecast, and export.")
    upload = st.file_uploader("Upload CSV or Excel (≤ 50 MB)", type=["csv", "xlsx", "xls"])
    if upload is not None and st.session_state.source != upload.name:
        try:
            df_up, enc = cached_read(upload.getvalue(), upload.name)
            load_dataset(df_up, upload.name, enc)
        except Exception as exc:  # noqa: BLE001 - surface any parse error to the user
            st.error(f"Could not read file: {exc}")
    if st.button("Load Sample Dirty Dataset", icon=":material/dataset:", type="primary", width="stretch"):
        load_dataset(cached_sample(), "sample_dirty (built-in)")
        st.rerun()

    st.divider()
    if st.session_state.raw_df is None:
        st.markdown('<span class="badge badge-none">No dataset loaded</span>', unsafe_allow_html=True)
    else:
        cleaned = st.session_state.cleaned_df is not None
        st.markdown(
            f'<span class="badge {"badge-clean" if cleaned else "badge-raw"}">'
            f'{"Cleaned" if cleaned else "Raw"} Dataset</span>',
            unsafe_allow_html=True,
        )
        st.caption(f":material/description: {st.session_state.source}" + (f" · encoding: {st.session_state.encoding}" if st.session_state.encoding else ""))
        st.caption(f"{len(active_df()):,} rows × {active_df().shape[1]} columns")
        if st.button("Reset to Original", icon=":material/restart_alt:", width="stretch", disabled=not cleaned):
            reset_dataset()
            st.rerun()


# --------------------------------------------------------------------- hero
st.markdown(
    '<div class="hero"><h1>Smart Auto-EDA &amp; Data Cleaner</h1>'
    "<p>Turn messy spreadsheets into trustworthy insights in one click.</p></div>",
    unsafe_allow_html=True,
)

if st.session_state.raw_df is None:
    st.info("Upload a CSV/Excel file or click **Load Sample Dirty Dataset** in the sidebar to begin.", icon=":material/upload_file:")
    st.stop()

raw_df: pd.DataFrame = st.session_state.raw_df
df: pd.DataFrame = active_df()
raw_prof = cached_profile(raw_df)
prof = cached_profile(df)

tab_overview, tab_clean, tab_eda, tab_forecast, tab_export = st.tabs(
    [
        ":material/dashboard: Overview & Health",
        ":material/cleaning_services: Data Cleaner",
        ":material/bar_chart: Auto-EDA",
        ":material/trending_up: Forecasting",
        ":material/download: Export & Report",
    ]
)


def health_gauge(score: float) -> go.Figure:
    color = "#10B981" if score >= 80 else "#F59E0B" if score >= 50 else "#EF4444"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": "%"},
            title={"text": "Data Health Score"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 50], "color": "#FEE2E2"},
                    {"range": [50, 80], "color": "#FEF3C7"},
                    {"range": [80, 100], "color": "#D1FAE5"},
                ],
            },
        )
    )
    fig.update_layout(height=260, margin=dict(l=20, r=20, t=50, b=10))
    return fig


# ----------------------------------------------------------------- overview
with tab_overview:
    st.subheader("Dataset Health" + (" (after cleaning)" if st.session_state.cleaned_df is not None else " (raw)"))
    c1, c2 = st.columns([1, 2])
    with c1:
        st.plotly_chart(health_gauge(prof["health_score"]), width="stretch")
    with c2:
        k1, k2, k3 = st.columns(3)
        k1.metric("Total Rows", f"{prof['rows']:,}")
        k2.metric("Total Columns", prof["columns"])
        k3.metric("Memory", f"{prof['memory_mb']:.2f} MB")
        k4, k5, k6 = st.columns(3)
        k4.metric(
            "Missing Cells",
            f"{prof['missing_cells']:,}",
            f"{prof['missing_pct']}%" if prof["missing_cells"] else "0",
            delta_color="inverse",
        )
        k5.metric(
            "Duplicate Rows",
            f"{prof['duplicate_rows']:,}",
            f"{prof['duplicate_pct']}%" if prof["duplicate_rows"] else "0",
            delta_color="inverse",
        )
        k6.metric("Outlier Cells", f"{prof['outlier_cells']:,}")
    if prof["penalties"]:
        with st.expander("How is the score calculated?"):
            st.write("Penalty points deducted from 100:")
            st.dataframe(pd.DataFrame(prof["penalties"].items(), columns=["Factor", "Penalty"]), hide_index=True)
    st.markdown("#### Data Preview")
    st.dataframe(df.head(100), width="stretch", height=280)
    st.markdown("#### Column Diagnostics")
    st.dataframe(prof["column_table"], width="stretch", hide_index=True)


# ------------------------------------------------------------------ cleaner
with tab_clean:
    st.subheader("One-Click Auto-Clean")
    st.caption("Runs all recommended steps: numeric/date fixes, text cleanup, duplicates, missing values and IQR outlier capping.")
    if st.button("Auto-Clean Dataset", icon=":material/auto_fix_high:", type="primary"):
        out, log = cleaner.auto_clean(raw_df)
        st.session_state.cleaned_df, st.session_state.cleaning_log = out, log
        st.rerun()

    st.markdown("#### Granular Controls")
    with st.form("granular"):
        a, b = st.columns(2)
        with a:
            do_num = st.checkbox("Fix numeric strings ($, ',', %, EGP)", True)
            do_date = st.checkbox("Auto-parse dates", True)
            do_text = st.checkbox("Clean text columns (trim + casing)", True)
            case = st.selectbox("Text casing", ["title", "lower", "none"])
            do_dup = st.checkbox("Remove duplicates", True)
        with b:
            do_miss = st.checkbox("Handle missing values", True)
            num_s = st.selectbox("Numeric strategy", ["median", "mean", "zero", "drop"])
            cat_s = st.selectbox("Categorical strategy", ["mode", "unknown", "drop"])
            do_out = st.checkbox("Handle outliers (IQR)", True)
            out_m = st.selectbox("Outlier method", ["cap", "remove"], format_func=lambda x: "Cap (winsorize)" if x == "cap" else "Remove rows")
        apply = st.form_submit_button("Apply Selected Steps")
    if apply:
        cfg = cleaner.CleaningConfig(do_num, do_date, do_text, case, do_dup, do_miss, num_s, cat_s, do_out, out_m)
        out, log = cleaner.run_pipeline(df, cfg)
        st.session_state.cleaned_df = out
        st.session_state.cleaning_log = st.session_state.cleaning_log + log
        st.rerun()

    if st.session_state.cleaned_df is not None:
        st.markdown("#### Before vs. After")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Health Score", f"{prof['health_score']}%", f"{prof['health_score'] - raw_prof['health_score']:+.1f} pts")
        m2.metric("Rows", f"{prof['rows']:,}", f"{prof['rows'] - raw_prof['rows']:+,}", delta_color="off")
        miss_diff = prof["missing_cells"] - raw_prof["missing_cells"]
        dup_diff = prof["duplicate_rows"] - raw_prof["duplicate_rows"]
        m3.metric(
            "Missing Cells",
            f"{prof['missing_cells']:,}",
            f"{miss_diff:+,}" if miss_diff else "0",
            delta_color="inverse",
        )
        m4.metric(
            "Duplicates",
            f"{prof['duplicate_rows']:,}",
            f"{dup_diff:+,}" if dup_diff else "0",
            delta_color="inverse",
        )
        st.markdown("#### Audit Trail")
        for i, entry in enumerate(st.session_state.cleaning_log, 1):
            st.markdown(f'<div class="log-item"><b>{i}.</b> {entry}</div>', unsafe_allow_html=True)
        st.markdown("#### Cleaned Data Preview")
        st.dataframe(df.head(100), width="stretch", height=260)
    else:
        st.info("No cleaning applied yet. Use Auto-Clean or pick specific steps above.")


# ---------------------------------------------------------------------- EDA
with tab_eda:
    kinds = analyzer.classify_columns(df)
    st.subheader("Key Insights")
    for ins in analyzer.generate_insights(df):
        st.markdown(f'<div class="insight">{ins}</div>', unsafe_allow_html=True)

    st.subheader("Numeric Distributions")
    if kinds["numeric"]:
        view = st.radio("View", ["Single column", "Grid (all)"], horizontal=True)
        if view == "Single column":
            col = st.selectbox("Numeric column", kinds["numeric"])
            fig = analyzer.histogram_with_box(df, col)
            if fig:
                st.plotly_chart(fig, width="stretch")
            else:
                st.info("Column is empty.")
        else:
            cols = st.columns(2)
            for i, c in enumerate(kinds["numeric"]):
                fig = analyzer.histogram_with_box(df, c)
                if fig:
                    cols[i % 2].plotly_chart(fig, width="stretch")
    else:
        st.info("No numeric columns detected. Try cleaning the data first (Fix numeric strings).")

    st.subheader("Categorical Breakdown")
    cats = analyzer.chartable_categoricals(df)
    if cats:
        ccol = st.selectbox("Categorical column", cats)
        fig = analyzer.category_bar(df, ccol)
        if fig:
            st.plotly_chart(fig, width="stretch")
    else:
        st.info("No suitable categorical columns found.")

    st.subheader("Correlation Heatmap")
    heat = analyzer.correlation_heatmap(df)
    if heat:
        st.plotly_chart(heat, width="stretch")
    else:
        st.info("At least two numeric columns with variation are needed for a correlation heatmap.")


# ----------------------------------------------------------------- forecast
with tab_forecast:
    st.subheader("Time-Series Forecast")
    date_cols, metric_cols = forecaster.detect_ts_columns(df)
    if not date_cols or not metric_cols:
        st.info("Forecasting needs at least one datetime column and one numeric column. "
                "Run **Auto-Clean** to convert date/number text columns automatically.")
    else:
        f1, f2, f3, f4 = st.columns(4)
        dcol = f1.selectbox("Date column", date_cols)
        mcol = f2.selectbox("Metric", metric_cols, index=metric_cols.index("revenue") if "revenue" in metric_cols else 0)
        freq = f3.selectbox("Frequency", list(forecaster.FREQS), index=2)
        horizon = f4.slider("Horizon (periods)", 1, 12, 3)
        series = cached_aggregate(df, dcol, mcol, freq)
        try:
            res = forecaster.forecast_series(series, horizon, freq)
            k1, k2, k3 = st.columns(3)
            k1.metric(f"Predicted total (next {horizon})", f"{res.kpis['predicted_total']:,.0f}")
            gp = res.kpis["growth_pct"]
            k2.metric("Growth vs previous period", "n/a" if pd.isna(gp) else f"{gp:+.1f}%")
            if " (" in res.model and res.model.endswith(")"):
                model_name, model_detail = res.model[:-1].split(" (", 1)
                model_detail = model_detail.capitalize()
            else:
                model_name, model_detail = res.model, None
            k3.metric("Model", model_name, model_detail, delta_color="off", delta_arrow="off")
            st.plotly_chart(forecaster.forecast_figure(res, mcol), width="stretch")
        except ValueError as exc:
            st.warning(str(exc))


# ------------------------------------------------------------------- export
with tab_export:
    st.subheader("Export & Executive Report")
    log = st.session_state.cleaning_log
    if st.session_state.cleaned_df is None:
        st.warning("You are exporting the **raw** dataset. Run a cleaning step first for best results.")
    enc_choice = st.radio("CSV encoding", ["utf-8-sig", "cp1256"], horizontal=True,
                          help="utf-8-sig opens Arabic text correctly in Excel; cp1256 is legacy Arabic Windows.")
    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button("Cleaned CSV", exporter.to_csv_bytes(df, enc_choice), "cleaned_data.csv", "text/csv",
                           icon=":material/table_view:", width="stretch", type="primary")
        st.caption("UTF-8 (BOM) or CP1256 clean CSV with full Arabic Excel compatibility.")
    with d2:
        st.download_button("Styled Excel", cached_excel(df, raw_prof, prof, log), "cleaned_data.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           icon=":material/grid_on:", width="stretch")
        st.caption("Multi-sheet styled `.xlsx` workbook with cleaned data, KPI comparison, and audit log.")
    with d3:
        st.download_button("Executive Report (HTML)", cached_html(df, raw_prof, prof, log), "executive_report.html",
                           "text/html", icon=":material/description:", width="stretch")
        st.caption("Standalone, printable HTML executive summary with summary stats and embedded Plotly charts.")
