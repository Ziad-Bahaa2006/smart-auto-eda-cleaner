"""Export helpers: CSV, styled Excel and a standalone HTML executive report."""
from __future__ import annotations

import html
import io
from datetime import datetime
from typing import Any

import pandas as pd
import plotly.io as pio
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from src import analyzer


def to_csv_bytes(df: pd.DataFrame, encoding: str = "utf-8-sig") -> bytes:
    """Serialise to CSV. 'utf-8-sig' (default) opens Arabic text correctly in Excel; 'cp1256' also supported."""
    text = df.to_csv(index=False)
    if encoding == "cp1256":
        return text.encode("cp1256", errors="replace")
    return text.encode("utf-8-sig")


def _comparison_rows(before: dict[str, Any], after: dict[str, Any]) -> list[tuple[str, Any, Any]]:
    return [
        ("Health Score (%)", before["health_score"], after["health_score"]),
        ("Rows", before["rows"], after["rows"]),
        ("Columns", before["columns"], after["columns"]),
        ("Missing Cells", before["missing_cells"], after["missing_cells"]),
        ("Duplicate Rows", before["duplicate_rows"], after["duplicate_rows"]),
        ("Outlier Cells", before["outlier_cells"], after["outlier_cells"]),
        ("Memory (MB)", before["memory_mb"], after["memory_mb"]),
    ]


def to_excel_bytes(df: pd.DataFrame, before: dict[str, Any], after: dict[str, Any], log: list[str]) -> bytes:
    """Multi-sheet styled workbook: Cleaned_Data and Cleaning_Summary."""
    buf = io.BytesIO()
    header_fill = PatternFill("solid", fgColor="4F46E5")
    header_font = Font(bold=True, color="FFFFFF")
    export_df = df.copy()
    for c in export_df.columns:  # Excel has no tz/NaT issues, but keep dates tidy
        if pd.api.types.is_datetime64_any_dtype(export_df[c]):
            export_df[c] = export_df[c].dt.strftime("%Y-%m-%d")

    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        export_df.to_excel(writer, sheet_name="Cleaned_Data", index=False)
        ws = writer.sheets["Cleaned_Data"]
        for i, col in enumerate(export_df.columns, start=1):
            cell = ws.cell(row=1, column=i)
            cell.font, cell.fill = header_font, header_fill
            cell.alignment = Alignment(horizontal="center")
            width = max([len(str(col))] + [len(str(v)) for v in export_df[col].head(500)]) + 3
            ws.column_dimensions[get_column_letter(i)].width = min(width, 50)
        ws.freeze_panes = "A2"

        summary = pd.DataFrame(_comparison_rows(before, after), columns=["Metric", "Before", "After"])
        summary.to_excel(writer, sheet_name="Cleaning_Summary", index=False, startrow=0)
        ws2 = writer.sheets["Cleaning_Summary"]
        start = len(summary) + 3
        ws2.cell(row=start, column=1, value="Audit Log")
        ws2.cell(row=start, column=1).font = Font(bold=True, size=12)
        for i, entry in enumerate(log or ["No cleaning steps applied"], start=1):
            ws2.cell(row=start + i, column=1, value=f"{i}. {entry}")
        for i in range(1, 4):
            cell = ws2.cell(row=1, column=i)
            cell.font, cell.fill = header_font, header_fill
        ws2.column_dimensions["A"].width = 60
        ws2.column_dimensions["B"].width = 16
        ws2.column_dimensions["C"].width = 16
    return buf.getvalue()


_CSS = """
body{font-family:Segoe UI,Tahoma,Arial,sans-serif;background:#F8FAFC;color:#0F172A;margin:0}
.wrap{max-width:1100px;margin:auto;padding:24px}
header{background:linear-gradient(135deg,#0F172A,#312E81);color:#fff;padding:28px;border-radius:16px}
h1{margin:0}h2{margin-top:32px;border-bottom:2px solid #E2E8F0;padding-bottom:6px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:14px;margin-top:16px}
.card{background:#fff;border:1px solid #E2E8F0;border-radius:12px;padding:14px;box-shadow:0 1px 3px rgba(0,0,0,.06)}
.card .l{color:#64748B;font-size:.8rem}.card .v{font-size:1.5rem;font-weight:700}
.up{color:#10B981}table{border-collapse:collapse;width:100%;background:#fff;font-size:.85rem}
th{background:#4F46E5;color:#fff;text-align:left}th,td{padding:6px 10px;border-bottom:1px solid #E2E8F0}
li{margin:4px 0}.chart{background:#fff;border:1px solid #E2E8F0;border-radius:12px;padding:8px;margin:12px 0}
.table-scroll{overflow-x:auto}
"""


def _table_html(df: pd.DataFrame) -> str:
    return df.to_html(index=False, border=0, escape=True) if not df.empty else "<p>No numeric columns.</p>"


def build_html_report(
    df: pd.DataFrame, before: dict[str, Any], after: dict[str, Any], log: list[str], title: str = "Executive Data Report"
) -> bytes:
    """Self-contained responsive HTML report with embedded Plotly charts (CDN)."""
    kinds = analyzer.classify_columns(df)
    figs = [analyzer.histogram_with_box(df, c) for c in kinds["numeric"][:3]]
    figs += [analyzer.category_bar(df, c) for c in analyzer.chartable_categoricals(df)[:2]]
    figs.append(analyzer.correlation_heatmap(df))
    figs = [f for f in figs if f is not None]
    chart_html = "".join(
        f'<div class="chart">{pio.to_html(f, full_html=False, include_plotlyjs="cdn" if i == 0 else False)}</div>'
        for i, f in enumerate(figs)
    )
    gain = after["health_score"] - before["health_score"]
    cards = "".join(
        f'<div class="card"><div class="l">{html.escape(k)}</div><div class="v">{v}</div></div>'
        for k, v in [
            ("Rows", f"{after['rows']:,}"),
            ("Columns", after["columns"]),
            ("Health Score Before", f"{before['health_score']}%"),
            ("Health Score After", f"{after['health_score']}%"),
            ("Improvement", f"<span class='up'>{gain:+.1f} pts</span>"),
            ("Missing Cells", f"{before['missing_cells']:,} → {after['missing_cells']:,}"),
            ("Duplicates", f"{before['duplicate_rows']:,} → {after['duplicate_rows']:,}"),
        ]
    )
    log_html = "".join(f"<li>{html.escape(x)}</li>" for x in (log or ["No cleaning steps applied"]))
    insights = "".join(f"<li>{html.escape(x)}</li>" for x in analyzer.generate_insights(df))
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{html.escape(title)}</title>
<style>{_CSS}</style></head><body><div class="wrap">
<header><h1>{html.escape(title)}</h1><p>Generated {datetime.now():%Y-%m-%d %H:%M} by Smart Auto-EDA &amp; Cleaner</p></header>
<h2>Dataset Overview &amp; Health</h2><div class="grid">{cards}</div>
<h2>Key Insights</h2><ul>{insights}</ul>
<h2>Cleaning Audit Log</h2><ol>{log_html}</ol>
<h2>Summary Statistics</h2><div class="table-scroll">{_table_html(analyzer.summary_statistics(df))}</div>
<h2>Visual Analysis</h2>{chart_html or '<p>Not enough data for charts.</p>'}
</div></body></html>"""
    return doc.encode("utf-8")
