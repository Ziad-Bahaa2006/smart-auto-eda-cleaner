"""Generates a realistic, intentionally dirty e-commerce sales dataset."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_PATH = ROOT / "data" / "sample_dirty.csv"

CITIES = ["Cairo", "Alexandria", "Giza", "Riyadh", "Dubai", "القاهرة", "الإسكندرية"]
CATEGORIES = ["Electronics", "Fashion", "Home & Kitchen", "Beauty", "Sports", "Books"]
PAYMENTS = ["Credit Card", "Cash on Delivery", "Wallet", "Bank Transfer"]
STATUSES = ["Delivered", "Shipped", "Returned", "Cancelled"]
CUSTOMERS = ["أحمد علي", "محمد حسن", "سارة إبراهيم", "John Smith", "Mona Adel", "Omar Khaled", "ليلى محمود"]


def _messy_case(value: str, rng: np.random.Generator) -> str:
    """Randomly apply casing/whitespace noise to a string."""
    r = rng.random()
    if r < 0.2:
        return f" {value.lower()} "
    if r < 0.35:
        return value.upper()
    if r < 0.45:
        return f"{value} "
    return value


def generate_dirty_dataset(n_rows: int = 500, seed: int = 42) -> pd.DataFrame:
    """Create a dirty e-commerce DataFrame with missing values, duplicates,
    mixed date formats, currency strings, inconsistent text and outliers."""
    rng = np.random.default_rng(seed)
    n_base = n_rows - 25
    dates = pd.to_datetime("2025-01-01") + pd.to_timedelta(rng.integers(0, 330, n_base), unit="D")
    # Mixed date formats
    date_strs = [
        d.strftime("%Y-%m-%d") if rng.random() < 0.5 else d.strftime("%d/%m/%Y") for d in dates
    ]
    qty = rng.integers(1, 8, n_base).astype(float)
    price = np.round(rng.gamma(4, 60, n_base) + 10, 2)
    discount = np.round(rng.choice([0, 5, 10, 15, 20], n_base), 1)
    revenue = np.round(qty * price * (1 - discount / 100), 2)

    # Outliers
    out_idx = rng.choice(n_base, 8, replace=False)
    price[out_idx[:3]] = -np.abs(price[out_idx[:3]])
    price[out_idx[3:]] = price[out_idx[3:]] * 40
    qty[out_idx[5:]] = 500

    df = pd.DataFrame(
        {
            "order_id": [f"ORD-{1000 + i}" for i in range(n_base)],
            "order_date": date_strs,
            "customer_name": rng.choice(CUSTOMERS, n_base),
            "city": [_messy_case(c, rng) for c in rng.choice(CITIES, n_base)],
            "category": [_messy_case(c, rng) for c in rng.choice(CATEGORIES, n_base)],
            "payment_method": rng.choice(PAYMENTS, n_base),
            "order_status": rng.choice(STATUSES, n_base, p=[0.7, 0.1, 0.1, 0.1]),
            "quantity": qty,
            "unit_price": price,
            "discount_pct": discount,
            "revenue": revenue,
        }
    )

    # Currency / numeric strings
    def money_fmt(v: float) -> str:
        r = rng.random()
        if r < 0.4:
            return f"${v:,.2f}"
        if r < 0.55:
            return f" {v:.0f} "
        if r < 0.7:
            return f"{v:,.2f} EGP"
        return f"{v:.2f}"

    df["revenue"] = [money_fmt(v) for v in df["revenue"]]
    df["discount_pct"] = [f"{v:g}%" if rng.random() < 0.6 else f"{v:g}" for v in df["discount_pct"]]

    # ~8% missing values
    for col in ["customer_name", "city", "category", "quantity", "unit_price", "payment_method"]:
        mask = rng.random(n_base) < 0.08
        df.loc[mask, col] = np.nan

    # Exact duplicates
    dupes = df.sample(25, random_state=seed)
    df = pd.concat([df, dupes], ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


def save_sample(path: Path = SAMPLE_PATH) -> Path:
    """Write the dirty dataset to CSV using utf-8-sig for Arabic support."""
    path.parent.mkdir(parents=True, exist_ok=True)
    generate_dirty_dataset().to_csv(path, index=False, encoding="utf-8-sig")
    return path


ENCODINGS = ("utf-8", "utf-8-sig", "cp1256", "latin1")
MAX_UPLOAD_MB = 50


def read_tabular(data: bytes, filename: str) -> tuple[pd.DataFrame, str]:
    """Read CSV/XLSX/XLS bytes into a DataFrame; returns (df, encoding or 'excel')."""
    if len(data) > MAX_UPLOAD_MB * 1024**2:
        raise ValueError(f"File exceeds the {MAX_UPLOAD_MB} MB limit.")
    name = filename.lower()
    if name.endswith((".xlsx", ".xls")):
        engine = "openpyxl" if name.endswith(".xlsx") else None
        try:
            df = pd.read_excel(io.BytesIO(data), engine=engine)
        except ImportError as exc:  # .xls needs xlrd
            raise ValueError("Legacy .xls files need the 'xlrd' package; please save as .xlsx.") from exc
        used = "excel"
    elif name.endswith(".csv"):
        df, used, last_err = None, "", None
        for enc in ENCODINGS:
            try:
                df = pd.read_csv(io.BytesIO(data), encoding=enc, sep=None, engine="python")
                used = enc
                break
            except (UnicodeDecodeError, UnicodeError) as exc:
                last_err = exc
        if df is None:
            raise ValueError(f"Could not decode CSV: {last_err}")
    else:
        raise ValueError("Unsupported file type. Please upload .csv, .xlsx or .xls.")
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    return df, used


if __name__ == "__main__":
    print(f"Saved {save_sample()}")
