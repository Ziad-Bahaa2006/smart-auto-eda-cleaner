import numpy as np
import pandas as pd

from src.cleaner import (
    CleaningConfig,
    auto_clean,
    clean_text_columns,
    fix_numeric_strings,
    handle_missing_values,
    handle_outliers,
    parse_date_columns,
    remove_duplicates,
    run_pipeline,
)
from src.profiler import profile_dataframe
from src.sample_data import generate_dirty_dataset


def test_remove_duplicates():
    df = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})
    out, log = remove_duplicates(df)
    assert len(out) == 2 and "1 duplicate" in log[0]


def test_clean_text():
    df = pd.DataFrame({"city": [" cairo ", "CAIRO", "Cairo", "giza", "GIZA", None]})
    out, _ = clean_text_columns(df)
    assert set(out["city"].dropna()) == {"Cairo", "Giza"}


def test_fix_numeric_and_dates():
    df = pd.DataFrame({"rev": ["$1,000.50", " 20 ", "5 EGP"], "d": ["2025-01-15", "16/01/2025", "17/01/2025"]})
    out, _ = fix_numeric_strings(df)
    assert out["rev"].dtype == float and out["rev"].iloc[0] == 1000.5
    out, _ = parse_date_columns(out)
    assert str(out["d"].dtype).startswith("datetime64")
    assert out["d"].iloc[1] == pd.Timestamp("2025-01-16")


def test_missing_strategies():
    df = pd.DataFrame({"n": [1.0, np.nan, 3.0, 5.0], "c": ["a", "a", None, "b"]})
    out, _ = handle_missing_values(df, "median", "mode")
    assert out["n"].iloc[1] == 3.0 and out["c"].iloc[2] == "a"
    out, _ = handle_missing_values(df, "zero", "unknown")
    assert out["n"].iloc[1] == 0 and out["c"].iloc[2] == "Unknown"
    out, _ = handle_missing_values(df, "drop", "mode")
    assert len(out) == 3


def test_outliers_cap_and_remove():
    df = pd.DataFrame({"v": [1, 2, 3, 2, 3, 2, 1, 1000]})
    capped, _ = handle_outliers(df, "cap")
    assert capped["v"].max() < 1000 and len(capped) == 8
    removed, _ = handle_outliers(df, "remove")
    assert len(removed) == 7


def test_auto_clean_improves_score():
    raw = generate_dirty_dataset()
    before = profile_dataframe(raw)
    cleaned, log = auto_clean(raw)
    after = profile_dataframe(cleaned)
    assert after["health_score"] > before["health_score"] + 20
    assert after["duplicate_rows"] == 0 and after["missing_cells"] == 0
    assert len(log) >= 5
    assert raw.shape[0] == 500  # input not mutated


def test_edge_cases():
    for df in (pd.DataFrame(), pd.DataFrame({"a": [1]}), pd.DataFrame({"a": [None, None], "b": ["x", "y"]})):
        out, log = run_pipeline(df, CleaningConfig())
        assert isinstance(log, list)
