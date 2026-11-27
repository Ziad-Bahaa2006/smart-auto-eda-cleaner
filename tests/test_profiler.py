import numpy as np
import pandas as pd

from src.profiler import count_outliers, is_date_text, is_numeric_text, parse_numeric_strings, profile_dataframe
from src.sample_data import generate_dirty_dataset


def test_parse_numeric_strings():
    s = pd.Series(["$1,250.50", " 450 ", "12%", "300 EGP", "abc"])
    out = parse_numeric_strings(s)
    assert out.iloc[0] == 1250.5 and out.iloc[1] == 450 and out.iloc[2] == 12 and out.iloc[3] == 300
    assert np.isnan(out.iloc[4])


def test_detection():
    assert is_numeric_text(pd.Series(["$1", "2", "3.5", "4"]))
    assert not is_numeric_text(pd.Series(["ORD-1", "ORD-2", "x"]))
    assert is_date_text(pd.Series(["2025-01-15", "15/01/2025", "20/02/2025"]))
    assert not is_date_text(pd.Series(["Cairo", "Giza"]))


def test_outliers():
    assert count_outliers(pd.Series([1, 2, 3, 2, 3, 2, 1000])) == 1


def test_profile_sample():
    p = profile_dataframe(generate_dirty_dataset())
    assert p["rows"] == 500 and p["duplicate_rows"] >= 25
    assert 0 <= p["health_score"] < 80
    issues = " ".join(p["column_table"]["Issues"])
    assert "Numeric stored as text" in issues and "Date stored as text" in issues


def test_profile_edge_cases():
    assert profile_dataframe(pd.DataFrame())["health_score"] == 0.0
    tiny = pd.DataFrame({"a": [1, 2], "b": [None, None]})
    p = profile_dataframe(tiny)
    assert "100% missing" in p["column_table"].loc[1, "Issues"]
    clean = pd.DataFrame({"a": range(20), "b": list("abcde") * 4})
    assert profile_dataframe(clean)["health_score"] == 100.0
