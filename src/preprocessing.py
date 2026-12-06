"""Robust cleaning + feature engineering (handles Bengali text/digits, free-form survey entries)."""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

_BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_NON_ASCII_PAREN = re.compile(r"\([^)]*[^\x00-\x7F][^)]*\)")
_NON_ASCII = re.compile(r"[^\x00-\x7F]+")


def load_raw(path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _col(df, name):
    return df[name] if name in df.columns else pd.Series(np.nan, index=df.index, dtype="object")


def clean_label(x):
    """'Improved slightly(সামান্য উন্নতি হয়েছে)' -> 'Improved slightly'."""
    if pd.isna(x):
        return np.nan
    s = _NON_ASCII_PAREN.sub("", str(x))
    s = _NON_ASCII.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip(" ,;")
    return s if s else np.nan


def _clean_cat(x):
    s = clean_label(x)
    return s.title() if isinstance(s, str) else "Unknown"


def clean_age(x):
    if pd.isna(x):
        return np.nan
    m = re.search(r"\d+(\.\d+)?", str(x).translate(_BN_DIGITS))
    if not m:
        return np.nan
    v = float(m.group())
    return v if 4 <= v <= 80 else np.nan


def map_education(x):
    if pd.isna(x):
        return np.nan
    s = str(x).lower()
    if "pre" in s and "school" in s:
        return 0.0
    if "primary" in s:
        return 1.0
    if "higher secondary" in s or "hsc" in s or "college" in s:
        return 3.0
    if "secondary" in s:
        return 2.0
    if any(k in s for k in ("university", "graduate", "bachelor", "master", "honours", "phd")):
        return 4.0
    return np.nan


def map_duration(x):
    """Platform usage duration -> approximate months (interval midpoints)."""
    if pd.isna(x):
        return np.nan
    s = str(x).lower()
    has3, has6 = ("three" in s or "3" in s), ("six" in s or "6" in s)
    has12 = ("twelve" in s or "12" in s or "one year" in s)
    if "less than" in s and has3:
        return 1.5
    if has3 and has6:
        return 4.5
    if has6 and has12:
        return 9.0
    if "more than" in s or "year" in s:
        return 18.0
    return np.nan


def map_hours(x):
    if pd.isna(x):
        return np.nan
    s = str(x).lower()
    if "less than" in s:
        return 1.0
    if "more than" in s:
        return 12.0
    nums = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", s)]
    if len(nums) >= 2:
        return float(np.mean(nums[:2]))
    return nums[0] if nums else np.nan


def map_performance(x):
    """-2 (declined significantly) ... +2 (improved significantly)."""
    if pd.isna(x):
        return np.nan
    s = str(clean_label(x)).lower()
    if "improv" in s:
        sign = 1
    elif any(k in s for k in ("declin", "decreas", "wors", "drop")):
        sign = -1
    elif any(k in s for k in ("no change", "same", "unchanged", "not changed")):
        return 0.0
    else:
        return np.nan
    mag = 2 if any(k in s for k in ("significant", "greatly", "a lot", "much")) else 1
    return float(sign * mag)


_ISSUE_MAP = {"issue_internet": ("internet", "network", "wifi", "connect"),
              "issue_app": ("app",), "issue_zoom": ("zoom", "meet"),
              "issue_website": ("website", "web", "site")}
_NONE_TOKENS = {"", "none", "no", "no issue", "no issues", "nothing", "n/a", "na", "nan"}


def parse_issues(series: pd.Series) -> pd.DataFrame:
    out = pd.DataFrame(0.0, index=series.index, columns=list(_ISSUE_MAP) + ["n_issues"])
    tokens = series.fillna("").astype(str).str.lower().str.split(r"[,;/|]+", regex=True)
    for idx, toks in tokens.items():
        toks = [t.strip() for t in toks if t.strip() not in _NONE_TOKENS]
        out.at[idx, "n_issues"] = len(toks)
        for col, keys in _ISSUE_MAP.items():
            if any(any(k in t for k in keys) for t in toks):
                out.at[idx, col] = 1.0
    out.loc[series.isna(), :] = np.nan
    return out


def engineer(raw: pd.DataFrame, text_cols=None) -> pd.DataFrame:
    text_cols = C.TEXT_COLS if text_cols is None else list(text_cols)
    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.replace(r"^\s*$", np.nan, regex=True)
    df = df.drop(columns=[c for c in C.EMPTY_COLS if c in df.columns])

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", format="mixed")

    for c in C.LIKERT_COLS:
        v = pd.to_numeric(_col(df, c).astype(str).str.translate(_BN_DIGITS).str.strip(), errors="coerce")
        df[c] = v.where(v.between(1, 5))

    df["age"] = _col(df, "age").map(clean_age).astype(float)
    df["education_ord"] = _col(df, "education_level").map(map_education).astype(float)
    df["usage_months"] = _col(df, "platform_usage_duration").map(map_duration).astype(float)
    df["hours_week"] = _col(df, "hours_per_week").map(map_hours).astype(float)
    df["perf_change"] = _col(df, "academic_performance_change").map(map_performance).astype(float)

    issues = parse_issues(_col(df, "issue_type"))
    for c in issues.columns:
        df[c] = issues[c]

    df["engagement_index"] = df[C.ENGAGEMENT_ITEMS].mean(axis=1)
    df["experience_index"] = df[C.EXPERIENCE_ITEMS].mean(axis=1)
    df["tech_burden"] = df[C.TECH_ITEMS].mean(axis=1)

    for c in C.CATEGORICAL_FEATURES:
        df[c] = _col(df, c).map(_clean_cat)

    txt = pd.Series("", index=df.index)
    for c in text_cols:
        txt = txt + " " + _col(df, c).fillna("").astype(str)
    txt = (txt.str.lower()
              .str.replace(r"[^\x00-\x7F]+", " ", regex=True)
              .str.replace(r"[^a-z0-9\s]", " ", regex=True)
              .str.replace(r"\s+", " ", regex=True).str.strip())
    df[C.TEXT_FEATURE] = txt.where(txt.str.len() > 0, "noresponse")

    if C.TARGET in df.columns:
        df[C.TARGET] = pd.to_numeric(df[C.TARGET], errors="coerce")
    return df