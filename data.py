"""Data access layer. Uses real TCGA data if present, otherwise synthetic demo data."""
import os
from pathlib import Path

import duckdb
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
REAL_DIR = Path(os.environ.get("METHYLSCOPE_DATA", ROOT / "data" / "tcga_lung"))
DEMO_DIR = ROOT / "data" / "demo"


def data_dir() -> Path:
    return REAL_DIR if (REAL_DIR / "beta.parquet").exists() else DEMO_DIR


def is_demo() -> bool:
    return data_dir() == DEMO_DIR


@st.cache_data(show_spinner=False)
def load_annotation() -> pd.DataFrame:
    return pd.read_parquet(data_dir() / "annotation.parquet")


@st.cache_data(show_spinner=False)
def load_samples() -> pd.DataFrame:
    return pd.read_parquet(data_dir() / "samples.parquet").set_index("sample_id")


def find_cpgs(query: str, promoter_only: bool) -> pd.DataFrame:
    """Find CpGs by gene symbol (exact) or CpG id (e.g. cg00000001)."""
    ann = load_annotation()
    q = query.strip()
    if not q:
        return ann.iloc[0:0]
    if q.lower().startswith("cg"):
        hits = ann[ann["cpg"] == q.lower()]
    else:
        hits = ann[ann["genes"].str.contains(rf"(?:^|;){q}(?:;|$)", case=False, regex=True, na=False)]
    if promoter_only:
        hits = hits[hits["promoter"]]
    return hits.sort_values("pos")


@st.cache_data(show_spinner=False)
def get_betas(cpgs: tuple) -> pd.DataFrame:
    """Return a CpG x sample matrix of beta values."""
    path = str(data_dir() / "beta.parquet")
    con = duckdb.connect()
    df = con.execute(
        "SELECT * FROM read_parquet(?) WHERE cpg IN (SELECT unnest(?))", [path, list(cpgs)]
    ).df()
    return df.set_index("cpg")
