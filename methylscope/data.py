"""Data access layer: real TCGA data if present (data/tcga), otherwise synthetic demo data (data/demo).

Layout:  <data_dir>/annotation.parquet            cpg, chrom, pos, genes, promoter, cgi   (shared by all cancers)
         <data_dir>/<PROJECT>/beta.parquet        cpg + one column per sample (beta values)
         <data_dir>/<PROJECT>/samples.parquet     sample_id, patient, group (Tumor/Normal), project, sample_type
         <data_dir>/<PROJECT>/clinical.parquet    patient, time_days, event   (optional, for survival)
"""
import os
from pathlib import Path

import duckdb
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
REAL_DIR = Path(os.environ.get("METHYLSCOPE_DATA", ROOT / "data" / "tcga"))
DEMO_DIR = ROOT / "data" / "demo"

CANCER_NAMES = {
    "ACC": "Adrenocortical carcinoma", "BLCA": "Bladder urothelial carcinoma", "BRCA": "Breast invasive carcinoma",
    "CESC": "Cervical carcinoma", "CHOL": "Cholangiocarcinoma", "COAD": "Colon adenocarcinoma",
    "DLBC": "Diffuse large B-cell lymphoma", "ESCA": "Esophageal carcinoma", "GBM": "Glioblastoma",
    "HNSC": "Head and neck squamous cell carcinoma", "KICH": "Kidney chromophobe", "KIRC": "Kidney clear cell carcinoma",
    "KIRP": "Kidney papillary cell carcinoma", "LAML": "Acute myeloid leukemia", "LGG": "Lower grade glioma",
    "LIHC": "Liver hepatocellular carcinoma", "LUAD": "Lung adenocarcinoma", "LUSC": "Lung squamous cell carcinoma",
    "MESO": "Mesothelioma", "OV": "Ovarian serous cystadenocarcinoma", "PAAD": "Pancreatic adenocarcinoma",
    "PCPG": "Pheochromocytoma and paraganglioma", "PRAD": "Prostate adenocarcinoma", "READ": "Rectum adenocarcinoma",
    "SARC": "Sarcoma", "SKCM": "Skin cutaneous melanoma", "STAD": "Stomach adenocarcinoma",
    "TGCT": "Testicular germ cell tumors", "THCA": "Thyroid carcinoma", "THYM": "Thymoma",
    "UCEC": "Uterine corpus endometrial carcinoma", "UCS": "Uterine carcinosarcoma", "UVM": "Uveal melanoma",
}


def _has_data(d: Path) -> bool:
    return (d / "annotation.parquet").exists() and d.exists() and any(
        (p / "beta.parquet").exists() for p in d.iterdir() if p.is_dir())


def data_dir() -> Path:
    return REAL_DIR if _has_data(REAL_DIR) else DEMO_DIR


def is_demo() -> bool:
    return data_dir() == DEMO_DIR


def has_any_data() -> bool:
    return _has_data(data_dir())


def label(code: str) -> str:
    return f"{code} – {CANCER_NAMES.get(code, code)}"


@st.cache_data(show_spinner=False)
def projects() -> list:
    d = data_dir()
    return sorted(p.name for p in d.iterdir() if (p / "beta.parquet").exists())


@st.cache_data(show_spinner=False)
def load_annotation() -> pd.DataFrame:
    return pd.read_parquet(data_dir() / "annotation.parquet")


@st.cache_data(show_spinner=False)
def gene_map() -> pd.DataFrame:
    """One row per (cpg, gene); CpGs annotated to several genes appear several times."""
    ann = load_annotation()[["cpg", "genes", "promoter"]].copy()
    ann["gene"] = ann["genes"].str.split(";")
    gm = ann.explode("gene")
    gm["gene"] = gm["gene"].fillna("").str.strip().str.upper()
    gm = gm[gm["gene"] != ""].drop_duplicates(["cpg", "gene"])
    return gm[["cpg", "gene", "promoter"]].reset_index(drop=True)


def genes_available(promoter_only: bool) -> set:
    gm = gene_map()
    return set(gm.loc[gm["promoter"], "gene"] if promoter_only else gm["gene"])


@st.cache_data(show_spinner=False)
def load_samples(project: str) -> pd.DataFrame:
    return pd.read_parquet(data_dir() / project / "samples.parquet").set_index("sample_id")


@st.cache_data(show_spinner=False)
def load_clinical(project: str):
    path = data_dir() / project / "clinical.parquet"
    return pd.read_parquet(path) if path.exists() else None


def find_cpgs(query: str, promoter_only: bool) -> pd.DataFrame:
    """CpGs for a gene symbol or a CpG id (e.g. cg00000001), sorted by position."""
    ann = load_annotation()
    q = query.strip()
    if not q:
        return ann.iloc[0:0]
    if q.lower().startswith("cg"):
        return ann[ann["cpg"] == q.lower()]
    gm = gene_map()
    sel = gm[gm["gene"] == q.upper()]
    if promoter_only:
        sel = sel[sel["promoter"]]
    return ann[ann["cpg"].isin(sel["cpg"])].sort_values("pos")


@st.cache_data(show_spinner=False, max_entries=64)
def get_betas(project: str, cpgs: tuple) -> pd.DataFrame:
    """CpG x sample matrix of beta values for one cancer type."""
    path = str(data_dir() / project / "beta.parquet")
    con = duckdb.connect()
    df = con.execute("SELECT * FROM read_parquet(?) WHERE cpg IN (SELECT unnest(?))", [path, list(cpgs)]).df()
    return df.set_index("cpg")


@st.cache_data(show_spinner=False, max_entries=64)
def gene_matrix(project: str, genes: tuple, promoter_only: bool) -> pd.DataFrame:
    """Gene x sample matrix: mean beta over each gene's (promoter) CpGs."""
    gm = gene_map()
    gm = gm[gm["gene"].isin(genes)]
    if promoter_only:
        gm = gm[gm["promoter"]]
    if gm.empty:
        return pd.DataFrame()
    betas = get_betas(project, tuple(sorted(gm["cpg"].unique())))
    b = betas.reindex(gm["cpg"].values)
    b.index = gm["gene"].values
    return b.groupby(level=0).mean()


def query_scores(project: str, query: str, promoter_only: bool):
    """Per-sample mean beta for a gene (over its CpGs) or a single CpG; None if not measured."""
    hits = find_cpgs(query, promoter_only)
    if hits.empty:
        return None
    betas = get_betas(project, tuple(hits["cpg"]))
    return None if betas.empty else betas.mean(axis=0)
