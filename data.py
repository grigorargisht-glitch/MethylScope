"""Data access layer: real TCGA data (data/tcga). Synthetic demo data (data/demo) is used only with METHYLSCOPE_DEMO=1.

Layout:  <data_dir>/annotation.parquet            cpg, chrom, pos, genes, promoter, cgi   (shared by all cancers)
         <data_dir>/<PROJECT>/beta.parquet        cpg + one column per sample (beta values)
         <data_dir>/<PROJECT>/samples.parquet     sample_id, patient, group (Tumor/Normal), project, sample_type
"""
import os
import re
from pathlib import Path

import duckdb
import pandas as pd
import streamlit as st

import validation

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
    """Real data, always - unless demo mode is explicitly requested (METHYLSCOPE_DEMO=1, development only).
    The app never falls back silently to synthetic data."""
    return DEMO_DIR if os.environ.get("METHYLSCOPE_DEMO") == "1" else REAL_DIR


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
    """One row per (cpg, gene). 'promoter' is decided per gene: a CpG can be in the promoter of one gene
    and in the body of another (uses annotation column promoter_genes)."""
    ann = load_annotation()
    pg = ann["promoter_genes"] if "promoter_genes" in ann else ann["genes"].where(ann["promoter"], "")
    gm = pd.DataFrame({"cpg": ann["cpg"], "gene": ann["genes"].str.split(";"),
                       "pg": pg.fillna("").str.upper().str.split(";").map(set)}).explode("gene")
    gm["gene"] = gm["gene"].fillna("").str.strip().str.upper()
    gm = gm[gm["gene"] != ""].drop_duplicates(["cpg", "gene"])
    gm["promoter"] = [g in s for g, s in zip(gm["gene"], gm["pg"])]
    return gm[["cpg", "gene", "promoter"]].reset_index(drop=True)


def genes_available(promoter_only: bool) -> set:
    gm = gene_map()
    return set(gm.loc[gm["promoter"], "gene"] if promoter_only else gm["gene"])


@st.cache_data(show_spinner=False)
def load_samples(project: str) -> pd.DataFrame:
    return pd.read_parquet(data_dir() / project / "samples.parquet").set_index("sample_id")


def parse_cpgs(query: str):
    """List of CpG ids if the query is one or more probe IDs (e.g. 'cg04026675, cg13601799'), else None."""
    toks = [t for t in re.split(r"[,;\s]+", query.strip().lower()) if t]
    return toks if toks and all(re.fullmatch(r"cg\d+", t) for t in toks) else None


def find_cpgs(query: str, promoter_only: bool) -> pd.DataFrame:
    """CpGs for a gene symbol or one or more CpG ids (e.g. cg00000001, cg00000002), sorted by position."""
    ann = load_annotation()
    q = query.strip()
    if not q:
        return ann.iloc[0:0]
    ids = parse_cpgs(q)
    if ids:
        return ann[ann["cpg"].isin(ids)].sort_values("pos")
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


def cancer_status(project: str) -> str:
    """'full' | 'tumor_only' | 'none' (see validation.py). Demo data is treated as full."""
    return "full" if is_demo() else validation.status(project)


def visible_projects() -> list:
    """Cancer types shown in the app: only those externally validated (everything in demo mode).
    Set METHYLSCOPE_SHOW_UNVALIDATED=1 to show all (development only; the app then warns)."""
    allp = projects()
    if is_demo() or os.environ.get("METHYLSCOPE_SHOW_UNVALIDATED") == "1":
        return allp
    return [p for p in allp if validation.status(p) != "none"]


def analysis_samples(project: str) -> pd.DataFrame:
    """Samples used in the app. If only tumor levels are validated for this cancer, normals are removed so that
    no unvalidated tumor-vs-normal result can appear."""
    s = load_samples(project)
    return s[s["group"] == "Tumor"] if cancer_status(project) == "tumor_only" else s


# ---------------------------------------------------------------- user sequences (Sequence page)
EXAMPLE_FASTA = ROOT / "examples" / "CDKN2A_region_hg38.fa"


def has_probe_context() -> bool:
    return (data_dir() / "probe_context.parquet").exists()


@st.cache_resource(show_spinner="Loading the 450K probe index (first use only)…")
def probe_lookup():
    """(probes, index) for recognising array CpGs in a sequence; built by prepare_sequence.py. None if missing."""
    import sequence as sq
    path = data_dir() / "probe_context.parquet"
    if not path.exists():
        return None
    probes = pd.read_parquet(path, columns=["cpg", "context", "in_data"])
    return probes, sq.probe_index(probes)


def sequence_model():
    """Calibration and test results of the methylation prediction (validation/sequence_model.json), or None."""
    import json
    p = validation.path().parent / "sequence_model.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
