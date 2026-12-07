"""Download open-access TCGA 450K methylation (+ survival) from the GDC and build the app's Parquet files.

Examples (run on your own machine; needs internet):
    python prepare_tcga.py --projects LUAD LUSC          # a few cancer types (recommended to start)
    python prepare_tcga.py --projects all                # all 33 types: tens of GB download, many hours
Gene annotation comes from the Zhou lab HM450 hg38 manifest (GENCODE v41), downloaded from GitHub (or give --annotation FILE).
Output: data/tcga/annotation.parquet and data/tcga/<PROJECT>/{beta,samples}.parquet  (hg38)
Already-built projects are skipped unless --force. RAM needed: roughly 1-2 GB per ~500 samples.
"""
import argparse
import gzip
import io
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

GDC = "https://api.gdc.cancer.gov"
MANIFEST_URL = ("https://github.com/zhou-lab/InfiniumAnnotationData/raw/main/Anno/HM450/"
                "HM450.hg38.manifest.gencode.v41.tsv.gz")
PROMOTER_BP = 1500  # promoter-associated = within +-1.5 kb of a transcription start site (Zhou lab definition)
ALL = ["ACC", "BLCA", "BRCA", "CESC", "CHOL", "COAD", "DLBC", "ESCA", "GBM", "HNSC", "KICH", "KIRC", "KIRP", "LAML",
       "LGG", "LIHC", "LUAD", "LUSC", "MESO", "OV", "PAAD", "PCPG", "PRAD", "READ", "SARC", "SKCM", "STAD", "TGCT",
       "THCA", "THYM", "UCEC", "UCS", "UVM"]
SAMPLE_TYPES = {"Primary Tumor": "Tumor", "Primary Blood Derived Cancer - Peripheral Blood": "Tumor",
                "Metastatic": "Tumor", "Solid Tissue Normal": "Normal"}


def list_files(project):
    filters = {"op": "and", "content": [
        {"op": "=", "content": {"field": "cases.project.project_id", "value": f"TCGA-{project}"}},
        {"op": "=", "content": {"field": "data_type", "value": "Methylation Beta Value"}},
        {"op": "=", "content": {"field": "platform", "value": "Illumina Human Methylation 450"}},
        {"op": "=", "content": {"field": "access", "value": "open"}}]}
    hits, offset = [], 0
    while True:
        params = {"filters": json.dumps(filters), "size": 1000, "from": offset,
                  "fields": "file_id,file_name,cases.samples.submitter_id,cases.samples.sample_type"}
        data = requests.get(f"{GDC}/files", params=params, timeout=120).json()["data"]
        hits += data["hits"]
        offset += 1000
        if offset >= data["pagination"]["total"]:
            break
    rows = []
    for h in hits:
        s = h["cases"][0]["samples"][0]
        if s["sample_type"] in SAMPLE_TYPES:
            rows.append(dict(file_id=h["file_id"], file_name=h.get("file_name", ""), sample_id=s["submitter_id"], patient=s["submitter_id"][:12],
                             group=SAMPLE_TYPES[s["sample_type"]], project=project, sample_type=s["sample_type"]))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    sesame = df["file_name"].str.contains("sesame", case=False)
    lift = df["file_name"].str.endswith("gdc_hg38.txt")
    for mask in (sesame, lift):  # use a single processing pipeline per project; never mix them
        if mask.any():
            df = df[mask]
            break
    return df.drop_duplicates("sample_id").reset_index(drop=True)


def fetch_bytes(file_id, tries=8):
    last = None
    for t in range(tries):
        try:
            r = requests.get(f"{GDC}/data/{file_id}", timeout=300)
            r.raise_for_status()
            b = r.content
            return gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b
        except Exception as e:  # connection resets, timeouts, server errors
            last = e
            time.sleep(min(60, 3 * 2 ** t))
    raise RuntimeError(f"Failed to download {file_id}: {last}")


def read_table(raw: bytes, usecols=None):
    """Parse a GDC methylation text file. Handles files with a header row and header-less 2-column files."""
    first = raw[:4000].decode("utf-8", "ignore").splitlines()[0].split("\t") if raw else [""]
    if len(first) >= 2 and re.match(r"^(cg|ch|rs)\d", first[0].strip().lower()):  # first row is data -> no header
        names = ["Composite Element REF", "Beta_value"] + [f"extra{i}" for i in range(len(first) - 2)]
        return pd.read_csv(io.BytesIO(raw), sep="\t", header=None, names=names, usecols=usecols)
    return pd.read_csv(io.BytesIO(raw), sep="\t", usecols=usecols, low_memory=False)


def fetch(file_id, usecols=None):
    return read_table(fetch_bytes(file_id), usecols)


def _near_tss(x):
    try:
        return abs(float(x)) <= PROMOTER_BP
    except ValueError:  # "." / NA
        return False


def promoter_genes(genes: str, dist: str) -> str:
    """Genes for which this CpG is within +-1.5 kb of a TSS. geneNames and distToTSS are parallel
    semicolon lists (one entry per transcript), so a CpG can be promoter for one gene and gene body for another."""
    gl, dl = genes.split(";"), dist.split(";")
    if len(gl) == len(dl):
        hit = [g for g, d in zip(gl, dl) if g and g != "." and _near_tss(d)]
    else:  # lists not parallel: fall back to 'any transcript near a TSS' for all listed genes
        hit = [g for g in gl if g and g != "."] if any(_near_tss(d) for d in dl) else []
    return ";".join(dict.fromkeys(hit))


def annotation_from_manifest(df):
    """Zhou lab manifest (columns CpG_chrm, CpG_beg, probeID, geneNames, distToTSS, ...) -> app annotation."""
    cols = {c.lower(): c for c in df.columns}
    idc = cols.get("probeid") or cols.get("probe_id")
    df = df[df[cols["genenames"]].notna() & (df[cols["genenames"]] != ".")].copy()
    genes = df[cols["genenames"]].astype(str)
    dist = df[cols["disttotss"]].fillna("").astype(str)
    pg = pd.Series([promoter_genes(g, d) for g, d in zip(genes, dist)], index=df.index)
    ann = pd.DataFrame({
        "cpg": df[idc].str.lower(), "chrom": df[cols["cpg_chrm"]].astype(str),
        "pos": pd.to_numeric(df[cols["cpg_beg"]], errors="coerce").fillna(-1).astype("int64"),
        "genes": [";".join(dict.fromkeys(x for x in g.split(";") if x and x != ".")) for g in genes],
        "promoter": (pg != "").values, "promoter_genes": pg.values, "cgi": "NA"})
    return ann[ann["genes"] != ""].sort_values("cpg").reset_index(drop=True)


def load_manifest(path, out):
    path = Path(path) if path else out / "HM450.hg38.manifest.gencode.v41.tsv.gz"
    if not path.exists():
        print("Downloading probe annotation (~36 MB) ...")
        r = requests.get(MANIFEST_URL, timeout=600)
        r.raise_for_status()
        path.write_bytes(r.content)
    raw = path.read_bytes()
    while raw[:2] == b"\x1f\x8b":  # some annotation files are double-compressed
        raw = gzip.decompress(raw)
    return annotation_from_manifest(pd.read_csv(io.BytesIO(raw), sep="\t", low_memory=False))


def build_project(project, out, annotation, beta_idx, threads=4):
    meta = list_files(project)
    if meta.empty:
        print(f"{project}: no 450K files, skipped")
        return
    print(f"{project}: {len(meta)} samples {meta['group'].value_counts().to_dict()}")
    cpgs = annotation["cpg"].values

    def one(fid):
        d = fetch(fid, usecols=[0, beta_idx])
        s = pd.Series(d.iloc[:, 1].values, index=d.iloc[:, 0].str.lower())
        return s[~s.index.duplicated()].reindex(cpgs).astype("float32").values

    def safe(fid):
        try:
            return one(fid)
        except Exception:
            return None  # retried below

    ids = list(meta["file_id"])
    cols = [None] * len(ids)
    with ThreadPoolExecutor(threads) as ex:  # batches keep memory bounded
        for i in range(0, len(ids), 32):
            for k, v in enumerate(ex.map(safe, ids[i:i + 32])):
                cols[i + k] = v
            print(f"  {min(i + 32, len(ids))}/{len(ids)}", end="\r")
    for rnd in range(3):  # retry any failed files one by one (slower, gentler on the connection)
        todo = [i for i, c in enumerate(cols) if c is None]
        if not todo:
            break
        print(f"\n  retrying {len(todo)} failed file(s), round {rnd + 1} ...")
        for i in todo:
            time.sleep(2)
            cols[i] = safe(ids[i])
    failed = [ids[i] for i, c in enumerate(cols) if c is None]
    if failed:
        raise RuntimeError(f"{len(failed)} files could not be downloaded (e.g. {failed[0]}); run the same command again to resume")
    wide = pd.DataFrame(np.column_stack(cols), columns=meta["sample_id"])
    wide.insert(0, "cpg", cpgs)
    d = out / project
    d.mkdir(parents=True, exist_ok=True)
    wide.to_parquet(d / "beta.parquet", index=False, row_group_size=20000)  # sorted by cpg -> fast lookups
    meta.drop(columns="file_id").to_parquet(d / "samples.parquet", index=False)
    print(f"{project}: done")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--projects", nargs="+", default=["LUAD", "LUSC"], help="TCGA codes (e.g. BRCA COAD) or 'all'")
    ap.add_argument("--out", default=str(Path(__file__).parent / "data" / "tcga"))
    ap.add_argument("--annotation", default=None, help="local HM450.hg38.manifest.gencode.v41.tsv.gz (if GitHub is unreachable)")
    ap.add_argument("--threads", type=int, default=4, help="parallel downloads (lower it if your connection keeps resetting)")
    ap.add_argument("--force", action="store_true", help="rebuild even if already built")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    projects = ALL if a.projects == ["all"] else [p.upper().replace("TCGA-", "") for p in a.projects]
    todo = [p for p in projects if a.force or not (out / p / "beta.parquet").exists()]
    if not todo:
        print("Nothing to do.")
        return
    first = list_files(todo[0])
    if first.empty:
        sys.exit(f"No 450K files found for {todo[0]}.")
    raw = fetch_bytes(first["file_id"].iloc[0])
    probe = read_table(raw)
    beta_idx = next((i for i, c in enumerate(c.lower() for c in probe.columns) if c.startswith("beta")), None)
    if beta_idx is None:
        print("\nCould not find a beta-value column. What was received:")
        print("  file name :", first["file_name"].iloc[0], "| bytes:", len(raw), "| columns:", list(probe.columns)[:12])
        print(probe.head(3).to_string()[:600])
        sys.exit("Please send this output to the developer.")
    ann_path = out / "annotation.parquet"
    if ann_path.exists() and not a.force:
        annotation = pd.read_parquet(ann_path)
    else:
        annotation = load_manifest(a.annotation, out)
        annotation.to_parquet(ann_path, index=False)
    overlap = annotation["cpg"].isin(probe.iloc[:, 0].str.lower()).mean()
    print(f"Annotation: {len(annotation):,} gene-annotated CpGs; {overlap:.1%} present in the downloaded beta files")
    if overlap < 0.5:
        sys.exit("Probe IDs in the beta files do not match the 450K annotation (different array type?).")
    for p in todo:
        try:
            build_project(p, out, annotation, beta_idx, a.threads)
        except Exception as e:
            print(f"{p}: FAILED ({e})")


if __name__ == "__main__":
    main()
