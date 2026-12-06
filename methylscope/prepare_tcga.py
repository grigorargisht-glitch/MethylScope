"""Download open-access TCGA 450K methylation (+ survival) from the GDC and build the app's Parquet files.

Examples (run on your own machine; needs internet):
    python prepare_tcga.py --projects LUAD LUSC          # a few cancer types (recommended to start)
    python prepare_tcga.py --projects all                # all 33 types: tens of GB download, many hours
Output: data/tcga/annotation.parquet and data/tcga/<PROJECT>/{beta,samples,clinical}.parquet  (hg38)
Already-built projects are skipped unless --force. RAM needed: roughly 1-2 GB per ~500 samples.
"""
import argparse
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

GDC = "https://api.gdc.cancer.gov"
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
                  "fields": "file_id,cases.samples.submitter_id,cases.samples.sample_type"}
        data = requests.get(f"{GDC}/files", params=params, timeout=120).json()["data"]
        hits += data["hits"]
        offset += 1000
        if offset >= data["pagination"]["total"]:
            break
    rows = []
    for h in hits:
        s = h["cases"][0]["samples"][0]
        if s["sample_type"] in SAMPLE_TYPES:
            rows.append(dict(file_id=h["file_id"], sample_id=s["submitter_id"], patient=s["submitter_id"][:12],
                             group=SAMPLE_TYPES[s["sample_type"]], project=project, sample_type=s["sample_type"]))
    return pd.DataFrame(rows).drop_duplicates("sample_id").reset_index(drop=True)


def fetch(file_id, usecols=None, tries=4):
    for t in range(tries):
        try:
            r = requests.get(f"{GDC}/data/{file_id}", timeout=300)
            r.raise_for_status()
            return pd.read_csv(io.BytesIO(r.content), sep="\t", usecols=usecols)
        except Exception:
            time.sleep(2 * (t + 1))
    raise RuntimeError(f"Failed to download {file_id}")


def build_annotation(df):
    cols = {c.lower(): c for c in df.columns}
    tss = df[cols["position_to_tss"]].astype(str)

    def promoter(s):
        vals = [x for x in s.split(";") if x not in ("", "nan", "NA")]
        return any(-1500 <= float(x) <= 500 for x in vals)

    ann = pd.DataFrame({
        "cpg": df[df.columns[0]].str.lower(), "chrom": df[cols["chromosome"]], "pos": df[cols["start"]],
        "genes": df[cols["gene_symbol"]].fillna("").astype(str).replace({".": ""}), "promoter": tss.map(promoter),
        "cgi": df[cols["cgi_coordinate"]].fillna("OpenSea") if "cgi_coordinate" in cols else "NA"})
    return ann[ann["genes"] != ""].sort_values("cpg").reset_index(drop=True)  # gene-annotated CpGs only


def fetch_clinical(project):
    filters = {"op": "=", "content": {"field": "project.project_id", "value": f"TCGA-{project}"}}
    params = {"filters": json.dumps(filters), "size": 3000,
              "fields": "submitter_id,demographic.vital_status,demographic.days_to_death,diagnoses.days_to_last_follow_up"}
    rows = []
    for h in requests.get(f"{GDC}/cases", params=params, timeout=120).json()["data"]["hits"]:
        dem, dx = h.get("demographic") or {}, h.get("diagnoses") or []
        fu = [d["days_to_last_follow_up"] for d in dx if d.get("days_to_last_follow_up") is not None]
        dead = str(dem.get("vital_status", "")).lower() == "dead"
        t = dem.get("days_to_death") if dead else (max(fu) if fu else None)
        if t is not None:
            rows.append(dict(patient=h["submitter_id"], time_days=float(t), event=int(dead)))
    return pd.DataFrame(rows)


def build_project(project, out, annotation, beta_idx):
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

    cols = []
    with ThreadPoolExecutor(8) as ex:  # batches keep memory bounded
        for i in range(0, len(meta), 32):
            cols += list(ex.map(one, meta["file_id"].iloc[i:i + 32]))
            print(f"  {min(i + 32, len(meta))}/{len(meta)}", end="\r")
    wide = pd.DataFrame(np.column_stack(cols), columns=meta["sample_id"])
    wide.insert(0, "cpg", cpgs)
    d = out / project
    d.mkdir(parents=True, exist_ok=True)
    wide.to_parquet(d / "beta.parquet", index=False, row_group_size=20000)  # sorted by cpg -> fast lookups
    meta.drop(columns="file_id").to_parquet(d / "samples.parquet", index=False)
    clin = fetch_clinical(project)
    if len(clin):
        clin.to_parquet(d / "clinical.parquet", index=False)
    print(f"{project}: done")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--projects", nargs="+", default=["LUAD", "LUSC"], help="TCGA codes (e.g. BRCA COAD) or 'all'")
    ap.add_argument("--out", default=str(Path(__file__).parent / "data" / "tcga"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    projects = ALL if a.projects == ["all"] else [p.upper().replace("TCGA-", "") for p in a.projects]
    todo = [p for p in projects if a.force or not (out / p / "beta.parquet").exists()]
    if not todo:
        print("Nothing to do.")
        return
    first = list_files(todo[0])
    probe = fetch(first["file_id"].iloc[0])  # full file: header + annotation
    beta_idx = next(i for i, c in enumerate(probe.columns) if c.lower().startswith("beta"))
    ann_path = out / "annotation.parquet"
    if ann_path.exists():
        annotation = pd.read_parquet(ann_path)
    else:
        annotation = build_annotation(probe)
        annotation.to_parquet(ann_path, index=False)
    for p in todo:
        try:
            build_project(p, out, annotation, beta_idx)
        except Exception as e:
            print(f"{p}: FAILED ({e})")


if __name__ == "__main__":
    main()
