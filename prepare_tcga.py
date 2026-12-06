"""Download open-access TCGA-LUAD / TCGA-LUSC 450K methylation from the GDC and build the app's Parquet files.

Run on your own machine (needs internet; ~1-3 GB RAM, ~1 GB download):
    python prepare_tcga.py
Output: data/tcga_lung/{annotation,samples,beta}.parquet   (genome build hg38, GDC harmonized data)
"""
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

GDC = "https://api.gdc.cancer.gov"
OUT = Path(__file__).parent / "data" / "tcga_lung"
KEEP = {"Primary Tumor": "Tumor", "Solid Tissue Normal": "Normal"}


def list_files():
    filters = {"op": "and", "content": [
        {"op": "in", "content": {"field": "cases.project.project_id", "value": ["TCGA-LUAD", "TCGA-LUSC"]}},
        {"op": "=", "content": {"field": "data_type", "value": "Methylation Beta Value"}},
        {"op": "=", "content": {"field": "platform", "value": "Illumina Human Methylation 450"}},
        {"op": "=", "content": {"field": "access", "value": "open"}},
    ]}
    params = {"filters": json.dumps(filters), "size": 2000,
              "fields": "file_id,cases.project.project_id,cases.samples.submitter_id,cases.samples.sample_type"}
    hits = requests.get(f"{GDC}/files", params=params, timeout=120).json()["data"]["hits"]
    rows = []
    for h in hits:
        case = h["cases"][0]
        s = case["samples"][0]
        if s["sample_type"] in KEEP:
            rows.append(dict(file_id=h["file_id"], sample_id=s["submitter_id"],
                             group=KEEP[s["sample_type"]], project=case["project"]["project_id"].split("-")[1]))
    return pd.DataFrame(rows).drop_duplicates("sample_id")


def fetch(file_id, tries=4):
    for t in range(tries):
        try:
            r = requests.get(f"{GDC}/data/{file_id}", timeout=300)
            r.raise_for_status()
            return pd.read_csv(io.BytesIO(r.content), sep="\t")
        except Exception:
            time.sleep(2 * (t + 1))
    raise RuntimeError(f"Failed to download {file_id}")


def build_annotation(df):
    cols = {c.lower(): c for c in df.columns}
    cpg = df[df.columns[0]].str.lower()
    tss = df[cols["position_to_tss"]].astype(str)

    def promoter(s):
        return any(-1500 <= float(x) <= 500 for x in s.split(";") if x not in ("", "nan", "NA"))

    return pd.DataFrame({
        "cpg": cpg, "chrom": df[cols["chromosome"]], "pos": df[cols["start"]],
        "genes": df[cols["gene_symbol"]].fillna("").astype(str),
        "promoter": tss.map(promoter),
        "cgi": df[cols["cgi_coordinate"]].fillna("OpenSea") if "cgi_coordinate" in cols else "NA",
    })


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = list_files()
    print(f"{len(meta)} samples: {meta.group.value_counts().to_dict()}")
    with ThreadPoolExecutor(8) as ex:
        frames = list(ex.map(fetch, meta["file_id"]))
    beta_col = next(c for c in frames[0].columns if c.lower().startswith("beta"))
    annotation = build_annotation(frames[0])
    annotation = annotation[annotation["genes"] != ""].reset_index(drop=True)  # keep gene-annotated CpGs
    keep = set(annotation["cpg"])
    series = {}
    for sid, f in zip(meta["sample_id"], frames):
        f = f.set_index(f[f.columns[0]].str.lower())
        series[sid] = f.loc[f.index.isin(keep), beta_col].astype("float32")
    wide = pd.DataFrame(series).reindex(annotation["cpg"]).rename_axis("cpg").reset_index()
    annotation.to_parquet(OUT / "annotation.parquet", index=False)
    meta[["sample_id", "group", "project"]].to_parquet(OUT / "samples.parquet", index=False)
    wide.to_parquet(OUT / "beta.parquet", index=False)
    print("Done:", OUT)


if __name__ == "__main__":
    main()
