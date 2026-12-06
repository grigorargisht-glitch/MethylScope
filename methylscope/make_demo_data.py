"""Create SYNTHETIC demo data (6 'cancer types') so the app runs without downloading TCGA.
All numbers are random and have no biological meaning."""
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(__file__).parent / "data" / "demo"
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)

genes = ["CDKN2A", "RASSF1", "SHOX2", "HOXA9", "MGMT", "APC", "CDH1", "TP53", "EGFR", "KRAS", "STK11", "SFTPC",
         "PTPRN2", "DAPK1", "TERT", "PAX1", "SOX17", "BRCA1", "RARB", "FHIT", "MLH1", "PTEN", "GSTP1", "RUNX3",
         "SFRP1", "WIF1", "CALCA", "ESR1", "PGR", "HIC1", "SEPT9", "VIM", "NDRG4", "BMP3", "TMEFF2", "GATA4",
         "GATA5", "TWIST1", "ZNF154", "CXCL12"]
rows = []
for gi, g in enumerate(genes):
    for k in range(12):
        tss = int(rng.integers(-2500, 2500))
        rows.append(dict(cpg=f"cg{gi * 12 + k + 1:08d}", chrom=f"chr{gi % 22 + 1}",
                         pos=1_000_000 + gi * 100_000 + k * 150 + 5000, genes=g, gi=gi,
                         promoter=bool(-1500 <= tss <= 500),
                         cgi=str(rng.choice(["Island", "N_Shore", "S_Shore", "OpenSea"]))))
ann = pd.DataFrame(rows)
gi = ann.pop("gi").values
ann.to_parquet(out / "annotation.parquet", index=False)

gene_shift = rng.normal(0, 0.25, len(genes)) * (rng.random(len(genes)) < 0.5)
cpg_shift = gene_shift[gi] * (0.6 + 0.8 * rng.random(len(ann)))
base = rng.beta(2, 5, len(ann))
cancers = {"LUAD": (90, 20), "LUSC": (80, 15), "BRCA": (110, 25), "COAD": (70, 18), "PRAD": (90, 20), "GBM": (60, 0)}
for ci, (proj, (nt, nn)) in enumerate(cancers.items()):
    d = out / proj
    d.mkdir(exist_ok=True)
    mult = rng.uniform(-0.3, 1.4, len(genes))[gi]
    n = nt + nn
    grp = np.array(["Normal"] * nn + ["Tumor"] * nt)
    tum = (grp == "Tumor").astype(float)
    beta = np.clip(base[:, None] + rng.normal(0, 0.05, (len(ann), n))
                   + (cpg_shift * mult)[:, None] * tum[None, :], 0, 1).astype("float32")
    sid = [f"{proj}-S{i:04d}-{'11A' if grp[i] == 'Normal' else '01A'}" for i in range(n)]
    pat = [f"{proj}-P{i:04d}" for i in range(n)]
    pd.DataFrame({"sample_id": sid, "patient": pat, "group": grp, "project": proj,
                  "sample_type": np.where(grp == "Tumor", "Primary Tumor", "Solid Tissue Normal")}
                 ).to_parquet(d / "samples.parquet", index=False)
    wide = pd.DataFrame(beta, columns=sid)
    wide.insert(0, "cpg", ann["cpg"].values)
    wide.to_parquet(d / "beta.parquet", index=False)
    # synthetic survival, loosely linked to the first gene (CDKN2A) so the demo curves separate
    sc = beta[(ann["genes"] == "CDKN2A").values].mean(axis=0)[nn:]
    z = (sc - sc.mean()) / (sc.std() + 1e-9)
    t = rng.exponential(1500 * np.exp(-0.4 * z))
    c = rng.uniform(200, 3000, nt)
    pd.DataFrame({"patient": pat[nn:], "time_days": np.minimum(t, c), "event": (t <= c).astype(int)}
                 ).to_parquet(d / "clinical.parquet", index=False)
print("Demo data written to", out)
