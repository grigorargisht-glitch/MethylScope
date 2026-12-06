"""Create SYNTHETIC demo data so the app runs without downloading TCGA.
These numbers are random and carry no biological meaning."""
import numpy as np
import pandas as pd
from pathlib import Path

out = Path(__file__).parent / "data" / "demo"
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)

genes = ["CDKN2A", "RASSF1", "SHOX2", "HOXA9", "MGMT", "APC", "CDH1", "TP53", "EGFR", "KRAS",
         "STK11", "SFTPC", "PTPRN2", "DAPK1", "TERT", "PAX1", "SOX17", "BRCA1", "RARB", "FHIT"]
rows = []
for gi, g in enumerate(genes):
    for k in range(12):
        tss = int(rng.integers(-2500, 2500))
        rows.append(dict(cpg=f"cg{gi * 12 + k + 1:08d}", chrom=f"chr{gi % 22 + 1}",
                         pos=1_000_000 + gi * 100_000 + k * 150 + 5000, genes=g,
                         promoter=bool(-1500 <= tss <= 500),
                         cgi=str(rng.choice(["Island", "N_Shore", "S_Shore", "OpenSea"]))))
ann = pd.DataFrame(rows)

n_norm, n_luad, n_lusc = 30, 90, 80
samples = pd.DataFrame({
    "sample_id": [f"DEMO-N{i:03d}" for i in range(n_norm)] + [f"DEMO-A{i:03d}" for i in range(n_luad)]
                 + [f"DEMO-S{i:03d}" for i in range(n_lusc)],
    "group": ["Normal"] * n_norm + ["Tumor"] * (n_luad + n_lusc),
    "project": ["LUAD"] * 15 + ["LUSC"] * 15 + ["LUAD"] * n_luad + ["LUSC"] * n_lusc,
})
tum = (samples["group"] == "Tumor").values
base = rng.beta(2, 5, len(ann))
shift = rng.normal(0, 0.25, len(ann)) * (rng.random(len(ann)) < 0.4)
beta = np.clip(base[:, None] + rng.normal(0, 0.05, (len(ann), len(samples)))
               + shift[:, None] * tum[None, :], 0.0, 1.0).astype("float32")
wide = pd.DataFrame(beta, columns=samples["sample_id"])
wide.insert(0, "cpg", ann["cpg"].values)

ann.to_parquet(out / "annotation.parquet", index=False)
samples.to_parquet(out / "samples.parquet", index=False)
wide.to_parquet(out / "beta.parquet", index=False)
print("Demo data written to", out)
