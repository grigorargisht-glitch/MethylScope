"""Print a compact summary of your data so it can be checked.
Usage:  python check_data.py CDKN2A LUSC        (gene, cancer type)"""
import logging
import sys

import numpy as np
import pandas as pd

logging.disable(logging.CRITICAL)  # hide Streamlit "no runtime" notices
import data  # noqa: E402
import validation  # noqa: E402
import stats  # noqa: E402

gene = sys.argv[1] if len(sys.argv) > 1 else "CDKN2A"
proj = sys.argv[2].upper() if len(sys.argv) > 2 else data.projects()[0]
pd.set_option("display.width", 200)

print("=== 1. Data ===")
print("folder:", data.data_dir(), "| DEMO DATA" if data.is_demo() else "| real data")
for p in data.projects():
    s = data.load_samples(p)
    print(f"  {p}: tumor={int((s.group == 'Tumor').sum())}, normal={int((s.group == 'Normal').sum())}"
          f"| validation status: {validation.status(p)}")
ann = data.load_annotation()
print(f"annotation: {len(ann):,} CpGs, promoter-associated {int(ann.promoter.sum()):,}")

print(f"\n=== 2. {gene} in {proj} ===")
allc, prom = data.find_cpgs(gene, False), data.find_cpgs(gene, True)
print(f"CpGs for {gene}: {len(allc)} total, {len(prom)} promoter-associated")
if prom.empty:
    sys.exit("no promoter CpGs found")
smp = data.load_samples(proj)
b = data.get_betas(proj, tuple(prom.cpg))
res, nt, nn = stats.compare(b, smp)
res = res.join(prom.set_index("cpg")[["pos"]]).sort_values("pos")
print(res[["pos", "mean_tumor", "mean_normal", "delta", "p", "fdr", "frac_tumor", "frac_normal"]].round(4).to_string())
m = b.mean(axis=0)
t, n = m[smp.index[smp.group == "Tumor"].intersection(m.index)], m[smp.index[smp.group == "Normal"].intersection(m.index)]
print(f"\nmean over these CpGs: tumor {t.mean():.3f} (median {t.median():.3f}, n={len(t)}) | "
      f"normal {n.mean():.3f} (median {n.median():.3f}, n={len(n)})")

print("\n=== 3. Sanity checks ===")
v = b.to_numpy(float)
print(f"beta range {np.nanmin(v):.3f} to {np.nanmax(v):.3f} | missing values {np.isnan(v).mean():.1%}")
print("duplicate sample IDs:", int(smp.index.duplicated().sum()), "| samples in file but not in matrix:",
      len(set(smp.index) - set(b.columns)), "| in matrix but not in sample table:", len(set(b.columns) - set(smp.index)))
print("patients with several tumor samples:", int(smp[smp.group == "Tumor"].patient.duplicated().sum()))
