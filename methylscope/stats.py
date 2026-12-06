import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, mannwhitneyu

MIN_N = 3  # minimum samples per group for a test


def compare(mat: pd.DataFrame, samples: pd.DataFrame):
    """Tumor vs normal for each row (CpG or gene) of a feature x sample matrix.
    Returns (table, n_tumor, n_normal). Test: two-sided Mann-Whitney U; FDR: Benjamini-Hochberg."""
    t = [s for s in samples.index[samples["group"] == "Tumor"] if s in mat.columns]
    n = [s for s in samples.index[samples["group"] == "Normal"] if s in mat.columns]
    out = pd.DataFrame(index=mat.index)
    out["mean_tumor"] = mat[t].mean(axis=1) if t else np.nan
    out["mean_normal"] = mat[n].mean(axis=1) if n else np.nan
    out["delta"] = out["mean_tumor"] - out["mean_normal"]
    out["p"] = np.nan
    out["fdr"] = np.nan
    if len(t) >= MIN_N and len(n) >= MIN_N and len(mat):
        a, b = mat[t].to_numpy(float), mat[n].to_numpy(float)
        policy = "omit" if (np.isnan(a).any() or np.isnan(b).any()) else "propagate"
        p = np.asarray(mannwhitneyu(a, b, axis=1, nan_policy=policy).pvalue, dtype=float)
        out["p"] = p
        ok = out["p"].notna()
        if ok.any():
            out.loc[ok, "fdr"] = false_discovery_control(out.loc[ok, "p"].values, method="bh")
    return out, len(t), len(n)
