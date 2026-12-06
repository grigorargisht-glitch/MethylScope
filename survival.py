import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import logrank_test


def build(score: pd.Series, samples: pd.DataFrame, clinical: pd.DataFrame, mode: str):
    """Join per-sample methylation score to patient survival; split tumors into Low/High groups."""
    tum = samples[samples["group"] == "Tumor"][["patient"]].join(score.rename("score")).dropna()
    df = tum.drop_duplicates("patient").merge(clinical, on="patient", how="inner")
    df = df.dropna(subset=["time_days", "event"])
    df = df[df["time_days"] > 0].copy()
    df["months"] = df["time_days"] / 30.44
    if len(df) < 10:
        return df.iloc[0:0]
    if mode == "Median split":
        cut = df["score"].median()
        df["group"] = np.where(df["score"] > cut, "High", "Low")
    else:  # top vs bottom quartile
        lo, hi = df["score"].quantile([0.25, 0.75])
        df = df[(df["score"] <= lo) | (df["score"] >= hi)].copy()
        df["group"] = np.where(df["score"] >= hi, "High", "Low")
    return df


def stats(df: pd.DataFrame) -> dict:
    lo, hi = df[df["group"] == "Low"], df[df["group"] == "High"]
    out = {"n_low": len(lo), "n_high": len(hi), "p": np.nan, "hr": np.nan, "ci": (np.nan, np.nan)}
    if len(lo) < 3 or len(hi) < 3:
        return out
    out["p"] = logrank_test(lo["months"], hi["months"], lo["event"], hi["event"]).p_value
    try:
        d = df.assign(high=(df["group"] == "High").astype(int))[["months", "event", "high"]]
        row = CoxPHFitter().fit(d, "months", "event").summary.loc["high"]
        out["hr"] = row["exp(coef)"]
        out["ci"] = (row["exp(coef) lower 95%"], row["exp(coef) upper 95%"])
    except Exception:
        pass
    return out
