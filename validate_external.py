"""Independent validation: do tumor-vs-normal methylation differences found in TCGA replicate in a separate GEO cohort?

Step 1 (find out how the cohort labels its samples):
    python validate_external.py --gse GSE39279 --check-groups
Step 2 (run the test; example for squamous cell lung cancer vs TCGA-LUSC):
    python validate_external.py --gse GSE39279 --cancer LUSC --subtype-regex "squamous|scc" \
        --cpgs cg04026675 cg13601799 cg14069088 cg07562918
Use --matrix FILE if you downloaded the GEO series-matrix file yourself.

Success criteria are fixed in advance (they are heuristics; do not tune them after seeing the result):
  1. Spearman correlation of tumor-normal difference (Δβ) between the cohorts >= 0.70 over probes with |Δβ_TCGA| >= 0.10
  2. >= 90% of strong TCGA hits (FDR < 0.05, |Δβ| >= 0.20) go in the same direction in the external cohort
  3. every probe you list with --cpgs / --genes that is a strong TCGA hit goes in the same direction.
Limits: different arrays processing (GDC SeSAMe vs the GEO authors' pipeline), different 'normal' tissue and tumor purity
can lower agreement. Disagreement is a reason to investigate, not automatic proof of an error."""
import argparse
import gzip
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

logging.disable(logging.CRITICAL)  # hide Streamlit "no runtime" notices
import stats  # noqa: E402
import validation  # noqa: E402
from datetime import date  # noqa: E402

DEF_NORMAL = r"normal|non-?tumou?r|non-?malignant|adjacent|benign|healthy|control"
DEF_TUMOR = r"tumou?r|cancer|carcinoma|adeno|squamous|nsclc|scc"


def read_series_matrix(path, keep=None, chunksize=50000):
    """Parse a GEO series-matrix file. Returns (probe x sample beta matrix, sample table with a 'text' column)."""
    opener = gzip.open if str(path).endswith(".gz") else open
    meta = {}
    with opener(path, "rt", encoding="utf-8", errors="ignore") as f:
        while True:
            line = f.readline()
            if not line:
                raise ValueError("No '!series_matrix_table_begin' found - is this a GEO series-matrix file?")
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_"):
                parts = [p.strip().strip('"') for p in line.rstrip("\r\n").split("\t")]
                meta.setdefault(parts[0], []).append(parts[1:])
        chunks = []
        for ch in pd.read_csv(f, sep="\t", chunksize=chunksize, comment="!", index_col=0, na_values=["null", ""]):
            ch.index = ch.index.astype(str).str.lower()
            if keep is not None:
                ch = ch[ch.index.isin(keep)]
            chunks.append(ch.astype("float32"))
    mat = pd.concat(chunks)
    mat = mat[~mat.index.duplicated()]
    n = mat.shape[1]
    texts = [""] * n
    for key, rows in meta.items():
        if key in ("!Sample_title", "!Sample_source_name_ch1", "!Sample_characteristics_ch1", "!Sample_description"):
            for row in rows:
                for i in range(min(n, len(row))):
                    texts[i] += " | " + row[i]
    smp = pd.DataFrame({"text": [t.lower() for t in texts]}, index=mat.columns)
    vals = mat.values[np.isfinite(mat.values)]
    frac_in = float(((vals >= 0) & (vals <= 1)).mean()) if vals.size else 1.0
    lo, hi = float(vals.min()), float(vals.max())
    if frac_in >= 0.98:  # beta values; some pipelines leave a few slightly outside 0-1
        if lo < 0 or hi > 1:
            print(f"Beta values range {lo:.2f}..{hi:.2f} ({1 - frac_in:.2%} outside 0-1): clipped to [0, 1].")
        mat = mat.clip(0, 1)
    else:  # M-values (logit scale): wide range, most values outside 0-1
        print(f"Values range {lo:.2f}..{hi:.2f} and only {frac_in:.0%} lie in 0-1: treating as M-values, converting to beta.")
        mat = (2 ** mat) / (2 ** mat + 1)
    return mat, smp


def assign_groups(smp, normal_re=DEF_NORMAL, tumor_re=DEF_TUMOR, subtype_re=None):
    """Normal if the sample text matches normal_re; Tumor if it matches tumor_re (and subtype_re if given)."""
    def one(t):
        if re.search(normal_re, t, re.I):
            return "Normal"
        if re.search(tumor_re, t, re.I) and (subtype_re is None or re.search(subtype_re, t, re.I)):
            return "Tumor"
        return np.nan
    return smp["text"].map(one)


def summarize_labels(smp, max_values=10):
    """Show label fields (e.g. 'tissue: lung') that have a few distinct values, to help set the regexes."""
    from collections import Counter, defaultdict
    d = defaultdict(Counter)
    for t in smp["text"]:
        for seg in t.split(" | "):
            if ":" in seg:
                k, val = seg.split(":", 1)
                d[k.strip()][val.strip()] += 1
    return [f"  {k}: " + ", ".join(f"{val} ({n})" for val, n in c.most_common()) for k, c in d.items() if 1 < len(c) <= max_values]


def tumor_only(ext_mat, ext_smp, ref_mat, ref_smp):
    """No normals in the external cohort: compare absolute methylation of TUMORS (mean beta and % samples with beta>0.3)."""
    # only samples that are classified as Tumor AND present in the matrix (other samples, e.g. other subtypes, are ignored)
    et = ext_mat[[c for c in ext_mat.columns if c in ext_smp.index and ext_smp.loc[c, "group"] == "Tumor"]]
    rt = ref_mat[[c for c in ref_mat.columns if c in ref_smp.index and ref_smp.loc[c, "group"] == "Tumor"]]
    df = pd.DataFrame({"TCGA_mean": rt.mean(axis=1), "EXT_mean": et.mean(axis=1),
                       "TCGA_pct_meth": stats._frac(rt), "EXT_pct_meth": stats._frac(et)}).dropna(subset=["TCGA_mean", "EXT_mean"])
    var = df[(df.TCGA_pct_meth.fillna(0) > 0.05) | (df.EXT_pct_meth.fillna(0) > 0.05)]
    r = {"n_probes": len(df), "spearman_mean": spearmanr(df.TCGA_mean, df.EXT_mean).statistic,
         "median_abs_diff": float((df.TCGA_mean - df.EXT_mean).abs().median()),
         "n_variable": len(var), "spearman_pct": spearmanr(var.TCGA_pct_meth, var.EXT_pct_meth).statistic if len(var) > 2 else np.nan}
    return r, df


def concordance(ref, ext, mid=0.10, strong=0.20):
    """ref/ext: outputs of stats.compare (index = probe). Returns metrics dict and the joined table."""
    j = ref[["delta", "fdr"]].join(ext[["delta", "fdr"]], lsuffix="_ref", rsuffix="_ext", how="inner")
    j = j.dropna(subset=["delta_ref", "delta_ext"])
    r = {"n_probes": len(j)}
    r["spearman_all"] = spearmanr(j.delta_ref, j.delta_ext).statistic if len(j) > 2 else np.nan
    m = j[j.delta_ref.abs() >= mid]
    r["n_mid"] = len(m)
    r["spearman_mid"] = spearmanr(m.delta_ref, m.delta_ext).statistic if len(m) > 2 else np.nan
    r["slope"] = np.polyfit(m.delta_ref, m.delta_ext, 1)[0] if len(m) > 2 else np.nan
    s = j[(j.delta_ref.abs() >= strong) & (j.fdr_ref < 0.05)]
    same = np.sign(s.delta_ref) == np.sign(s.delta_ext)
    r["n_strong"] = len(s)
    r["sign_agree"] = same.mean() if len(s) else np.nan
    r["replicated"] = (same & (s.fdr_ext < 0.05)).mean() if len(s) else np.nan
    weak = j[j.delta_ref.abs() < 0.02]
    r["false_hits_rate"] = ((weak.delta_ext.abs() >= strong) & (weak.fdr_ext < 0.05)).mean() if len(weak) else np.nan
    return r, j


def _clean(d):
    out = {}
    for k, x in d.items():
        x = x.item() if hasattr(x, "item") else x
        out[k] = None if (isinstance(x, float) and np.isnan(x)) else (round(x, 4) if isinstance(x, float) else x)
    return out


def verdict(r):
    ok1 = r["n_mid"] >= 30 and r["spearman_mid"] >= 0.70
    ok2 = r["n_strong"] >= 20 and r["sign_agree"] >= 0.90
    return ok1, ok2


def load_reference(data, cancers, pick):
    """TCGA betas and sample table for one or several cancer types pooled together."""
    bs = [data.get_betas(c, tuple(sorted(pick))) for c in cancers]
    sm = pd.concat([data.load_samples(c) for c in cancers])
    b = pd.concat(bs, axis=1)
    return b.loc[:, ~b.columns.duplicated()], sm[~sm.index.duplicated()]


def download(gse, dest):
    import requests
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{gse[:-3]}nnn/{gse}/matrix/{gse}_series_matrix.txt.gz"
    print("Downloading", url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")  # written under a temporary name, so an interrupted download never looks complete
    try:
        with requests.get(url, stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(part, "wb") as fh:
                for blk in r.iter_content(1 << 20):
                    fh.write(blk)
        part.replace(dest)
    finally:
        if part.exists():
            part.unlink()


def load_matrix(gse, path, keep):
    """Read a GEO series matrix; download it if missing, and re-download once if the file on disk is incomplete."""
    for attempt in (1, 2):
        if not path.exists():
            download(gse, path)
        try:
            return read_series_matrix(path, keep)
        except (EOFError, OSError) as e:  # truncated / corrupt gzip from an interrupted download
            print(f"The file {path.name} is incomplete or corrupt ({e}); deleting it" + (" and downloading again." if attempt == 1 else "."))
            path.unlink(missing_ok=True)
            if attempt == 2:
                raise


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gse", required=True)
    ap.add_argument("--matrix", help="local series-matrix file (.txt or .txt.gz)")
    ap.add_argument("--cancer", nargs="+", help="TCGA project(s) to compare with, e.g. LUSC, or LUAD LUSC to pool them")
    ap.add_argument("--check-groups", action="store_true", help="only show how samples are classified")
    ap.add_argument("--normal-regex", default=DEF_NORMAL)
    ap.add_argument("--tumor-regex", default=DEF_TUMOR)
    ap.add_argument("--subtype-regex", default=None, help="keep only tumors whose label matches, e.g. 'squamous|scc'")
    ap.add_argument("--cpgs", nargs="*", default=[], help="probes to report side by side")
    ap.add_argument("--genes", nargs="*", default=[], help="genes whose promoter CpGs to report")
    ap.add_argument("--record", action="store_true", help="store the result in validation/validation.json (decides which cancers the app shows)")
    ap.add_argument("--expect-tumor", nargs=2, type=int, metavar=("MIN", "MAX"), help="abort if the tumor count is outside this range")
    ap.add_argument("--expect-normal", nargs=2, type=int, metavar=("MIN", "MAX"), help="abort if the normal count is outside this range")
    ap.add_argument("--note", default="", help="free text stored with the validation record")
    ap.add_argument("--max-probes", type=int, default=100000, help="random subset of probes for the genome-wide test")
    a = ap.parse_args(argv)
    cancers = [c.upper().replace("TCGA-", "") for c in a.cancer] if a.cancer else []
    ctag = "+".join(cancers)
    import data  # after logging is disabled

    path = Path(a.matrix) if a.matrix else Path(__file__).parent / "data" / "external" / f"{a.gse}_series_matrix.txt.gz"
    print("Reading", path, "(large files take a few minutes) ...")
    keep = set(data.load_annotation()["cpg"])
    mat, smp = load_matrix(a.gse, path, keep) if not a.matrix else read_series_matrix(path, keep)
    smp["group"] = assign_groups(smp, a.normal_regex, a.tumor_regex, a.subtype_regex)
    print(f"\nProbes read: {len(mat):,} | samples: {mat.shape[1]}")
    print(smp["group"].value_counts(dropna=False).to_string())
    lines = summarize_labels(smp)
    if lines:
        print("\nLabel fields with a few distinct values (use them to write the regexes):")
        print("\n".join(lines[:15]))
    for g in ("Tumor", "Normal", np.nan):
        sub = smp[smp["group"].isna()] if g is np.nan else smp[smp["group"] == g]
        print(f"\nExamples of {'UNCLASSIFIED' if g is np.nan else g} sample labels:")
        for t in sub["text"].head(3):
            print("  ", t[:200])
    if a.check_groups or not a.cancer:
        print("\nAdjust --normal-regex / --tumor-regex / --subtype-regex until the groups look right, then add --cancer.")
        return
    nt, nn = int((smp.group == "Tumor").sum()), int((smp.group == "Normal").sum())
    for name, got, rg in (("tumor", nt, a.expect_tumor), ("normal", nn, a.expect_normal)):
        if rg and not (rg[0] <= got <= rg[1]):
            sys.exit(f"Unexpected number of {name} samples ({got}; expected {rg[0]}-{rg[1]}). Check the label regexes - nothing was recorded.")
    if nt < 10:
        sys.exit(f"Not enough tumor samples (tumor={nt}); adjust the regexes.")
    if nn < 3:
        print(f"\nThis cohort has {nn} normal samples, so a tumor-vs-normal comparison is not possible.")
        print("Running the TUMOR-ONLY check instead (are tumor methylation levels the same in both cohorts?).")
        rng = np.random.default_rng(0)
        targets = set(c.lower() for c in a.cpgs)
        for g in a.genes:
            targets |= set(data.find_cpgs(g, True)["cpg"])
        common = [c for c in mat.index if c in keep]
        pick = set(rng.choice(common, min(len(common), a.max_probes), replace=False)) | (targets & set(common))
        refb, rs = load_reference(data, cancers, pick)
        r, df = tumor_only(mat, smp.dropna(subset=["group"]), refb, rs)
        rt_n, rn_n = int((rs.group == "Tumor").sum()), int((rs.group == "Normal").sum())
        okm = r["spearman_mean"] >= 0.90 and r["median_abs_diff"] <= 0.05
        print(f"\n=== Tumor-only agreement over {r['n_probes']:,} probes (TCGA-{ctag} tumors vs {nt} external tumors) ===")
        print(f"Spearman of mean beta per probe: {r['spearman_mean']:.3f} | median |difference|: {r['median_abs_diff']:.3f}   -> {'PASS' if okm else 'FAIL'} (criteria >= 0.90 and <= 0.05)")
        print(f"Spearman of % methylated tumors (beta>0.3), {r['n_variable']:,} variable probes: {r['spearman_pct']:.3f}")
        out = path.parent
        tag = f"{a.gse}_{ctag}_tumor_only"
        df.to_csv(out / f"{tag}.csv")
        if targets:
            t = df.loc[sorted(targets & set(df.index))]
            print("\n=== Your probes: tumors in TCGA vs external cohort ===")
            print(t.round(3).to_string())
            t.to_csv(out / f"{tag}_targets.csv")
        print("\nThis checks that absolute tumor methylation agrees; it does not test tumor-vs-normal differences.")
        print("For those, use a cohort that includes normal tissue (see validation/cohorts.json).")
        if a.record:
            validation.record({"gse": a.gse, "cancers": cancers, "mode": "tumor_only", "date": str(date.today()), "passed": bool(okm),
                               "n_tumor_ext": nt, "n_normal_ext": nn, "n_tumor_tcga": int(rt_n), "n_normal_tcga": int(rn_n),
                               "metrics": _clean(r), "labels": {"normal": a.normal_regex, "tumor": a.tumor_regex, "subtype": a.subtype_regex},
                               "note": a.note})
            print(f"Recorded in {validation.path()} -> {'PASS' if okm else 'FAIL'}")
        return
    ext, _, _ = stats.compare(mat, smp.dropna(subset=["group"]))
    rng = np.random.default_rng(0)
    targets = set(c.lower() for c in a.cpgs)
    for g in a.genes:
        targets |= set(data.find_cpgs(g, True)["cpg"])
    common = [c for c in ext.index if c in keep]
    pick = set(rng.choice(common, min(len(common), a.max_probes), replace=False)) | (targets & set(common))
    betas, rsmp = load_reference(data, cancers, pick)
    ref, rt, rn = stats.compare(betas, rsmp)
    print(f"\nTCGA-{ctag}: tumor={rt}, normal={rn} | external: tumor={nt}, normal={nn}")
    r, j = concordance(ref, ext)
    ok1, ok2 = verdict(r)
    print(f"\n=== Concordance over {r['n_probes']:,} shared probes ===")
    print(f"Spearman of Δβ, all probes:                 {r['spearman_all']:.3f}")
    print(f"Spearman of Δβ, |Δβ_TCGA|>=0.10 (n={r['n_mid']:,}): {r['spearman_mid']:.3f}   -> {'PASS' if ok1 else 'FAIL'} (criterion >= 0.70)")
    print(f"Strong TCGA hits (n={r['n_strong']}): same direction {r['sign_agree']:.1%}, also significant externally {r['replicated']:.1%}   -> {'PASS' if ok2 else 'FAIL'} (criterion >= 90% same direction)")
    print(f"Slope external vs TCGA Δβ: {r['slope']:.2f} (1 = same effect size) | externally 'strong' among TCGA-null probes: {r['false_hits_rate']:.2%}")
    if a.record:
        passed = bool(ok1 and ok2 and nn >= validation.MIN_EXT_NORMAL)
        validation.record({"gse": a.gse, "cancers": cancers, "mode": "tumor_vs_normal", "date": str(date.today()), "passed": passed,
                           "n_tumor_ext": nt, "n_normal_ext": nn, "n_tumor_tcga": int(rt), "n_normal_tcga": int(rn),
                           "metrics": _clean(r), "labels": {"normal": a.normal_regex, "tumor": a.tumor_regex, "subtype": a.subtype_regex},
                           "note": a.note})
        print(f"Recorded in {validation.path()} -> {'PASS' if passed else 'FAIL'}"
              + ("" if nn >= validation.MIN_EXT_NORMAL else f" (needs >= {validation.MIN_EXT_NORMAL} external normals)"))
    out = path.parent
    tag = f"{a.gse}_{ctag}"
    j.to_csv(out / f"{tag}_probe_concordance.csv")
    if targets:
        t = pd.DataFrame({"TCGA_mean_tumor": ref["mean_tumor"], "TCGA_mean_normal": ref["mean_normal"], "TCGA_delta": ref["delta"],
                          "TCGA_fdr": ref["fdr"], "EXT_mean_tumor": ext["mean_tumor"], "EXT_mean_normal": ext["mean_normal"],
                          "EXT_delta": ext["delta"], "EXT_fdr": ext["fdr"]}).loc[sorted(targets & set(ref.index) & set(ext.index))]
        t["same_direction"] = np.sign(t.TCGA_delta) == np.sign(t.EXT_delta)
        print("\n=== Your probes, side by side ===")
        print(t.round(3).to_string())
        t.to_csv(out / f"{tag}_targets.csv")
        missing = sorted(targets - set(t.index))
        if missing:
            print("Not available in both datasets:", ", ".join(missing))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        s = j.sample(min(len(j), 30000), random_state=0)
        plt.figure(figsize=(5.5, 5.5))
        plt.scatter(s.delta_ref, s.delta_ext, s=2, alpha=0.3, color="#0F766E")
        plt.plot([-1, 1], [-1, 1], "k--", lw=1)
        plt.xlabel(f"Δβ TCGA-{ctag}")
        plt.ylabel(f"Δβ {a.gse}")
        plt.title(f"Spearman ρ = {r['spearman_all']:.2f}")
        plt.tight_layout()
        plt.savefig(out / f"{tag}_scatter.png", dpi=150)
        print(f"\nFiles written to {out}: {tag}_probe_concordance.csv, {tag}_scatter.png")
    except ImportError:
        print("(install matplotlib to get the scatter plot)")


if __name__ == "__main__":
    main()
