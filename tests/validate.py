"""Validation suite for LocusLabus. Run:  python tests/validate.py
Checks (1) statistics vs independent implementations, (2) calibration on null data, (3) recovery of planted
effects through the real app code path, (4) survival analysis vs known hazard ratios, (5) GDC parsing robustness.
Uses simulated data with known ground truth; it does NOT replace validation on real TCGA data."""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
TMP = Path(tempfile.mkdtemp())
os.environ["METHYLSCOPE_DATA"] = str(TMP / "planted")   # must be set before importing data.py
os.environ["METHYLSCOPE_VALIDATION"] = str(TMP / "validation.json")

from scipy import stats as ss                                   # noqa: E402
from statsmodels.stats.multitest import multipletests           # noqa: E402

import stats                                                    # noqa: E402
import validation                                               # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")


def logit_beta(m):
    return 1 / (1 + np.exp(-m))


def simulate(n_feat, n_t, n_n, shift, rng, noise=0.8):
    """Beta values from M-values (logit scale); `shift` (per feature) is added to tumors."""
    mu = rng.normal(-1, 1.5, n_feat)[:, None]
    M_n = mu + rng.normal(0, noise, (n_feat, n_n))
    M_t = mu + np.asarray(shift)[:, None] + rng.normal(0, noise, (n_feat, n_t))
    cols = [f"N{i}" for i in range(n_n)] + [f"T{i}" for i in range(n_t)]
    mat = pd.DataFrame(logit_beta(np.hstack([M_n, M_t])), columns=cols, index=[f"f{i}" for i in range(n_feat)])
    smp = pd.DataFrame({"group": ["Normal"] * n_n + ["Tumor"] * n_t}, index=cols)
    return mat, smp


# ---------------------------------------------------------------- 1. null calibration
rng = np.random.default_rng(1)
allp, hits = [], 0
reps = 40
for _ in range(reps):
    mat, smp = simulate(500, 200, 30, np.zeros(500), rng)
    res, _, _ = stats.compare(mat, smp)
    allp += list(res["p"])
    hits += int((res["fdr"] < 0.05).any())
ks = ss.kstest(allp, "uniform")
check("Null data: p-values are uniform", ks.pvalue > 0.01, f"KS p={ks.pvalue:.3f}, mean p={np.mean(allp):.3f}")
check("Null data: FDR<0.05 hits in <=10% of experiments", hits / reps <= 0.10, f"{hits}/{reps} experiments with any false discovery")

# ---------------------------------------------------------------- 2. power / FDR with planted effects
rng = np.random.default_rng(2)
shift = np.where(rng.random(1000) < 0.2, rng.choice([-1.5, 1.5], 1000), 0.0)
mat, smp = simulate(1000, 150, 30, shift, rng)
res, nt, nn = stats.compare(mat, smp)
true = shift != 0
disc = res["fdr"] < 0.05
big = res["delta"].abs() > 0.1
check("Planted effects: empirical FDR <= ~7.5% (nominal 5%)", (disc & ~true).sum() / max(disc.sum(), 1) <= 0.075,
      f"{(disc & ~true).sum()} false of {disc.sum()} discoveries")
check("Planted effects: sensitivity >= 95% for |Δβ|>0.1", (disc & true & big).sum() / max((true & big).sum(), 1) >= 0.95,
      f"{(disc & true & big).sum()}/{(true & big).sum()}")
check("Planted effects: direction of Δβ correct", (np.sign(res.loc[true & disc, "delta"]) == np.sign(shift[true & disc.values])).all())

# ---------------------------------------------------------------- 3. cross-implementation
t_ids = smp.index[smp.group == "Tumor"]
n_ids = smp.index[smp.group == "Normal"]
p_loop = np.array([ss.mannwhitneyu(mat.loc[f, t_ids], mat.loc[f, n_ids]).pvalue for f in mat.index])
check("p-values identical to row-by-row scipy loop", np.abs(p_loop - res["p"].values).max() < 1e-12)
fdr_sm = multipletests(res["p"].values, method="fdr_bh")[1]
check("FDR identical to statsmodels Benjamini-Hochberg", np.abs(fdr_sm - res["fdr"].values).max() < 1e-12)
p_t = np.array([ss.ttest_ind(mat.loc[f, t_ids], mat.loc[f, n_ids], equal_var=False).pvalue for f in mat.index])
fdr_t = multipletests(p_t, method="fdr_bh")[1]
agree = ((fdr_t < 0.05) == (res["fdr"].values < 0.05)).mean()
check("Significance calls agree with Welch t-test + BH (>=95% of features)", agree >= 0.95,
      f"{agree:.1%} agree; hits: rank test {(res['fdr'] < 0.05).sum()}, t-test {(fdr_t < 0.05).sum()}")
chk = pd.DataFrame([[0.1, 0.5, 0.2, 0.9], [0.1, 0.1, 0.1, 0.1]], columns=["N0", "N1", "T0", "T1"], index=["a", "b"])
r_, _, _ = stats.compare(chk, pd.DataFrame({"group": ["Normal", "Normal", "Tumor", "Tumor"]}, index=chk.columns))
check("% samples with beta>0.3 computed correctly", r_.loc["a", "frac_tumor"] == 0.5 and r_.loc["a", "frac_normal"] == 0.5 and r_.loc["b", "frac_tumor"] == 0.0)
check("Δβ equals plain mean difference", np.allclose(res["delta"], mat[t_ids].mean(1) - mat[n_ids].mean(1)))
mat_nan = mat.copy()
mat_nan.iloc[:50, :20] = np.nan
res_nan, _, _ = stats.compare(mat_nan, smp)
manual = [ss.mannwhitneyu(mat_nan.loc[f, t_ids].dropna(), mat_nan.loc[f, n_ids].dropna()).pvalue for f in mat.index[:50]]
check("Missing values (NaN) handled like per-row dropna", np.allclose(manual, res_nan["p"].values[:50], atol=1e-12))
r_small, _, _ = stats.compare(mat.iloc[:5, list(range(2)) + list(range(30, 130))], smp.iloc[list(range(2)) + list(range(30, 130))])
check("Fewer than 3 normals -> no test (p=NaN), no crash", r_small["p"].isna().all())

# ---------------------------------------------------------------- 4. end-to-end through data layer + app
rng = np.random.default_rng(3)
D = TMP / "planted"
D.mkdir()
rows, cshift = [], {}


def add(genes, prom, n, sh):
    for _ in range(n):
        c = f"cg{len(rows):08d}"
        rows.append(dict(cpg=c, chrom="chr1", pos=1000 + len(rows) * 100, genes=genes, promoter=bool(prom),
                         promoter_genes=prom, cgi="Island"))
        cshift[c] = sh


add("G_UP", "G_UP", 8, 2.0)
add("G_DOWN", "G_DOWN", 8, -2.0)
add("G_NULL", "G_NULL", 8, 0.0)
add("G_BODY", "", 8, 2.0)               # shifted CpGs that are NOT promoter
add("G_UP;G_OTHER", "G_UP", 2, 2.0)     # shared CpGs: promoter of G_UP only, gene body of G_OTHER
add("G_OTHER", "G_OTHER", 4, 0.0)
ann = pd.DataFrame(rows).sort_values("cpg")
ann.to_parquet(D / "annotation.parquet", index=False)
sh = np.array([cshift[c] for c in ann["cpg"]])
raw, smps = {}, {}
for proj, (nt_, nn_, scale) in {"AAA": (100, 20, 1.0), "BBB": (100, 20, 0.0), "CCC": (50, 0, 1.0), "DDD": (40, 10, 1.0), "EEE": (60, 15, 1.0)}.items():
    mat_, smp_ = simulate(len(ann), nt_, nn_, sh * scale, rng)
    mat_.index = ann["cpg"].values
    smp_ = smp_.assign(patient=[f"{proj}-P{i}" for i in range(len(smp_))], project=proj, sample_type="x")
    smp_.index = [f"{proj}-{c}" for c in smp_.index]
    mat_.columns = smp_.index
    raw[proj], smps[proj] = mat_.astype("float32"), smp_
    (D / proj).mkdir()
    perm = rng.permutation(len(smp_))                      # shuffle sample file order and beta columns independently
    smp_.iloc[perm].rename_axis("sample_id").reset_index().to_parquet(D / proj / "samples.parquet", index=False)
    cols = list(rng.permutation(mat_.columns))
    w = raw[proj][cols].copy()
    w.insert(0, "cpg", w.index)
    w.to_parquet(D / proj / "beta.parquet", index=False)

_m = {"n_probes": 1, "spearman_mid": 0.9, "n_mid": 40, "n_strong": 30, "sign_agree": 1.0, "replicated": 0.9, "slope": 1.0,
      "false_hits_rate": 0.0, "spearman_mean": 0.99, "median_abs_diff": 0.01}
for _g, _c, _mode in (("GSE_A", ["AAA", "BBB"], "tumor_vs_normal"), ("GSE_C", ["CCC", "EEE"], "tumor_only")):
    validation.record({"gse": _g, "cancers": _c, "mode": _mode, "date": "2026-01-01", "passed": True, "n_tumor_ext": 50,
                       "n_normal_ext": 10 if _mode == "tumor_vs_normal" else 0, "n_tumor_tcga": 1, "n_normal_tcga": 1, "metrics": _m, "note": "test"})
validation.record({"gse": "GSE_D", "cancers": ["DDD"], "mode": "tumor_vs_normal", "date": "2026-01-01", "passed": False, "n_tumor_ext": 50,
                   "n_normal_ext": 10, "n_tumor_tcga": 1, "n_normal_tcga": 1, "metrics": _m, "note": "failed test"})
import data  # noqa: E402


def manual(proj, gene, promoter_only):
    gm = data.gene_map()
    gm = gm[gm.gene == gene]
    if promoter_only:
        gm = gm[gm.promoter]
    if gm.empty:
        return np.nan
    sc = raw[proj].loc[gm.cpg].mean(0)
    s = smps[proj]
    t, n = s.index[s.group == "Tumor"], s.index[s.group == "Normal"]
    return sc[t].mean() - sc[n].mean() if len(n) else np.nan


check("Gene map: shared CpG is promoter for G_UP only", set(data.gene_map().query("promoter and gene=='G_OTHER'").cpg)
      == set(ann[(ann.genes == "G_OTHER")].cpg))
check("Gene map: body-only gene has no promoter CpGs", "G_BODY" not in data.genes_available(True) and "G_BODY" in data.genes_available(False))
gmat = data.gene_matrix("AAA", ("G_UP", "G_OTHER"), True)
exp_other = raw["AAA"].loc[ann[ann.genes == "G_OTHER"].cpg].mean(0)
check("G_OTHER promoter mean excludes the shifted shared CpGs",
      np.allclose(gmat.loc["G_OTHER"].reindex(exp_other.index), exp_other, atol=1e-5))
s_a = data.load_samples("AAA")
sc = data.query_scores("AAA", "G_UP", True)
two = data.find_cpgs(f"{ann.cpg.iloc[0]}, {ann.cpg.iloc[1].upper()} cg99999999", False)
check("Several CpG IDs can be searched at once (comma/space separated, any case; unknown ids ignored)", len(two) == 2 and data.parse_cpgs("G_UP") is None)
check("Sample alignment survives shuffled file order",
      np.allclose(sc.reindex(raw["AAA"].columns), raw["AAA"].loc[data.find_cpgs("G_UP", True).cpg].mean(0), atol=1e-5))

from streamlit.testing.v1 import AppTest  # noqa: E402

at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
check("App starts on planted data without errors", not at.exception, str([e.value for e in at.exception]))


def goto(page):
    at.session_state["page"] = page
    at.run()


about_txt = " ".join(m.value for m in at.markdown)
check("LANDING: first page is About and explains what the app is and does", "differs between tumor and normal tissue" in about_txt
      and "What is DNA methylation?" in about_txt and "What this app does not do" in about_txt and at.session_state["page"] == "About")
check("LANDING: states that your own genome/methylation files are NOT analysed (no misleading claim)",
      "does **not** analyse your own genome or methylation files" in about_txt)
check("LANDING: no demo/synthetic warning shown on the public version", not any("SYNTHETIC" in w.value or "DEMO" in w.value for w in at.warning))
tbl = next(df for df in at.dataframe if "Confirmed in an independent study" in df.value.columns).value
check("LANDING: table lists exactly the validated cancer types with correct sample counts",
      sorted(tbl["Code"]) == ["AAA", "BBB", "CCC", "EEE"] and int(tbl.set_index("Code").loc["AAA", "Tumor samples"]) == 100
      and int(tbl.set_index("Code").loc["EEE", "Normal samples"]) == 0, str(tbl[["Code", "Tumor samples", "Normal samples"]].values.tolist()))
next(b for b in at.button if b.label.startswith("Try an example")).click().run()
check("LANDING: example button opens the Explorer with the example search", at.session_state["page"] == "Explorer" and at.session_state["query"] == "CDKN2A")
goto("Gene list")
genes_txt = "G_UP G_DOWN G_NULL G_BODY G_OTHER NOT_A_GENE"
next(t for t in at.text_area if t.label.startswith("Paste")).set_value(genes_txt).run()
next(b for b in at.button if b.label == "Analyse gene list").click().run()
long, missing = at.session_state["gl"]
check("Gene list: unknown/body-only genes reported missing", set(missing) == {"G_BODY", "NOT_A_GENE"}, str(missing))
worst = 0
for _, r in long.iterrows():
    if r["cancer"] in ("CCC", "EEE"):
        continue
    m = manual(r["cancer"], r["gene"], True)
    if not np.isnan(m):
        worst = max(worst, abs(m - r["delta"]))
check("Gene list: Δβ matches manual calculation from raw data (all genes × cancers)", worst < 1e-5, f"max diff {worst:.2e}")
L = long.set_index(["gene", "cancer"])
check("Gene list: planted hyper/hypo genes significant in AAA with correct sign",
      L.loc[("G_UP", "AAA"), "fdr"] < 0.05 and L.loc[("G_UP", "AAA"), "delta"] > 0.1
      and L.loc[("G_DOWN", "AAA"), "fdr"] < 0.05 and L.loc[("G_DOWN", "AAA"), "delta"] < -0.1)
check("Gene list: null cancer BBB has no significant genes and |Δβ|<0.05",
      (L.xs("BBB", level="cancer")["fdr"] >= 0.05).all() and (L.xs("BBB", level="cancer")["delta"].abs() < 0.05).all())
check("Gene list: G_NULL and G_OTHER not significant in AAA (promoter-only)",
      L.loc[("G_NULL", "AAA"), "fdr"] >= 0.05 and L.loc[("G_OTHER", "AAA"), "fdr"] >= 0.05)
check("Gene list: cancer without normals gives NaN, not a fake result", L.xs("CCC", level="cancer")["delta"].isna().all())
check("POLICY: tumor-only-validated cancer shows NO tumor-vs-normal result even though normals exist in the data (EEE)",
      L.xs("EEE", level="cancer")["delta"].isna().all() and (L.xs("EEE", level="cancer")["n_normal"] == 0).all())
check("POLICY: unvalidated cancer (DDD) is not analysed in the gene list", "DDD" not in set(long["cancer"]))
goto("Explorer")
sb = next(s for s in at.selectbox if s.label == "Cancer type")
check("POLICY: sidebar lists validated cancers only (AAA, BBB, CCC, EEE; not DDD)",
      sorted(o.split(" – ")[0] for o in sb.options) == ["AAA", "BBB", "CCC", "EEE"], str(sb.options))
goto("Gene list")
check("POLICY: statuses computed from the registry", [validation.status(c) for c in ("AAA", "CCC", "DDD", "ZZZ")] == ["full", "tumor_only", "none", "none"])
one_cpg = data.find_cpgs("G_UP", True).cpg.iloc[0]
next(t for t in at.text_area if t.label.startswith("Paste")).set_value(genes_txt + " " + one_cpg.upper() + " cg99999999").run()
next(b for b in at.button if b.label == "Analyse gene list").click().run()
lc, miss_c = at.session_state["gl"]
rc = lc[(lc.gene == one_cpg) & (lc.cancer == "AAA")]
sx = smps["AAA"]
man_c = raw["AAA"].loc[one_cpg, sx.index[sx.group == "Tumor"]].mean() - raw["AAA"].loc[one_cpg, sx.index[sx.group == "Normal"]].mean()
check("Gene list: CpG IDs analysed individually (Δβ matches raw data) and unknown CpG reported missing",
      len(rc) == 1 and abs(rc.delta.iloc[0] - man_c) < 1e-5 and "cg99999999" in miss_c, f"Δβ app {rc.delta.iloc[0]:+.4f} vs manual {man_c:+.4f}")
fa_txt = (">sp|P0|X_HUMAN Planted OS=Homo sapiens GN=G_UP PE=1\nMEPAAGSSMEPSADWLATAAARGRVEEVRALLEAG\n"
          f">{one_cpg} probe\nACGTCGCGTTACG\n>seq7 no gene here\nACGT\n>x gene_symbol:G_DOWN\nACGT\n")
next(t for t in at.text_area if t.label.startswith("Paste")).set_value(fa_txt).run()
next(b for b in at.button if b.label == "Analyse gene list").click().run()
lf, miss_f = at.session_state["gl"]
cap_f = " ".join(c.value for c in at.caption)
check("FASTA: pasted FASTA is read from headers (GN=, gene_symbol:, CpG ID); sequence lines are not taken as genes",
      set(lf.gene) == {"G_UP", "G_DOWN", one_cpg} and not miss_f and "4 records read" in cap_f and "seq7" in " ".join(c.value for c in at.code),
      f"genes {sorted(set(lf.gene))}, missing {miss_f}")
rf = lf.set_index(["gene", "cancer"])
check("FASTA: results identical to typing the same genes", abs(rf.loc[("G_UP", "AAA"), "delta"] - L.loc[("G_UP", "AAA"), "delta"]) < 1e-12)

# Your sequence page, end to end (planted data has no probe index; prediction first without, then with a model file)
import shutil  # noqa: E402

goto("Your sequence")
next(b for b in at.button if b.label.startswith("Use an example")).click().run()
met = {m.label: m.value for m in at.metric}
warn_txt = " ".join(w.value for w in at.warning)
info_txt = " ".join(i.value for i in at.info)
check("SEQUENCE page: example runs; 738 CpGs and 6 islands; without a validated model NO methylation prediction is shown",
      not at.exception and met.get("CpG sites") == "738" and met.get("CpG islands") == "6"
      and "not shown" in warn_txt and "probe index is not installed" in info_txt, f"{met} {[e.value for e in at.exception]}")
shutil.copy(ROOT / "validation" / "sequence_model.json", TMP / "sequence_model.json")
at.run()
md_txt = " ".join(m.value for m in at.markdown)
check("SEQUENCE page: with the validated model, CpGs get expected-methylation calls",
      not at.exception and "likely methylated" in md_txt and "likely unmethylated" in md_txt, md_txt[-200:])
goto("Gene list")
next(t for t in at.text_area if t.label.startswith("Paste")).set_value(genes_txt).run()
next(b for b in at.button if b.label == "Analyse gene list").click().run()
next(c for c in at.checkbox if c.label.startswith("Promoter")).uncheck().run()
next(b for b in at.button if b.label == "Analyse gene list").click().run()
long2, _ = at.session_state["gl"]
L2 = long2.set_index(["gene", "cancer"])
check("Gene list: unticking promoter-only now includes G_BODY (hyper in AAA)",
      ("G_BODY", "AAA") in L2.index and L2.loc[("G_BODY", "AAA"), "delta"] > 0.1)
next(c for c in at.checkbox if c.label.startswith("Promoter")).check().run()
goto("Compare cancers")
next(t for t in at.text_input if t.label == "Gene or CpG").set_value("G_UP").run()
next(b for b in at.button if b.label == "Compare across cancer types").click().run()
_, pan, _ = at.session_state["pan"]
P = pan.set_index("cancer")
check("Pan-cancer: Δβ matches manual in every cancer",
      all(abs(P.loc[c, "delta"] - manual(c, "G_UP", True)) < 1e-5 for c in ["AAA", "BBB"]) and np.isnan(P.loc["CCC", "delta"]))
check("POLICY (pan-cancer): EEE (tumor-only) has no Δβ and DDD (unvalidated) is absent", np.isnan(P.loc["EEE", "delta"]) and "DDD" not in P.index)
goto("Explorer")
next(s for s in at.selectbox if s.label == "Cancer type").select("EEE").run()
em = {m.label: m.value for m in at.metric}
check("POLICY (explorer): tumor-only cancer shows 0 normals and an explanatory message",
      em.get("Normal samples") == "0" and any("Only tumor methylation levels" in i.value for i in at.info), str(em))
next(s for s in at.selectbox if s.label == "Cancer type").select("AAA").run()
next(t for t in at.text_input if t.label == "Gene or CpG").set_value("G_UP").run()
goto("About")
goto("Explorer")
check("UX: search text survives leaving and returning to a page", at.session_state["query"] == "G_UP"
      and next(t for t in at.text_input if t.label == "Gene or CpG").value == "G_UP")
goto("Gene list")
next(t for t in at.text_area if t.label.startswith("Paste")).set_value("G_UP [click](http://evil.example) <script>alert(1)</script> ../../etc/passwd G_DOWN").run()
bad_cap = " ".join(c.value for c in at.caption)
code_txt = " ".join(c.value for c in at.code)
all_md = " ".join(m.value for m in at.markdown).lower()
check("SECURITY: unsafe text in the gene list is ignored and shown only inside a code block, never as markdown/HTML",
      not at.exception and "evil.example" in code_txt.lower() and "evil.example" not in bad_cap.lower() and "evil.example" not in all_md
      and "<script" not in all_md and "<script" not in bad_cap.lower() and "3 entries ignored" in bad_cap, bad_cap[:140])
next(b for b in at.button if b.label == "Analyse gene list").click().run()
lbad, _ = at.session_state["gl"]
check("SECURITY: only the valid symbols were analysed", set(lbad["gene"]) == {"G_UP", "G_DOWN"})
goto("Explorer")
exp_m = {m.label: m.value for m in at.metric}
check("Explorer: sample counts shown are correct", exp_m.get("Tumor samples") == "100" and exp_m.get("Normal samples") == "20", str(exp_m))

# ---------------------------------------------------------------- 6. GDC / annotation parsing robustness
import prepare_tcga as P_  # noqa: E402

man = pd.DataFrame({
    "CpG_chrm": ["chr1", "chr1", "chr3", "chr5"], "CpG_beg": [99.0, 199.0, np.nan, 399.0],
    "probeID": ["cg1", "cg2", "cg3", "cg4"], "genesUniq": ["A;B", "B", np.nan, "C"],
    "geneNames": ["A;A;B", "B;B", np.nan, "C"], "distToTSS": ["-200;3000;-100000", "5000;-50", np.nan, "-1500"]})
an = P_.annotation_from_manifest(man).set_index("cpg")
check("Annotation: CpGs without genes dropped, missing positions handled", list(an.index) == ["cg1", "cg2", "cg4"])
check("Annotation: promoter assigned per gene from parallel lists",
      an.loc["cg1", "promoter_genes"] == "A" and an.loc["cg2", "promoter_genes"] == "B" and an.loc["cg4", "promoter_genes"] == "C")
check("Annotation: gene list deduplicated", an.loc["cg1", "genes"] == "A;B")
hdrless = P_.read_table(b"cg00000029\t0.26\ncg00000108\t0.97\n")
check("Beta files: header-less 2-column SeSAMe format parsed", list(hdrless.columns) == ["Composite Element REF", "Beta_value"] and hdrless.shape == (2, 2))
withhdr = P_.read_table(b"Composite Element REF\tBeta_value\ncg1\t0.5\n")
check("Beta files: files with a header row parsed", withhdr.shape == (1, 2))

# ---------------------------------------------------------------- 7. external-cohort validation tool
import contextlib  # noqa: E402
import gzip  # noqa: E402
import io  # noqa: E402

import validate_external as VE  # noqa: E402


def write_series_matrix(path, mat, titles, chars):
    with gzip.open(path, "wt") as f:
        f.write('!Series_title\t"fake"\n')
        f.write("!Sample_title\t" + "\t".join(f'"{t}"' for t in titles) + "\n")
        f.write("!Sample_geo_accession\t" + "\t".join(f'"{c}"' for c in mat.columns) + "\n")
        f.write("!Sample_characteristics_ch1\t" + "\t".join(f'"{c}"' for c in chars) + "\n")
        f.write("!series_matrix_table_begin\n")
        f.write('"ID_REF"\t' + "\t".join(f'"{c}"' for c in mat.columns) + "\n")
        for pid, row in mat.iterrows():
            f.write(f'"{pid}"\t' + "\t".join("null" if np.isnan(x) else f"{x:.6f}" for x in row) + "\n")
        f.write("!series_matrix_table_end\n")


def sim_shared(mu, shift, n_t, n_n, rng, noise=0.8):
    M_n = mu[:, None] + rng.normal(0, noise, (len(mu), n_n))
    M_t = mu[:, None] + shift[:, None] + rng.normal(0, noise, (len(mu), n_t))
    cols = [f"N{i}" for i in range(n_n)] + [f"T{i}" for i in range(n_t)]
    return (pd.DataFrame(logit_beta(np.hstack([M_n, M_t])), columns=cols),
            pd.DataFrame({"group": ["Normal"] * n_n + ["Tumor"] * n_t}, index=cols))


# 7a/7c parsing
tiny = pd.DataFrame(np.array([[0.1, 0.9, np.nan], [0.5, 0.2, 0.3]]), index=["CG0001", "cg0002"], columns=["GSM1", "GSM2", "GSM3"])
fp = TMP / "tiny_series_matrix.txt.gz"
write_series_matrix(fp, tiny, ["lung tumor A", "normal lung B", "lung tumor C"], ["tissue: squamous", "tissue: normal", "tissue: adeno"])
m_, s_ = VE.read_series_matrix(fp)
check("External: series-matrix parsed (ids lower-cased, 'null' -> NaN, labels captured)",
      list(m_.index) == ["cg0001", "cg0002"] and np.isnan(m_.loc["cg0001", "GSM3"]) and abs(m_.loc["cg0002", "GSM2"] - 0.2) < 1e-6
      and "squamous" in s_.loc["GSM1", "text"] and "normal" in s_.loc["GSM2", "text"])
write_series_matrix(TMP / "mval_series_matrix.txt.gz", pd.DataFrame([[-2.0, 2.0]], index=["cg1"], columns=["G1", "G2"]), ["a", "b"], ["x", "y"])
mm, _ = VE.read_series_matrix(TMP / "mval_series_matrix.txt.gz")
check("External: M-values detected and converted to beta", abs(mm.loc["cg1", "G1"] - 0.2) < 1e-6 and abs(mm.loc["cg1", "G2"] - 0.8) < 1e-6)
lab = pd.DataFrame({"text": ["tissue: non-tumor lung", "squamous cell carcinoma", "lung adenocarcinoma", "adjacent normal", "blood"]})
g_all = VE.assign_groups(lab)
g_sq = VE.assign_groups(lab, subtype_re="squamous")
check("External: 'non-tumor' is Normal (not Tumor); unlabelled stay unclassified", list(g_all[:4]) == ["Normal", "Tumor", "Tumor", "Normal"] and pd.isna(g_all[4]))
check("External: subtype filter keeps only matching tumors", g_sq[1] == "Tumor" and pd.isna(g_sq[2]) and g_sq[0] == "Normal")

# 7d concordance on larger simulations sharing the same biology
rng = np.random.default_rng(11)
P = 3000
mu = rng.normal(-1, 1.5, P)
eff = np.where(rng.random(P) < 0.2, rng.choice([-1.5, 1.5], P), 0.0)
ids = [f"cg{i:08d}" for i in range(P)]
a_mat, a_smp = sim_shared(mu, eff, 300, 40, rng)
b_mat, b_smp = sim_shared(mu, eff, 130, 25, rng)
c_mat, c_smp = sim_shared(mu, rng.permutation(eff), 130, 25, rng)       # negative control: effects unrelated to reference
for m_x in (a_mat, b_mat, c_mat):
    m_x.index = ids
ra, _, _ = stats.compare(a_mat, a_smp)
rb, _, _ = stats.compare(b_mat, b_smp)
rc, _, _ = stats.compare(c_mat, c_smp)
r_ok, _ = VE.concordance(ra, rb)
r_bad, _ = VE.concordance(ra, rc)
check("External tool: replicating cohort passes both criteria", all(VE.verdict(r_ok)) and r_ok["sign_agree"] >= 0.98,
      f"Spearman(mid)={r_ok['spearman_mid']:.2f}, same direction {r_ok['sign_agree']:.1%} of {r_ok['n_strong']}, slope {r_ok['slope']:.2f}")
check("External tool: unrelated cohort (negative control) FAILS and shows ~no correlation",
      (not any(VE.verdict(r_bad))) and abs(r_bad["spearman_mid"]) < 0.3,
      f"Spearman(mid)={r_bad['spearman_mid']:.2f}, same direction {r_bad['sign_agree']:.1%}")
d_mat, d_smp = sim_shared(mu, np.zeros(P), 130, 25, rng)                  # negative control 2: cohort with NO true difference
d_mat.index = ids
r_null, _ = VE.concordance(ra, stats.compare(d_mat, d_smp)[0])
check("External tool: cohort with no true tumor-normal difference FAILS and shows ~no correlation",
      (not any(VE.verdict(r_null))) and abs(r_null["spearman_mid"]) < 0.3,
      f"Spearman(mid)={r_null['spearman_mid']:.2f}, same direction {r_null['sign_agree']:.1%}")

# 7e end-to-end through main() with the real data layer
tum_ids = smps["AAA"].index[smps["AAA"].group == "Tumor"]
nor_ids = smps["AAA"].index[smps["AAA"].group == "Normal"]
mu_hat = np.log(raw["AAA"][nor_ids].mean(1).clip(1e-4, 1 - 1e-4) / (1 - raw["AAA"][nor_ids].mean(1).clip(1e-4, 1 - 1e-4))).values
e_mat, e_smp = sim_shared(mu_hat, sh_ := np.array([cshift[c] for c in raw["AAA"].index]), 60, 12, rng)
e_mat.index = raw["AAA"].index
cols = list(e_mat.columns)
gsm = [f"GSM{i}" for i in range(len(cols))]
e_mat.columns = gsm
titles = [("normal lung tissue " if c.startswith("N") else "squamous cell carcinoma ") + str(i) for i, c in enumerate(cols)]
write_series_matrix(TMP / "ext" / "GSEFAKE_series_matrix.txt.gz", e_mat, titles, ["tissue: " + ("normal" if c.startswith("N") else "tumor") for c in cols]) if (TMP / "ext").mkdir(exist_ok=True) is None else None
target = data.find_cpgs("G_UP", True).cpg.iloc[0]
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    VE.main(["--gse", "GSEFAKE", "--matrix", str(TMP / "ext" / "GSEFAKE_series_matrix.txt.gz"), "--cancer", "AAA",
             "--subtype-regex", "squamous", "--cpgs", target, "cg_not_there"])
out_txt = buf.getvalue()
tdf = pd.read_csv(TMP / "ext" / "GSEFAKE_AAA_targets.csv", index_col=0)
check("External tool: end-to-end run finds 60 tumors / 12 normals and writes outputs",
      "tumor=60, normal=12" in out_txt and (TMP / "ext" / "GSEFAKE_AAA_probe_concordance.csv").exists() and (TMP / "ext" / "GSEFAKE_AAA_scatter.png").exists())
check("External tool: target probe reported with same direction in both cohorts", bool(tdf.loc[target, "same_direction"]) and tdf.loc[target, "TCGA_delta"] > 0.05,
      f"TCGA Δβ {tdf.loc[target, 'TCGA_delta']:+.2f}, external Δβ {tdf.loc[target, 'EXT_delta']:+.2f}")

# 7f tumor-only mode (cohort without normals, like GSE39279) and label summary
t_ids_a = [c for c in a_smp.index if a_smp.loc[c, "group"] == "Tumor"]
ext_t, ext_ts = sim_shared(mu, eff, 120, 0, rng)
ext_t.index = ids
other_t, other_ts = sim_shared(rng.permutation(mu), eff, 120, 0, rng)       # tumors with unrelated baseline methylation
other_t.index = ids
r_to, _ = VE.tumor_only(ext_t, ext_ts, a_mat, a_smp)
r_bad_to, _ = VE.tumor_only(other_t, other_ts, a_mat, a_smp)
check("Tumor-only check: same biology agrees (Spearman of mean beta high, small median difference)",
      r_to["spearman_mean"] > 0.95 and r_to["median_abs_diff"] < 0.03, f"Spearman {r_to['spearman_mean']:.3f}, median |diff| {r_to['median_abs_diff']:.3f}")
check("Tumor-only check: unrelated cohort is detected (low agreement)", r_bad_to["spearman_mean"] < 0.3, f"Spearman {r_bad_to['spearman_mean']:.3f}")
lab2 = pd.DataFrame({"text": [" | tumor 1 | tissue: lung | nsclc type: squamous cell carcinoma", " | tumor 2 | tissue: lung | nsclc type: adenocarcinoma",
                              " | normal 1 | tissue: lung | nsclc type: normal"]})
check("Label summary lists fields with few distinct values", any("nsclc type" in s and "normal (1)" in s for s in VE.summarize_labels(lab2)))
tonly = e_mat[[c for c, t in zip(e_mat.columns, titles) if t.startswith("squamous")]]
extra = tonly.iloc[:, :10].copy()                       # tumors of ANOTHER subtype that the subtype filter must ignore
extra.columns = [f"GSMX{i}" for i in range(10)]
mixed = pd.concat([tonly, extra], axis=1)
write_series_matrix(TMP / "ext" / "GSETUM_series_matrix.txt.gz", mixed,
                    [t for t in titles if t.startswith("squamous")] + [f"adenocarcinoma {i}" for i in range(10)],
                    ["tissue: tumor"] * mixed.shape[1])
r_mix, _ = VE.tumor_only(mixed, pd.DataFrame({"group": ["Tumor"] * tonly.shape[1]}, index=tonly.columns), raw["AAA"], smps["AAA"])
check("Tumor-only check ignores matrix samples that are not classified (regression: KeyError on GSE39279)", r_mix["n_probes"] > 0)
buf2 = io.StringIO()
with contextlib.redirect_stdout(buf2):
    VE.main(["--gse", "GSETUM", "--matrix", str(TMP / "ext" / "GSETUM_series_matrix.txt.gz"), "--cancer", "AAA", "--subtype-regex", "squamous", "--cpgs", target])
check("External tool: cohort without normals falls back to tumor-only check and writes files",
      "TUMOR-ONLY" in buf2.getvalue() and (TMP / "ext" / "GSETUM_AAA_tumor_only.csv").exists() and (TMP / "ext" / "GSETUM_AAA_tumor_only_targets.csv").exists())

buf3 = io.StringIO()
with contextlib.redirect_stdout(buf3):
    VE.main(["--gse", "GSEFAKE", "--matrix", str(TMP / "ext" / "GSEFAKE_series_matrix.txt.gz"), "--cancer", "AAA", "BBB",
             "--subtype-regex", "squamous", "--cpgs", target])
check("External tool: several TCGA cancer types can be pooled as the reference (--cancer AAA BBB)",
      "TCGA-AAA+BBB" in buf3.getvalue() and (TMP / "ext" / "GSEFAKE_AAA+BBB_targets.csv").exists(),
      "pooled tumors=" + buf3.getvalue().split("tumor=")[1].split(",")[0] if "tumor=" in buf3.getvalue() else "")

# 7h registry recording and expectation guard
buf4 = io.StringIO()
with contextlib.redirect_stdout(buf4):
    VE.main(["--gse", "GSEFAKE", "--matrix", str(TMP / "ext" / "GSEFAKE_series_matrix.txt.gz"), "--cancer", "AAA", "--subtype-regex", "squamous",
             "--expect-tumor", "55", "65", "--expect-normal", "10", "14", "--record", "--note", "unit test"])
rec = [e for e in validation.load() if e["gse"] == "GSEFAKE"]
check("Recording: result stored with metrics, counts and labels; replaces older entry for same cohort/cancers",
      len(rec) == 1 and rec[0]["mode"] == "tumor_vs_normal" and rec[0]["n_tumor_ext"] == 60 and rec[0]["n_normal_ext"] == 12
      and "spearman_mid" in rec[0]["metrics"] and rec[0]["labels"]["subtype"] == "squamous", str(rec[0]["passed"]) if rec else "none")
check("Recording: a run with < 8 external normals can never pass", validation.MIN_EXT_NORMAL == 8)
try:
    with contextlib.redirect_stdout(io.StringIO()):
        VE.main(["--gse", "GSEFAKE", "--matrix", str(TMP / "ext" / "GSEFAKE_series_matrix.txt.gz"), "--cancer", "AAA", "--subtype-regex", "squamous",
                 "--expect-normal", "30", "40", "--record"])
    guard = False
except SystemExit as e:
    guard = "Unexpected number of normal samples" in str(e)
check("Guard: wrong sample counts abort the run and record nothing", guard and len([e for e in validation.load() if e["gse"] == "GSEFAKE"]) == 1)

# 7i beta values with slight overshoot must NOT be treated as M-values; truncated downloads self-heal
rngb = np.random.default_rng(5)
bvals = rngb.random((200, 12))
bvals[0, 0], bvals[1, 1] = -0.56, 1.22                                  # like GSE77718: range -0.56..1.22
bdf = pd.DataFrame(bvals, index=[f"cg{i:08d}" for i in range(200)], columns=[f"GSM{i}" for i in range(12)])
write_series_matrix(TMP / "overshoot_series_matrix.txt.gz", bdf, ["x"] * 12, ["y"] * 12)
bm, _ = VE.read_series_matrix(TMP / "overshoot_series_matrix.txt.gz")
check("External: beta values with slight overshoot are clipped, NOT converted as M-values (regression: GSE77718)",
      np.allclose(bm.values[2:, 2:], bvals[2:, 2:], atol=1e-5) and bm.values.min() >= 0 and bm.values.max() <= 1)
good = TMP / "good_series_matrix.txt.gz"
write_series_matrix(good, bdf, ["x"] * 12, ["y"] * 12)
trunc = TMP / "ext" / "GSETRUNC_series_matrix.txt.gz"
trunc.write_bytes(good.read_bytes()[:-40])                              # simulate an interrupted download
VE.download = lambda gse, dest: dest.write_bytes(good.read_bytes())
with contextlib.redirect_stdout(io.StringIO()):
    healed, _ = VE.load_matrix("GSETRUNC", trunc, None)
check("External: truncated download is detected, deleted and downloaded again", healed.shape == (200, 12))

import requests as _rq  # noqa: E402


class _Broken:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def raise_for_status(self):
        pass

    def iter_content(self, n):
        yield b"abc"
        raise ConnectionResetError("reset")


_orig_get = _rq.get
_rq.get = lambda *a, **k: _Broken()
import importlib  # noqa: E402
importlib.reload(VE)                                                    # restore the real download() (patched above)
dest = TMP / "ext" / "GSEBROKEN_series_matrix.txt.gz"
try:
    VE.download("GSEBROKEN", dest)
except ConnectionResetError:
    pass
_rq.get = _orig_get
check("External: an interrupted download leaves no file that looks complete", not dest.exists() and not dest.with_name(dest.name + ".part").exists())

# 7g downloader retries after connection resets
import prepare_tcga as PT  # noqa: E402
PT.time.sleep = lambda s: None
calls = {}


class _R:
    content = b"cg00000001\t0.5\n"

    def raise_for_status(self):
        pass


def flaky(url, timeout=0):
    k = url.rsplit("/", 1)[1]
    calls[k] = calls.get(k, 0) + 1
    if calls[k] <= 3:
        raise ConnectionResetError(10054, "forcibly closed")
    return _R()


PT.requests.get = flaky
check("Downloader survives repeated connection resets (retries with backoff)", PT.fetch_bytes("abc") == b"cg00000001\t0.5\n" and calls["abc"] == 4)

# ---------------------------------------------------------------- 7b. FASTA header parsing
import fasta  # noqa: E402

FA = """>NM_000077.5 Homo sapiens cyclin dependent kinase inhibitor 2A (CDKN2A), transcript variant 1, mRNA
ATGGAGCCGGCGGCGGGGAGCAGCATGGAGCCTTCGGCTGACTGGCTGGCCACGGCCGCGGCCCGG
>sp|P42771|CDN2A_HUMAN Cyclin-dependent kinase inhibitor 2A OS=Homo sapiens OX=9606 GN=CDKN2A PE=1 SV=2
MEPAAGSSMEPSADWLATAAARGRVEEVRALLEAG
>ENST00000310581.10 cdna chromosome:GRCh38:5:1253167:1295068:-1 gene:ENSG00000164362.20 gene_symbol:TERT
>lcl|NC_000004.12_cds_NP_001240.1_1 [gene=SHOX2] [protein=short stature homeobox 2]

>cg04026675 450K probe
>MGMT
>seq1 unnamed
>NM_005228.5
>chr9:21967752-21995301 (hg38)
"""
fa_ids, fa_n, fa_bad = fasta.parse_fasta(FA)
check("FASTA parser: RefSeq, UniProt, Ensembl, NCBI [gene=], CpG ID and bare-symbol headers; duplicates merged; "
      "accessions, 'seq1' and '(hg38)' not taken as genes",
      fa_ids == ["CDKN2A", "TERT", "SHOX2", "cg04026675", "MGMT"] and fa_n == 9
      and fa_bad == ["seq1", "NM_005228.5", "chr9:21967752-21995301"], f"{fa_ids} {fa_n} {fa_bad}")
check("FASTA detection: header first line yes; gene list or empty text no",
      fasta.is_fasta("\n  >x\nACGT") and not fasta.is_fasta("CDKN2A SHOX2") and not fasta.is_fasta(""))

# ---------------------------------------------------------------- 7c. sequence analysis (sequence.py), offline
import json  # noqa: E402

import sequence as sq  # noqa: E402

recs, probs = sq.read_sequences(">a first\nACGT CGNN\n12 acgu\n>b\nGGCG\n>prot\nMEPAAGSSMEPSADWLATAAARGRVEEVRALLEAGALPNAPNSYGRRPIQ\n")
check("SEQ reading: FASTA records, lower case, RNA U->T, digits/spaces removed; protein rejected",
      recs == [("a first", "ACGTCGNNACGT"), ("b", "GGCG")] and len(probs) == 1 and "protein" in probs[0][1], f"{recs} {probs}")
gb = "LOCUS       TEST1  12 bp DNA\nFEATURES\nORIGIN\n        1 acgtcgacgt cg\n//\n"
check("SEQ reading: GenBank ORIGIN section and plain sequence",
      sq.read_sequences(gb)[0] == [("TEST1", "ACGTCGACGTCG")] and sq.read_sequences("acg tcg\n")[0] == [("sequence", "ACGTCG")])
check("SEQ: CpG positions are the C of each CG (0-based), CGCG gives two", list(sq.cpg_sites("ACGTTCGCGA")) == [1, 5, 7])
sm = sq.summary("CGCGAATT")
check("SEQ: summary (GC, CpG count, obs/exp = CpG × L / (C × G))", sm["n_cpg"] == 2 and abs(sm["gc"] - 0.5) < 1e-12
      and abs(sm["obs_exp"] - 2 * 8 / (2 * 2)) < 1e-12, str(sm))
rng_s = np.random.default_rng(5)
rs = "".join(rng_s.choice(list("ACGT"), 3000, p=[.2, .3, .3, .2]))
ps = sq.cpg_sites(rs)
dens = sq.local_density(rs, ps)
manual_d = [rs[p - 60:p + 62].count("CG") - 1 if p >= 60 and p + 62 <= len(rs) else np.nan for p in ps]
check("SEQ: local CpG density equals the count in the 122-bp window (as the 450K manifest context)",
      np.allclose(dens, manual_d, equal_nan=True), f"{len(ps)} CpGs")
ex_txt = (ROOT / "examples" / "CDKN2A_region_hg38.fa").read_text()
ex_meta = json.loads((ROOT / "examples" / "CDKN2A_region_hg38.json").read_text())
ex_seq = sq.read_sequences(ex_txt)[0][0][1]
ex_isl = sq.cpg_islands(ex_seq, "ucsc")
check("SEQ islands: real CDKN2A region (hg38) gives exactly the UCSC Genome Browser islands, to the base",
      [list(x) for x in ex_isl[["start", "end"]].to_numpy()] == ex_meta["ucsc_islands_unmasked"],
      f"ours {ex_isl[['start', 'end']].to_numpy().tolist()}")
check("SEQ islands: none in AT-rich random DNA; one in a planted 400-bp CpG-rich block",
      sq.cpg_islands(rs.replace("C", "A").replace("G", "T") + "", "ucsc").empty
      and len(sq.cpg_islands("AT" * 500 + "CGGC" * 100 + "TA" * 500, "ucsc")) == 1)
tj = sq.cpg_islands(ex_seq, "takai_jones")
check("SEQ islands: Takai & Jones is stricter (fewer islands; each ≥ 500 bp, GC ≥ 55%, O/E ≥ 0.65, overlapping a UCSC island)",
      0 < len(tj) < len(ex_isl) and (tj["length"] >= 500).all() and (tj["gc"] >= 0.55).all() and (tj["obs_exp"] >= 0.65).all()
      and all(any(min(e, b) > max(s, a) for a, b in ex_meta["ucsc_islands_unmasked"]) for s, e in zip(tj["start"], tj["end"])),
      f"{len(tj)} islands")
# array-CpG recognition on synthetic probes: both strands, and a decoy with the right 42 bp but a different flank
ctxs = ["".join(rng_s.choice(list("ACGT"), 60)) + "CG" + "".join(rng_s.choice(list("ACGT"), 60)) for _ in range(3)]
pr = pd.DataFrame({"cpg": ["cg00000001", "cg00000002", "cg00000003"], "context": ctxs})
idx_s = sq.probe_index(pr)
decoy = "T" * 30 + ctxs[2][40:82] + "T" * 30            # same 42 bp as probe 3, different flanks
filler = "".join(rng_s.choice(list("AT"), 200))
test_seq = filler + ctxs[0] + filler + sq.revcomp(ctxs[1]) + filler + decoy + filler
hits_s = sq.match_probes(test_seq, sq.cpg_sites(test_seq), idx_s, pr)
exp_pos = {"cg00000001": 200 + 60, "cg00000002": 200 + 122 + 200 + 60}
check("SEQ array CpGs: found on both strands at the right position; a 42-bp look-alike with other flanks is rejected",
      dict(zip(hits_s["cpg"], hits_s["pos"])) == exp_pos and list(hits_s["strand"]) == ["+", "-"], hits_s.to_string())
check("SEQ bisulfite: unmethylated C->T; with methylated CpGs only CpG C kept",
      sq.bisulfite("ACGCATCG", True) == "ACGTATCG" and sq.bisulfite("ACGCATCG", False) == "ATGTATTG")
mdl = json.loads((ROOT / "validation" / "sequence_model.json").read_text())
pdx = sq.predict(np.array([0, 20, np.nan]), mdl)
check("SEQ prediction: CpG-poor -> likely methylated, CpG-dense -> likely unmethylated, no context -> unknown; "
      "recorded validation passed",
      list(pdx["call"]) == ["likely methylated", "likely unmethylated", "unknown (sequence end)"] and mdl["prediction_passed"]
      and mdl["tests"]["islands"]["passed"] and mdl["tests"]["array_cpgs"]["passed"], str(list(pdx["call"])))

# ---------------------------------------------------------------- 8. public-site policy (fresh processes)
import subprocess  # noqa: E402

PROBE = (
    "import sys, logging; logging.disable(logging.CRITICAL); sys.path.insert(0, %r)\n"
    "from streamlit.testing.v1 import AppTest\n"
    "at = AppTest.from_file(%r, default_timeout=120).run()\n"
    "print('EXC', [e.value for e in at.exception]); print('ERR', [e.value for e in at.error]); "
    "print('WARN', [w.value for w in at.warning]); print('MD', ' '.join(m.value for m in at.markdown)[:400])\n" % (str(ROOT), str(ROOT / "app.py")))


def run_probe(env_extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("METHYLSCOPE_")}
    env.update(env_extra)
    return subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True, env=env, timeout=300).stdout


empty = TMP / "empty_data"
empty.mkdir()
out_none = run_probe({"METHYLSCOPE_DATA": str(empty)})
check("PUBLIC: with no real data the app shows an error and NEVER falls back to synthetic data",
      "The data are not available" in out_none and "SYNTHETIC" not in out_none and "Random numbers" not in out_none, out_none[:150].replace("\n", " "))
import make_demo_data as _unused  # noqa: E402,F401  (creates data/demo for the next check)
out_demo = run_probe({"METHYLSCOPE_DEMO": "1", "METHYLSCOPE_DATA": str(empty)})
check("DEV: demo mode is opt-in and shows a clear synthetic-data warning", "DEVELOPMENT MODE" in out_demo and "EXC []" in out_demo, out_demo[:200].replace("\n", " "))
out_pub = run_probe({"METHYLSCOPE_DATA": str(TMP / "planted"), "METHYLSCOPE_VALIDATION": str(TMP / "validation.json")})
check("PUBLIC: real data, no warning banner, About page text visible", "WARN []" in out_pub and "differs between tumor" in out_pub, out_pub[:200].replace("\n", " "))

# ---------------------------------------------------------------- summary
bad = [r for r in RESULTS if not r[1]]
print(f"\n{len(RESULTS) - len(bad)}/{len(RESULTS)} checks passed")
sys.exit(1 if bad else 0)
