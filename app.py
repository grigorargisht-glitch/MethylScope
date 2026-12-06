import re

import numpy as np
import pandas as pd
import streamlit as st

import data
import plots
import stats
import survival

st.set_page_config(page_title="MethylScope", page_icon="🧬", layout="wide")
st.title("MethylScope · Cancer DNA methylation explorer")
st.caption("Explore DNA methylation of genes in tumor vs normal tissue across cancer types. "
           "Research use only — not for diagnosis or treatment decisions.")

if not data.has_any_data():
    st.error("No data found. Run `python make_demo_data.py` for demo data or `python prepare_tcga.py` for real TCGA data.")
    st.stop()
if data.is_demo():
    st.warning("**SYNTHETIC DEMO DATA** – random numbers with no biological meaning. "
               "Run `python prepare_tcga.py` to load real TCGA data.", icon="⚠️")

projects = data.projects()
with st.sidebar:
    st.header("Search")
    query = st.text_input("Gene or CpG", value="CDKN2A", help="Gene symbol (e.g. CDKN2A, SHOX2) or CpG ID (e.g. cg00000001)")
    project = st.selectbox("Cancer type", projects, format_func=data.label)
    promoter_only = st.checkbox("Promoter CpGs only (TSS −1500 to +500)", value=True)
    st.caption(f"{len(projects)} cancer types available")

tab_ex, tab_pan, tab_list, tab_surv, tab_about = st.tabs(
    ["Explorer", "Pan-cancer", "Gene list", "Survival", "About & methods"])


def fmt_table(df):
    return df.style.format({"Δβ": "{:+.2f}", "p-value": "{:.2g}", "FDR": "{:.2g}", "mean β tumor": "{:.2f}",
                            "mean β normal": "{:.2f}"}, na_rep="–")


# ---------------------------------------------------------------- Explorer
with tab_ex:
    hits = data.find_cpgs(query, promoter_only)
    samples = data.load_samples(project)
    betas = data.get_betas(project, tuple(hits["cpg"])) if len(hits) else pd.DataFrame()
    if hits.empty or betas.empty:
        st.info("No CpGs found for this search in this cancer type. Try another gene symbol, untick "
                "'Promoter CpGs only', or enter a CpG ID.")
    else:
        res, n_t, n_n = stats.compare(betas, samples)
        res = res.join(hits.set_index("cpg")[["genes", "chrom", "pos", "cgi"]]).sort_values("pos")
        if n_n < stats.MIN_N:
            st.info(f"{project} has {n_n} normal samples in TCGA, so tumor-vs-normal tests are not possible. "
                    "Showing tumor values only.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("CpGs", len(res))
        c2.metric("Tumor samples", n_t)
        c3.metric("Normal samples", n_n)
        if res["p"].notna().any():
            best = res.sort_values("p").iloc[0]
            c4.metric("Top CpG Δβ", f"{best['delta']:+.2f}", help=f"{best.name}, FDR = {best['fdr']:.2g}")
        else:
            c4.metric("Mean β in tumor", f"{res['mean_tumor'].mean():.2f}")

        t1, t2, t3, t4 = st.tabs(["Box plot", "Along the gene", "Sample heatmap", "Distribution"])
        with t1:
            choice = st.selectbox("Show", ["Mean across selected CpGs"] + list(res.index))
            vals = betas.mean(axis=0) if choice.startswith("Mean") else betas.loc[choice]
            st.plotly_chart(plots.box_fig(vals, samples), width="stretch")
        with t2:
            st.caption("Mean methylation of each CpG, ordered by genomic position (hg38). "
                       "Shows which part of the gene is affected.")
            st.plotly_chart(plots.track_fig(res), width="stretch")
        with t3:
            st.caption("Each column is a sample, each row a CpG. Samples are sorted by mean methylation within group.")
            st.plotly_chart(plots.heatmap_fig(betas, samples, res.index), width="stretch")
        with t4:
            vals = betas.mean(axis=0)
            st.plotly_chart(plots.hist_fig(vals, samples), width="stretch")

        st.subheader("CpG table")
        show = res.rename(columns={"delta": "Δβ", "p": "p-value", "fdr": "FDR", "mean_tumor": "mean β tumor",
                                   "mean_normal": "mean β normal"})
        show = show[["genes", "mean β tumor", "mean β normal", "Δβ", "p-value", "FDR", "cgi", "chrom", "pos"]]
        show.index.name = "CpG"
        st.dataframe(fmt_table(show), width="stretch")
        st.download_button("Download CSV", show.to_csv(), f"{query}_{project}_methylation.csv", "text/csv")

# ---------------------------------------------------------------- Pan-cancer
with tab_pan:
    st.write(f"How does **{query.strip() or '…'}** differ between tumor and normal across all {len(projects)} cancer types?")
    key = (query.strip().upper(), promoter_only)
    if st.button("Run across all cancer types"):
        rows, longs = [], []
        prog = st.progress(0.0)
        for i, p in enumerate(projects):
            score = data.query_scores(p, query, promoter_only)
            prog.progress((i + 1) / len(projects))
            if score is None:
                continue
            smp = data.load_samples(p)
            res, nt, nn = stats.compare(score.to_frame("x").T, smp)
            r = res.iloc[0]
            rows.append(dict(cancer=p, delta=r["delta"], mean_tumor=r["mean_tumor"], mean_normal=r["mean_normal"],
                             p=r["p"], fdr=np.nan, n_tumor=nt, n_normal=nn))
            if nn >= stats.MIN_N:
                longs.append(pd.DataFrame({"beta": score, "group": smp["group"].reindex(score.index), "cancer": p}))
        prog.empty()
        pan = pd.DataFrame(rows)
        if len(pan) and pan["p"].notna().any():  # FDR across cancer types
            from scipy.stats import false_discovery_control
            ok = pan["p"].notna()
            pan.loc[ok, "fdr"] = false_discovery_control(pan.loc[ok, "p"].values, method="bh")
        st.session_state["pan"] = (key, pan, pd.concat(longs) if longs else pd.DataFrame())
    saved = st.session_state.get("pan")
    if saved and saved[0] == key:
        _, pan, long = saved
        if pan.empty or pan["delta"].notna().sum() == 0:
            st.info("No tumor-vs-normal comparison available for this search.")
        else:
            st.subheader("Δβ (tumor − normal) by cancer type")
            st.plotly_chart(plots.pancancer_bar(pan), width="stretch")
            st.subheader("Beta values")
            st.plotly_chart(plots.pancancer_box(long), width="stretch")
        no_norm = pan[pan["n_normal"] < stats.MIN_N]["cancer"].tolist() if len(pan) else []
        if no_norm:
            st.caption("No usable normal samples (not shown in charts): " + ", ".join(no_norm))
        st.dataframe(pan.rename(columns={"delta": "Δβ", "p": "p-value", "fdr": "FDR"}).style.format(
            {"Δβ": "{:+.2f}", "p-value": "{:.2g}", "FDR": "{:.2g}", "mean_tumor": "{:.2f}", "mean_normal": "{:.2f}"},
            na_rep="–"), hide_index=True, width="stretch")


# ---------------------------------------------------------------- Gene list
def parse_genes(text: str):
    seen, out = set(), []
    for tok in re.split(r"[\s,;]+", text.upper()):
        tok = tok.strip("\"'")
        if tok and tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


with tab_list:
    st.write("Check **your own list of genes** across cancer types. Lists are processed in your browser session "
             "and are not saved on the server.")
    left, right = st.columns(2)
    text = left.text_area("Paste gene symbols (separated by spaces, commas or new lines)", height=170,
                          value="CDKN2A SHOX2 HOXA9 MGMT APC CDH1" if data.is_demo() else "",
                          placeholder="e.g. CDKN2A SHOX2 HOXA9")
    up = right.file_uploader("…or upload a .txt / .csv / .tsv file with gene symbols", type=["txt", "csv", "tsv"])
    chosen = st.multiselect("Cancer types", projects, default=projects, format_func=data.label)
    genes = parse_genes(text + " " + (up.read().decode("utf-8", errors="ignore") if up else ""))
    if len(genes) > 500:
        st.warning("Only the first 500 genes are analysed.")
        genes = genes[:500]
    st.caption(f"{len(genes)} unique genes read.")

    if st.button("Analyse gene list", disabled=not (genes and chosen)):
        known = data.genes_available(promoter_only)
        missing = [g for g in genes if g not in known]
        found = [g for g in genes if g in known]
        rows = []
        prog = st.progress(0.0)
        for i, p in enumerate(chosen):
            mat = data.gene_matrix(p, tuple(found), promoter_only)
            if len(mat):
                res, nt, nn = stats.compare(mat, data.load_samples(p))
                res = res.reset_index(names="gene")
                res["cancer"], res["n_tumor"], res["n_normal"] = p, nt, nn
                rows.append(res)
            prog.progress((i + 1) / len(chosen))
        prog.empty()
        st.session_state["gl"] = (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(), missing)

    if "gl" in st.session_state:
        long, missing = st.session_state["gl"]
        if missing:
            st.warning(f"{len(missing)} genes not found (or no promoter CpGs): {', '.join(missing[:30])}"
                       + (" …" if len(missing) > 30 else ""))
        if long.empty or long["delta"].notna().sum() == 0:
            st.info("No tumor-vs-normal results for these genes and cancer types.")
        else:
            piv_d = long.pivot(index="gene", columns="cancer", values="delta")
            piv_f = long.pivot(index="gene", columns="cancer", values="fdr").reindex_like(piv_d)
            if len(piv_d) > 60:
                keep = piv_d.abs().max(axis=1).sort_values(ascending=False).index[:60]
                piv_d, piv_f = piv_d.loc[keep], piv_f.loc[keep]
                st.caption("Heatmap shows the 60 genes with the largest |Δβ|; the table has all genes.")
            st.subheader("Δβ (tumor − normal) per gene and cancer type")
            st.caption("● = FDR < 0.05. Blank cells: no normal samples or gene not measured.")
            st.plotly_chart(plots.gene_heatmap(piv_d, piv_f), width="stretch")
            vc = sorted(long.dropna(subset=["fdr"])["cancer"].unique())
            if vc:
                pick = st.selectbox("Volcano plot for", vc, format_func=data.label)
                st.plotly_chart(plots.volcano(long[long["cancer"] == pick]), width="stretch")
            st.subheader("All results")
            tab = long.sort_values("fdr")[["gene", "cancer", "delta", "mean_tumor", "mean_normal", "p", "fdr",
                                           "n_tumor", "n_normal"]]
            st.dataframe(tab.rename(columns={"delta": "Δβ", "p": "p-value", "fdr": "FDR"}).style.format(
                {"Δβ": "{:+.2f}", "p-value": "{:.2g}", "FDR": "{:.2g}", "mean_tumor": "{:.2f}",
                 "mean_normal": "{:.2f}"}, na_rep="–"), hide_index=True, width="stretch")
            st.download_button("Download all results (CSV)", tab.to_csv(index=False), "gene_list_methylation.csv", "text/csv")

# ---------------------------------------------------------------- Survival
with tab_surv:
    st.write(f"Is methylation of **{query.strip() or '…'}** in **{data.label(project)}** tumors linked to overall survival?")
    clin = data.load_clinical(project)
    if clin is None:
        st.info("No clinical data for this cancer type. Re-run `prepare_tcga.py` to include it.")
    else:
        mode = st.radio("Group tumors by methylation", ["Median split", "Top vs bottom quartile"], horizontal=True)
        score = data.query_scores(project, query, promoter_only)
        if score is None:
            st.info("No CpGs found for this search in this cancer type.")
        else:
            df = survival.build(score, data.load_samples(project), clin, mode)
            if df.empty:
                st.info("Not enough patients with survival data.")
            else:
                s = survival.stats(df)
                m1, m2, m3 = st.columns(3)
                m1.metric("Log-rank p", f"{s['p']:.2g}" if pd.notna(s["p"]) else "–")
                m2.metric("Hazard ratio (High vs Low)", f"{s['hr']:.2f}" if pd.notna(s["hr"]) else "–",
                          help=f"95% CI {s['ci'][0]:.2f}–{s['ci'][1]:.2f}" if pd.notna(s["hr"]) else None)
                m3.metric("Patients (Low / High)", f"{s['n_low']} / {s['n_high']}")
                st.plotly_chart(plots.km_fig(df), width="stretch")
                st.caption("Kaplan–Meier curves. Unadjusted for age, stage or treatment; exploratory only.")

# ---------------------------------------------------------------- About
with tab_about:
    st.markdown("""
### What this tool shows
**DNA methylation** is a chemical mark on DNA (at CpG sites). In many cancers, gene promoters gain methylation
(often silencing tumor-suppressor genes) while other regions lose it. Values are **beta values**: 0 = unmethylated,
1 = fully methylated.

### Data
- **TCGA** open-access Illumina HumanMethylation450 arrays from the NCI Genomic Data Commons (genome build hg38),
  up to 33 cancer types, with matched normal tissue where TCGA has it.
- Sample groups: *Tumor* (primary tumor; blood for LAML; metastatic for SKCM) and *Normal* (solid tissue normal).
- Survival: overall survival from GDC clinical data.

### Methods
- Gene value = mean beta over its CpGs (promoter = −1500 to +500 bp from a transcription start site).
- Tumor vs normal: two-sided Mann–Whitney U test; Benjamini–Hochberg FDR. Δβ = mean tumor − mean normal.
- Survival: Kaplan–Meier, log-rank test, Cox hazard ratio (High vs Low methylation).

### Limitations
- No adjustment for **tumor purity, cell-type mixture, age, sex, smoking or batch effects**.
- Some cancers have few or no normal samples, so no test is possible.
- Normal tissue is often adjacent to the tumor and may not be fully healthy.
- Associations are exploratory and not proof of cause. **Not for clinical use.**

### Citing
Cite TCGA and the NCI GDC when using results. Code: open source (add your license).
""")
