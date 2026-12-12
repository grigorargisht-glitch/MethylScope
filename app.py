import os
import re

import numpy as np
import pandas as pd
import streamlit as st

import data
import fasta
import plots
import sequence
import stats
import validation

APP_NAME = os.environ.get("APP_NAME", "LocusLabus")
PAGES = ["About", "Explorer", "Compare cancers", "Gene list", "Your sequence", "Validation", "Methods"]
ENTRY = re.compile(r"^[A-Z0-9][A-Z0-9._@-]{0,29}$")   # accepted gene symbols / CpG IDs (nothing else is ever displayed back)

st.set_page_config(page_title=APP_NAME, page_icon="🧬", layout="wide")
st.markdown("<style>.block-container{padding-top:2rem;max-width:1200px}</style>", unsafe_allow_html=True)

if not data.has_any_data():
    st.title(f"🧬 {APP_NAME}")
    st.error("The data are not available right now. Please try again later.")
    st.caption("Administrator: data folder not found (see DEPLOY.md).")
    st.stop()

projects = data.visible_projects()
hidden = [p for p in data.projects() if p not in projects]
if not projects:
    st.title(f"🧬 {APP_NAME}")
    st.error("No cancer type has passed external validation yet, so nothing can be shown.")
    st.caption("Administrator: run run_validation.py --run (see README, 'Validation').")
    st.stop()

# ---- session state: defaults, and keep values of widgets that are not on the current page
st.session_state.setdefault("query", "CDKN2A")
st.session_state.setdefault("promoter_only", True)
st.session_state.setdefault("min_delta", 0.10)
st.session_state.setdefault("gl_text", "")
if st.session_state.get("project") not in projects:
    st.session_state["project"] = projects[0]
st.session_state.setdefault("gl_cancers", list(projects))
st.session_state["gl_cancers"] = [p for p in st.session_state["gl_cancers"] if p in projects]
for _k in ("query", "project", "promoter_only", "min_delta", "gl_text", "gl_cancers"):
    st.session_state[_k] = st.session_state[_k]      # stops Streamlit from dropping the value while its page is not shown


def safe(q, n=60):
    """User text made safe for display in markdown / file names."""
    return re.sub(r"[^A-Za-z0-9._@,; -]", "", q)[:n].strip()


def fname(q):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", q)[:40].strip("_") or "query"


def validation_caption(project):
    if data.is_demo():
        return "Demo data: not validated."
    ev = validation.evidence(project)
    if not ev:
        return "NOT externally validated."
    parts = [f"{e['gse']} ({'tumor vs normal' if e['mode'] == 'tumor_vs_normal' else 'tumor levels only'}"
             + (f", pooled with {'+'.join(c for c in e['cancers'] if c != project)}" if len(e["cancers"]) > 1 else "") + ")" for e in ev]
    return "Externally validated against: " + "; ".join(parts) + ". See the Validation page."


def fmt_table(df):
    return df.style.format({"Δβ": "{:+.2f}", "p-value": "{:.2g}", "FDR": "{:.2g}", "mean β tumor": "{:.2f}",
                            "mean β normal": "{:.2f}", "% tumors β>0.3": "{:.0%}", "% normals β>0.3": "{:.0%}"}, na_rep="–")


def goto(page, **state):
    st.session_state.update(state)
    st.session_state["page"] = page


def search_bar(with_cancer):
    with st.container(border=True):
        cols = st.columns([3, 3, 3] if with_cancer else [4, 4])
        cols[0].text_input("Gene or CpG", key="query",
                           help="Gene symbol (e.g. CDKN2A, SHOX2), or one or more CpG IDs separated by commas "
                                "(e.g. cg04026675, cg13601799)")
        if with_cancer:
            cols[1].selectbox("Cancer type", projects, format_func=data.label, key="project")
        cols[-1].checkbox("Promoter CpGs only (within ±1.5 kb of a TSS)", key="promoter_only")


# ================================================================ About
def page_about():
    st.markdown("### See how DNA methylation of a gene differs between tumor and normal tissue")
    st.markdown("Search a gene or CpG site, or upload your own list of genes, and compare tumor with normal tissue across "
                "cancer types using public TCGA data. **A cancer type is shown only after its results were confirmed in an "
                "independent study.**")
    c1, c2, c3, c4 = st.columns(4)
    with c1.container(border=True):
        st.markdown("#### Explorer")
        st.write("Search a gene or CpG IDs in one cancer type: box plots, a map along the gene, a sample heatmap and a CpG table.")
        st.button("Open the Explorer", on_click=goto, args=("Explorer",), key="b_ex")
    with c2.container(border=True):
        st.markdown("#### Compare cancers")
        st.write("See one gene across all available cancer types: where a difference is present and how large it is.")
        st.button("Compare cancer types", on_click=goto, args=("Compare cancers",), key="b_cmp")
    with c3.container(border=True):
        st.markdown("#### Your gene list")
        st.write("Paste or upload up to 500 genes or CpG IDs (text or FASTA): heatmap across cancers, volcano plot, downloadable table.")
        st.button("Analyse a gene list", on_click=goto, args=("Gene list",), key="b_gl")
    with c4.container(border=True):
        st.markdown("#### Your sequence")
        st.write("Upload a DNA sequence: CpG sites, CpG islands, expected methylation, and real TCGA data for array CpGs.")
        st.button("Analyse a sequence", on_click=goto, args=("Your sequence",), key="b_seq")
    first = "LUSC" if "LUSC" in projects else projects[0]
    st.button(f"Try an example: CDKN2A in {data.label(first)}", on_click=goto, args=("Explorer",),
              kwargs={"query": "CDKN2A", "project": first, "promoter_only": True}, key="b_example")

    st.markdown("### What is DNA methylation?")
    st.write("DNA methylation is a chemical mark added to cytosines, mostly at CpG sites. When it builds up in the promoter "
             "of a gene, the gene is often switched off. Many cancers gain or lose methylation at specific genes compared "
             "with normal tissue. Each measurement is a **beta value** from 0 (not methylated) to 1 (fully methylated).")

    st.markdown("### Data")
    st.write("Illumina 450K methylation arrays from The Cancer Genome Atlas (TCGA), obtained from the NCI Genomic Data Commons "
             "(genome build hg38). Probe annotation: Zhou lab, GENCODE v41. Cancer types currently available:")
    rows = []
    for p in projects:
        s = data.analysis_samples(p)
        rows.append({"Code": p, "Cancer type": data.CANCER_NAMES.get(p, p), "Tumor samples": int((s["group"] == "Tumor").sum()),
                     "Normal samples": int((s["group"] == "Normal").sum()),
                     "Confirmed in an independent study": "tumor vs normal" if data.cancer_status(p) == "full" else "tumor levels only"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("More cancer types are added once their results have been confirmed. Details: Validation page.")

    st.markdown("### How to read the results")
    st.markdown("- **Δβ** = mean methylation in tumor − mean in normal. 0.10 means 10 percentage points higher in tumor.\n"
                "- **FDR** = significance corrected for testing many CpGs. With hundreds of samples even tiny differences become "
                "significant, so a CpG is called hyper- or hypomethylated only if FDR < 0.05 **and** |Δβ| ≥ 0.10 (adjustable).\n"
                "- **% β>0.3** = share of samples that are clearly methylated. Many genes are methylated in only some tumors, "
                "so the average can understate them.")

    st.markdown("### What this app does not do")
    st.markdown("- It does **not** analyse your own genome or methylation files, and does not measure methylation in your "
                "samples. You provide gene names, CpG IDs or a DNA sequence; measured values come from the public TCGA "
                "data, and for a sequence the app predicts only the *typical* methylation in normal tissue.\n"
                "- It is **not** a diagnostic tool and gives no medical advice.\n"
                "- It does not adjust for tumor purity, age, smoking or batch effects.\n"
                "- Cancer types that were not confirmed independently are not shown.")


# ================================================================ Explorer
def page_explorer():
    search_bar(True)
    query, project, promoter_only = st.session_state["query"], st.session_state["project"], st.session_state["promoter_only"]
    st.caption(validation_caption(project))
    if data.cancer_status(project) == "tumor_only":
        st.info("Only tumor methylation levels are externally validated for this cancer type, so tumor-vs-normal "
                "comparisons are not shown.")
    if not data.is_demo() and data.cancer_status(project) == "none":
        st.error("This cancer type is NOT externally validated (development mode). Do not rely on these results.")
    hits = data.find_cpgs(query, promoter_only)
    samples = data.analysis_samples(project)
    betas = data.get_betas(project, tuple(hits["cpg"])) if len(hits) else pd.DataFrame()
    wanted = data.parse_cpgs(query)
    if wanted and len(hits) < len(set(wanted)):
        st.warning("Not found in this dataset (no gene annotation or not on the array): "
                   + ", ".join(sorted(set(wanted) - set(hits["cpg"]))))
    if hits.empty or betas.empty:
        st.info("No CpGs found for this search in this cancer type. Try another gene symbol, untick "
                "'Promoter CpGs only', or enter a CpG ID.")
        return
    res, n_t, n_n = stats.compare(betas, samples)
    res = res.join(hits.set_index("cpg")[["genes", "chrom", "pos", "cgi"]]).sort_values("pos")
    if n_n < stats.MIN_N:
        st.info(f"{project} has {n_n} normal samples, so tumor-vs-normal tests are not possible. Showing tumor values only.")
    min_delta = st.slider("Minimum |Δβ| to call a CpG meaningful", 0.0, 0.5, step=0.05, key="min_delta",
                          help="With many samples even tiny differences are 'significant'. Δβ of 0.1 = 10 percentage points.")
    sig = res["fdr"] < 0.05
    res["call"] = np.where(~res["fdr"].notna(), "–", np.where(sig & (res["delta"] >= min_delta), "Hyper in tumor",
                           np.where(sig & (res["delta"] <= -min_delta), "Hypo in tumor", "Not meaningful")))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("CpGs", len(res))
    c2.metric("Tumor samples", n_t)
    c3.metric("Normal samples", n_n)
    meaningful = res[res["call"].isin(["Hyper in tumor", "Hypo in tumor"])]
    if res["p"].notna().any():
        if len(meaningful):
            big = meaningful.loc[meaningful["delta"].abs().idxmax()]
            c4.metric("Largest meaningful Δβ", f"{big['delta']:+.2f}", help=f"{big.name}, FDR = {big['fdr']:.2g}")
        else:
            c4.metric("Largest meaningful Δβ", "none", help=f"No CpG with FDR < 0.05 and |Δβ| ≥ {min_delta}")
    else:
        c4.metric("Mean β in tumor", f"{res['mean_tumor'].mean():.2f}")
    if {"Hyper in tumor", "Hypo in tumor"} <= set(res["call"]):
        st.warning("CpGs of this gene change in **opposite directions** (some hyper-, some hypomethylated). "
                   "A gene-level average would hide this, so look at the individual CpGs ('Along the gene' tab and table).")
    t1, t2, t3, t4 = st.tabs(["Box plot", "Along the gene", "Sample heatmap", "Distribution"])
    with t1:
        choice = st.selectbox("Show", ["Mean across selected CpGs"] + list(res.index))
        vals = betas.mean(axis=0) if choice.startswith("Mean") else betas.loc[choice]
        st.plotly_chart(plots.box_fig(vals, samples), width="stretch")
    with t2:
        st.caption("Mean methylation of each CpG, ordered by genomic position (hg38). Shows which part of the gene is affected.")
        st.plotly_chart(plots.track_fig(res), width="stretch")
    with t3:
        st.caption("Each column is a sample, each row a CpG. Up to 80 samples per group are shown (evenly spaced after "
                   "sorting by mean methylation).")
        st.plotly_chart(plots.heatmap_fig(betas, samples, res.index), width="stretch")
    with t4:
        st.plotly_chart(plots.hist_fig(betas.mean(axis=0), samples), width="stretch")
    st.subheader("CpG table")
    res["genes"] = res["genes"].map(lambda g: ";".join(x for x in g.split(";") if not x.startswith("ENSG")) or g)
    show = res.rename(columns={"delta": "Δβ", "p": "p-value", "fdr": "FDR", "mean_tumor": "mean β tumor",
                               "mean_normal": "mean β normal", "call": "Call",
                               "frac_tumor": "% tumors β>0.3", "frac_normal": "% normals β>0.3"})
    show = show[["genes", "mean β tumor", "mean β normal", "Δβ", "p-value", "FDR", "Call", "% tumors β>0.3",
                 "% normals β>0.3", "cgi", "chrom", "pos"]]
    if show["cgi"].isin(["NA", ""]).all():
        show = show.drop(columns="cgi")
    show.index.name = "CpG"
    st.dataframe(fmt_table(show), width="stretch")
    st.download_button("Download CSV", show.to_csv(), f"{fname(query)}_{project}_methylation.csv", "text/csv")


# ================================================================ Compare cancers
def page_compare():
    search_bar(False)
    query, promoter_only = st.session_state["query"], st.session_state["promoter_only"]
    st.write(f"How does `{safe(query) or '…'}` differ between tumor and normal across the {len(projects)} available cancer type(s)?")
    key = (query.strip().upper(), promoter_only, tuple(projects))
    if st.button("Compare across cancer types"):
        rows, longs = [], []
        prog = st.progress(0.0)
        for i, p in enumerate(projects):
            score = data.query_scores(p, query, promoter_only)
            prog.progress((i + 1) / len(projects))
            if score is None:
                continue
            smp = data.analysis_samples(p)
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


# ================================================================ Gene list
def parse_entries(text):
    seen, ok, bad = set(), [], []
    for tok in re.split(r"[\s,;]+", text.upper()):
        tok = tok.strip("\"'")
        if tok and tok not in seen:
            seen.add(tok)
            (ok if ENTRY.match(tok) else bad).append(tok)
    return ok, bad


def page_gene_list():
    st.write("Check **your own list of genes** across cancer types. Lists are processed in your browser session and are not "
             "saved by the app. (Results come from public TCGA data; your own genome or methylation files are not analysed.)")
    left, right = st.columns(2)
    left.text_area("Paste gene symbols and/or CpG IDs (separated by spaces, commas or new lines), or FASTA records",
                   key="gl_text", height=170, placeholder="e.g. CDKN2A SHOX2 cg04026675 cg13601799")
    left.button("Use an example list", on_click=lambda: st.session_state.update(gl_text="CDKN2A SHOX2 HOXA9 MGMT APC CDH1"))
    up = right.file_uploader("…or upload a .txt / .csv / .tsv file with gene symbols or CpG IDs, or a FASTA file (max 2 MB)",
                             type=["txt", "csv", "tsv"] + fasta.FASTA_EXTENSIONS,
                             help="FASTA: genes are read from the record headers, e.g. '>NM_000077.5 ... (CDKN2A), mRNA', "
                                  "'GN=CDKN2A' (UniProt), 'gene_symbol:CDKN2A' (Ensembl), '[gene=CDKN2A]', '>CDKN2A' or "
                                  "'>cg04026675'. The sequences themselves are not analysed.")
    chosen = st.multiselect("Cancer types", projects, format_func=data.label, key="gl_cancers")
    st.checkbox("Promoter CpGs only (within ±1.5 kb of a TSS)", key="promoter_only")
    promoter_only = st.session_state["promoter_only"]
    sources = [st.session_state["gl_text"], up.getvalue()[:2_000_000].decode("utf-8", errors="ignore") if up else ""]
    fa_records, fa_unnamed = 0, []
    for i, src in enumerate(sources):
        if fasta.is_fasta(src):          # FASTA: use the gene / CpG named in each header, ignore the sequence lines
            ids, n, unnamed = fasta.parse_fasta(src)
            sources[i], fa_records, fa_unnamed = " ".join(ids), fa_records + n, fa_unnamed + unnamed
    genes, bad = parse_entries(" ".join(sources))
    if len(genes) > 500:
        st.warning("Only the first 500 entries are analysed.")
        genes = genes[:500]
    cpg_in = [g.lower() for g in genes if re.fullmatch(r"CG\d+", g)]
    genes_only = [g for g in genes if not re.fullmatch(r"CG\d+", g)]
    st.caption(f"{len(genes)} unique entries read: {len(genes_only)} genes, {len(cpg_in)} CpG IDs. "
               "Genes are averaged over their CpGs; CpG IDs are analysed individually.")
    if fa_records:
        st.caption(f"FASTA: {fa_records} records read; genes and CpG IDs were taken from the headers (sequences are not "
                   "analysed here; use the 'Your sequence' page for that).")
    if fa_unnamed:
        st.caption(f"{len(fa_unnamed)} FASTA records ignored (no gene symbol or CpG ID found in the header):")
        st.code(", ".join(safe(h, 40) for h in fa_unnamed[:10]) + (" …" if len(fa_unnamed) > 10 else ""), language=None)
    if bad:
        st.caption(f"{len(bad)} entries ignored (not a valid gene symbol or CpG ID):")
        st.code(", ".join(bad[:10]) + (" …" if len(bad) > 10 else ""), language=None)

    if st.button("Analyse gene list", disabled=not (genes and chosen)):
        known = data.genes_available(promoter_only)
        have_cpg = set(data.load_annotation()["cpg"])
        found = [g for g in genes_only if g in known]
        found_cpg = [c for c in cpg_in if c in have_cpg]
        missing = [g for g in genes_only if g not in known] + [c for c in cpg_in if c not in have_cpg]
        rows = []
        prog = st.progress(0.0)
        for i, p in enumerate(chosen):
            parts = []
            if found:
                parts.append(data.gene_matrix(p, tuple(found), promoter_only))
            if found_cpg:
                parts.append(data.get_betas(p, tuple(found_cpg)))
            mat = pd.concat([m for m in parts if len(m)]) if any(len(m) for m in parts) else pd.DataFrame()
            if len(mat):
                res, nt, nn = stats.compare(mat, data.analysis_samples(p))
                res = res.reset_index(names="gene")
                res["cancer"], res["n_tumor"], res["n_normal"] = p, nt, nn
                rows.append(res)
            prog.progress((i + 1) / len(chosen))
        prog.empty()
        st.session_state["gl"] = (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(), missing)

    if "gl" in st.session_state:
        long, missing = st.session_state["gl"]
        if missing:
            st.warning(f"{len(missing)} entries not found (unknown gene, no promoter CpGs, or CpG without gene annotation): "
                       f"{', '.join(missing[:30])}" + (" …" if len(missing) > 30 else ""))
        if long.empty or long["delta"].notna().sum() == 0:
            st.info("No tumor-vs-normal results for these genes and cancer types.")
            return
        piv_d = long.pivot(index="gene", columns="cancer", values="delta")
        piv_f = long.pivot(index="gene", columns="cancer", values="fdr").reindex_like(piv_d)
        if len(piv_d) > 60:
            keep = piv_d.abs().max(axis=1).sort_values(ascending=False).index[:60]
            piv_d, piv_f = piv_d.loc[keep], piv_f.loc[keep]
            st.caption("Heatmap shows the 60 entries with the largest |Δβ|; the table has all of them.")
        st.subheader("Δβ (tumor − normal) per gene and cancer type")
        st.caption("● = FDR < 0.05. Blank cells: no normal samples or gene not measured.")
        st.plotly_chart(plots.gene_heatmap(piv_d, piv_f), width="stretch")
        vc = sorted(long.dropna(subset=["fdr"])["cancer"].unique())
        if vc:
            pick = st.selectbox("Volcano plot for", vc, format_func=data.label)
            st.plotly_chart(plots.volcano(long[long["cancer"] == pick]), width="stretch")
        st.subheader("All results")
        tab = long.sort_values("fdr")[["gene", "cancer", "delta", "mean_tumor", "mean_normal", "p", "fdr", "n_tumor", "n_normal"]]
        st.dataframe(tab.rename(columns={"delta": "Δβ", "p": "p-value", "fdr": "FDR"}).style.format(
            {"Δβ": "{:+.2f}", "p-value": "{:.2g}", "FDR": "{:.2g}", "mean_tumor": "{:.2f}", "mean_normal": "{:.2f}"},
            na_rep="–"), hide_index=True, width="stretch")
        st.download_button("Download all results (CSV)", tab.to_csv(index=False), "gene_list_methylation.csv", "text/csv")


# ================================================================ Your sequence
SEQ_TYPES = ["fa", "fasta", "fas", "fna", "ffn", "frn", "seq", "txt", "gb", "gbk", "genbank", "embl"]


@st.cache_data(show_spinner="Analysing the sequence…", max_entries=8)
def analyse_sequence(seq: str, method: str):
    pos = sequence.cpg_sites(seq)
    islands = sequence.cpg_islands(seq, method)
    in_island = np.zeros(len(pos), bool)
    for a, b in zip(islands["start"], islands["end"]):
        in_island |= (pos >= a) & (pos < b)
    cpgs = pd.DataFrame({"pos": pos, "other_cpgs_within_60bp": sequence.local_density(seq, pos), "in_island": in_island})
    lookup = data.probe_lookup()
    probes = sequence.match_probes(seq, pos, lookup[1], lookup[0]) if lookup else None
    return sequence.summary(seq), sequence.window_profile(seq), islands, cpgs, probes


def page_sequence():
    st.write("Upload or paste **your own DNA sequence**. The app finds every CpG site (where DNA methylation happens in "
             "human cells), CpG islands, and the CpGs that are measured on the 450K array, so you can see their real "
             "tumor and normal methylation in TCGA. For each CpG it gives the **expected** methylation in normal tissue "
             "from its DNA neighbourhood.")
    st.info("A DNA sequence does not show whether a site *is* methylated in a person: that needs bisulfite sequencing or a "
            "methylation array. The expected methylation here is a probability learned from TCGA normal lung tissue and "
            "checked on an independent cohort (see 'How reliable is this?' below).", icon="ℹ️")
    st.session_state.setdefault("seq_text", "")
    left, right = st.columns(2)
    left.text_area("Paste a DNA sequence (FASTA, GenBank, or plain A/C/G/T)", key="seq_text", height=150,
                   placeholder=">my_region\nGGCGCGGCGGCGGGGAGCAGCATGGAGCCGGCGGCGGGG…")
    left.button("Use an example: CDKN2A/CDKN2B region (hg38, 32 kb)",
                on_click=lambda: st.session_state.update(seq_text=data.EXAMPLE_FASTA.read_text()))
    up = right.file_uploader("…or upload a file (max 2 MB)", type=SEQ_TYPES, key="seq_file",
                             help="FASTA (.fa, .fasta, .fna …), GenBank (.gb, .gbk) or EMBL flat files, or a plain text "
                                  "sequence. RNA (U) is read as DNA; ambiguity codes (R, Y, …) count as N.")
    method_label = right.radio("CpG-island definition", list(sequence.ISLAND_METHODS), key="seq_method")
    text = up.getvalue().decode("utf-8", errors="ignore") if up else st.session_state["seq_text"]
    if not text.strip():
        return
    records, problems = sequence.read_sequences(text)
    for name, why in problems:
        st.warning(f"Record '{safe(name, 40)}' not analysed: {why}.")
    if not records:
        return
    if len(records) > 1:
        names = [f"{i + 1}. {safe(n, 50)} ({len(s):,} bp)" for i, (n, s) in enumerate(records)]
        k = names.index(st.selectbox(f"{len(records)} sequences found: choose one", names))
    else:
        k = 0
    name, seq = records[k]
    if len(seq) < 2 * sequence.CONTEXT + 2:
        st.warning(f"The sequence is only {len(seq)} bp long. CpG sites are listed, but the expected methylation needs "
                   f"{sequence.CONTEXT} bp on both sides of a CpG, and CpG islands are at least 200 bp.")
    summ, profile, islands, cpgs, probes = analyse_sequence(seq, sequence.ISLAND_METHODS[method_label])
    model = data.sequence_model()
    predicted = bool(model and model.get("prediction_passed"))
    if predicted:
        cpgs = pd.concat([cpgs, sequence.predict(cpgs["other_cpgs_within_60bp"].to_numpy(), model)], axis=1)
    else:
        cpgs["call"] = "not predicted"
    if probes is not None and len(probes):
        cpgs = cpgs.merge(probes[["pos", "cpg"]].rename(columns={"cpg": "array_cpg"}), on="pos", how="left")
    else:
        cpgs["array_cpg"] = np.nan

    st.subheader(safe(name, 80) or "Your sequence")
    c = st.columns(6)
    c[0].metric("Length", f"{summ['length']:,} bp", help=f"{summ['n_N']:,} unknown bases (N)" if summ["n_N"] else None)
    c[1].metric("GC content", f"{summ['gc']:.0%}" if summ["n_bases"] else "–")
    c[2].metric("CpG sites", f"{summ['n_cpg']:,}", help=f"{summ['cpg_per_100bp']:.1f} per 100 bp" if summ["n_bases"] else None)
    c[3].metric("CpG obs/exp", f"{summ['obs_exp']:.2f}",
                help="Observed CpGs ÷ expected from the C and G content. The human genome as a whole is about 0.2–0.25 "
                     "(methylated CpGs mutate to TpG over evolution); CpG islands are above 0.6.")
    c[4].metric("CpG islands", len(islands))
    c[5].metric("Array CpGs", "–" if probes is None else len(probes),
                help="CpGs measured on the Illumina 450K array, recognised by their genomic context")
    if summ["n_bases"]:
        oe = summ["obs_exp"]
        st.caption("Overall CpG obs/exp " + (f"{oe:.2f} is typical of CpG-depleted bulk DNA, which is mostly methylated "
                   "in human tissues." if oe < 0.4 else f"{oe:.2f} is high: island-like DNA, usually unmethylated in "
                   "normal tissue." if oe >= 0.6 else f"{oe:.2f} is between bulk DNA (~0.2) and CpG islands (≥0.6)."))
    st.plotly_chart(plots.sequence_fig(profile, islands, cpgs, probes if probes is not None else pd.DataFrame(), len(seq)),
                    width="stretch")
    st.caption("Top: GC content and CpG observed/expected in 200-bp windows; dotted lines are the island thresholds "
               "(GC 50%, obs/exp 0.6). Bottom: CpG islands, each CpG coloured by its expected methylation in normal "
               "tissue, and CpGs measured on the 450K array.")

    t1, t2, t3, t4 = st.tabs(["CpG sites", "CpG islands", "Array CpGs: real TCGA data", "Bisulfite conversion"])
    with t1:
        if predicted:
            counts = cpgs["call"].value_counts()
            st.write(f"Expected in normal tissue: **{counts.get('likely methylated', 0):,}** likely methylated, "
                     f"**{counts.get('likely unmethylated', 0):,}** likely unmethylated, "
                     f"**{counts.get('uncertain', 0):,}** uncertain"
                     + (f", {counts.get('unknown (sequence end)', 0):,} too close to the sequence end" if counts.get('unknown (sequence end)', 0) else "") + ".")
        else:
            st.warning("Expected methylation is not shown: the prediction has not passed its validation "
                       "(run prepare_sequence.py).")
        show = cpgs.rename(columns={"pos": "Position", "other_cpgs_within_60bp": "Other CpGs within 60 bp",
                                    "in_island": "In CpG island", "call": "Expected (normal tissue)",
                                    "p_methylated": "P(β > 0.7)", "p_unmethylated": "P(β < 0.3)",
                                    "median_beta": "Typical β", "array_cpg": "450K array CpG"})
        st.dataframe(show.style.format({"P(β > 0.7)": "{:.0%}", "P(β < 0.3)": "{:.0%}", "Typical β": "{:.2f}",
                                        "Other CpGs within 60 bp": "{:.0f}"}, na_rep="–"),
                     hide_index=True, width="stretch", height=320)
        st.download_button("Download CpG table (CSV)", show.to_csv(index=False), f"{fname(name)}_cpg_sites.csv", "text/csv")
        st.caption("Positions are 0-based (first base = 0) and give the C of each CpG on the strand you supplied; the same "
                   "CpG on the other strand is the G at position + 1.")
    with t2:
        if islands.empty:
            st.info("No CpG island in this sequence with the chosen definition.")
        else:
            isl = islands.rename(columns={"start": "Start", "end": "End", "length": "Length (bp)", "gc": "GC",
                                          "obs_exp": "CpG obs/exp", "n_cpg": "CpGs"})
            st.dataframe(isl.style.format({"GC": "{:.0%}", "CpG obs/exp": "{:.2f}"}), hide_index=True, width="stretch")
            st.download_button("Download islands (CSV)", isl.to_csv(index=False), f"{fname(name)}_cpg_islands.csv", "text/csv")
        st.caption("CpG islands are CpG-rich stretches, often at gene promoters. In normal cells most are unmethylated; "
                   "methylation of a promoter island usually silences the gene, and this is common in cancer "
                   "(e.g. CDKN2A, MLH1, MGMT).")
    with t3:
        page_sequence_array(probes)
    with t4:
        st.write("Bisulfite treatment turns unmethylated C into U (read as T) and leaves methylated C unchanged. These are "
                 "the converted versions of the strand you supplied, as used for designing methylation-specific PCR or "
                 "bisulfite-sequencing primers.")
        b1, b2 = st.columns(2)
        b1.download_button("If every CpG is methylated (FASTA)",
                           f">{fname(name)}_bisulfite_CpG_methylated\n{sequence.bisulfite(seq, True)}\n",
                           f"{fname(name)}_bisulfite_methylated.fa", "text/plain")
        b2.download_button("If nothing is methylated (FASTA)",
                           f">{fname(name)}_bisulfite_unmethylated\n{sequence.bisulfite(seq, False)}\n",
                           f"{fname(name)}_bisulfite_unmethylated.fa", "text/plain")
        st.code(sequence.bisulfite(seq[:120], True) + ("…" if len(seq) > 120 else ""), language=None)
        st.caption("Preview (first 120 bp, CpGs assumed methylated). Only the supplied strand is converted; the other "
                   "strand gives a different, non-complementary sequence after bisulfite treatment.")

    with st.expander("How reliable is this?"):
        if model:
            h, e = model["tests"]["heldout"], model["tests"]["external"]
            isl_t, arr_t = model["tests"]["islands"], model["tests"]["array_cpgs"]
            st.markdown(
                f"- **CpG sites, GC content, obs/exp:** exact counts.\n"
                f"- **CpG islands (UCSC method):** compared with the UCSC Genome Browser CpG-island track on "
                f"{isl_t.get('n_regions', '?')} human gene regions: {isl_t.get('recall', 0):.0%} of UCSC islands found, "
                f"{isl_t.get('identical_to_the_base', '?')} of {isl_t.get('ucsc_islands', '?')} identical to the base.\n"
                f"- **Array CpGs:** recognised only if up to 122 bp of genomic context match exactly; on the same regions "
                f"{arr_t.get('recall', 0):.1%} of array CpGs were found and none at a wrong place. Your sequence must be "
                f"human; a SNP or sequencing error next to a CpG can prevent a match.\n"
                f"- **Expected methylation:** learned from {model['n_normal_tcga']} TCGA normal {model['tissue']} samples "
                f"({model['n_probes']:,} CpGs). On chromosomes held out from learning it separated unmethylated from "
                f"methylated CpGs with AUC {h['auc']:.2f}; in an independent cohort ({e['gse']}, {e['n_normal']} normal "
                f"samples) AUC {e['auc']:.2f}, predicted probabilities within {e['max_calibration_error']:.2f} of what "
                f"was observed. Of the CpGs it called, {e['called_methylated_with_beta_gt_0.5']:.0%} ('methylated') and "
                f"{e['called_unmethylated_with_beta_lt_0.5']:.0%} ('unmethylated') were right; "
                f"{1 - e['share_called']:.0%} were left 'uncertain'.\n"
                f"- **Limits:** this is the typical state in normal {model['tissue']} tissue, not your sample. CpG-poor "
                f"DNA varies more between tissues than islands do; cancers often methylate islands (see the array CpGs "
                f"tab for real tumor data). The 450K CpGs used for learning over-represent promoters and genes.")
        else:
            st.write("The validation results (validation/sequence_model.json) are missing.")


def page_sequence_array(probes):
    if probes is None:
        st.info("The probe index is not installed on this server (administrator: run prepare_sequence.py).")
        return
    if probes.empty:
        st.info("None of the CpGs in this sequence is measured on the 450K array (or the sequence is not human).")
        return
    ann = data.load_annotation().set_index("cpg")
    have = [c for c in probes["cpg"] if c in ann.index]
    st.write(f"**{len(probes)}** CpGs in your sequence are on the 450K array; {len(have)} have data in this app. "
             f"Their real methylation in tumor and normal tissue (validated cancer types only):")
    if not have:
        return
    if len(have) > 1000:
        st.caption("Showing the first 1,000.")
        have = have[:1000]
    min_delta = st.session_state["min_delta"]
    rows = []
    for p in projects:
        betas = data.get_betas(p, tuple(have))
        if betas.empty:
            continue
        res, nt, nn = stats.compare(betas, data.analysis_samples(p))
        res["cancer"], res["n_tumor"], res["n_normal"] = p, nt, nn
        rows.append(res.reset_index(names="cpg"))
    if not rows:
        st.info("No data for these CpGs in the available cancer types.")
        return
    long = pd.concat(rows, ignore_index=True).merge(probes[["cpg", "pos"]], on="cpg")
    sig = long["fdr"] < 0.05
    long["Call"] = np.where(long["fdr"].isna(), "–", np.where(sig & (long["delta"] >= min_delta), "Hyper in tumor",
                            np.where(sig & (long["delta"] <= -min_delta), "Hypo in tumor", "Not meaningful")))
    long["genes"] = ann.loc[long["cpg"], "genes"].fillna("").map(
        lambda g: ";".join(x for x in g.split(";") if x and not x.startswith("ENSG"))).to_numpy()
    tab = long.sort_values(["pos", "cancer"])[["pos", "cpg", "genes", "cancer", "mean_normal", "mean_tumor", "delta",
                                               "fdr", "Call", "n_normal", "n_tumor"]]
    tab = tab.rename(columns={"pos": "Position", "cpg": "CpG", "cancer": "Cancer", "mean_normal": "mean β normal",
                              "mean_tumor": "mean β tumor", "delta": "Δβ", "fdr": "FDR"})
    st.dataframe(fmt_table(tab), hide_index=True, width="stretch", height=320)
    st.caption(f"Call: FDR < 0.05 and |Δβ| ≥ {min_delta:.2f} (threshold set in the Explorer). Only externally validated "
               "cancer types are shown; where only tumor levels are validated, normal values are hidden (Validation page).")
    c1, c2 = st.columns(2)
    c1.download_button("Download (CSV)", tab.to_csv(index=False), "sequence_array_cpgs.csv", "text/csv")
    c2.button("Open these CpGs in the Explorer", on_click=goto, args=("Explorer",),
              kwargs={"query": ", ".join(have[:50]), "promoter_only": False})


# ================================================================ Validation
def page_validation():
    st.markdown("""
**Rule:** a cancer type is shown only if its results have been checked against an **independent cohort** (not TCGA).
Features that cannot be checked are not offered.

**Tests** (criteria fixed in advance; heuristics):
- *Tumor vs normal:* over probes with a clear TCGA difference (|Δβ| ≥ 0.10) the external Δβ correlates ≥ 0.70 (Spearman),
  and ≥ 90% of strong TCGA hits (FDR < 0.05, |Δβ| ≥ 0.20) go the same direction. Needs ≥ 8 external normal samples.
- *Tumor levels only* (cohort without normals): per-probe mean β correlates ≥ 0.90 with a median difference ≤ 0.05.
In that case only tumor values are shown for the cancer type.
""")
    rows = []
    for e in validation.load():
        m = e["metrics"]
        key = (f"ρ = {m['spearman_mid']:.2f} over {m['n_mid']:,} probes; {m['sign_agree']:.0%} of {m['n_strong']:,} strong hits same direction; slope {m['slope']:.2f}"
               if e["mode"] == "tumor_vs_normal" else
               f"ρ = {m['spearman_mean']:.2f} over {m['n_probes']:,} probes; median |difference| {m['median_abs_diff']:.3f}")
        rows.append({"Cohort": e["gse"], "TCGA types": "+".join(e["cancers"]),
                     "Test": "tumor vs normal" if e["mode"] == "tumor_vs_normal" else "tumor levels only",
                     "External tumor / normal": f"{e['n_tumor_ext']} / {e['n_normal_ext']}", "Key result": key,
                     "Result": "PASS" if e["passed"] else "FAIL", "Date": e["date"], "Note": e.get("note", "")})
    st.subheader("Validation runs")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch") if rows else st.info("No validation runs recorded yet.")
    st.subheader("Status of each cancer type")
    label = {"full": "Validated: tumor vs normal", "tumor_only": "Validated: tumor levels only", "none": "Not validated – not shown"}
    st.dataframe(pd.DataFrame([{"Cancer type": data.label(p), "Status": label[data.cancer_status(p)]} for p in data.projects()]),
                 hide_index=True, width="stretch")
    st.caption("What is NOT covered: only the cancer types listed above were tested; no adjustment for tumor purity; the external "
               "cohorts differ in processing and in the kind of 'normal' tissue from TCGA; passing means 'consistent with an "
               "independent study', not 'proven'.")

    st.subheader("Sequence analysis ('Your sequence' page)")
    model = data.sequence_model()
    if not model:
        st.info("Not run yet (prepare_sequence.py).")
        return
    t, c = model["tests"], model["criteria"]
    yn = lambda ok: "PASS" if ok else ("not run" if ok is None else "FAIL")  # noqa: E731
    rows = [
        {"Check": "Expected methylation: held-out chromosomes", "Against": f"TCGA normal {model['tissue']}, even chromosomes + X",
         "Criteria": f"AUC ≥ {c['auc_min']}, calibration error ≤ {c['calibration_error_max']}",
         "Result": f"AUC {t['heldout']['auc']:.3f}, error {t['heldout']['max_calibration_error']:.3f}", "": yn(t["heldout"]["passed"])},
        {"Check": "Expected methylation: independent cohort", "Against": f"{t['external']['gse']} ({t['external']['n_normal']} normal)",
         "Criteria": f"AUC ≥ {c['auc_min']}, calibration error ≤ {c['calibration_error_max']}",
         "Result": f"AUC {t['external']['auc']:.3f}, error {t['external']['max_calibration_error']:.3f}", "": yn(t["external"]["passed"])},
        {"Check": "CpG islands (UCSC method)", "Against": f"UCSC hg38 CpG-island track, {t['islands'].get('n_regions', '–')} gene regions",
         "Criteria": f"≥ {c['island_recall_min']:.0%} of UCSC islands found, ≥ {c.get('island_precision_min', 0):.0%} of ours confirmed",
         "Result": (f"{t['islands']['recall']:.0%} found, {t['islands']['share_of_ours_overlapping_ucsc']:.0%} confirmed, "
                    f"{t['islands']['identical_to_the_base']}/{t['islands']['ucsc_islands']} identical") if "recall" in t["islands"] else "–",
         "": yn(t["islands"]["passed"])},
        {"Check": "Recognising 450K array CpGs", "Against": "Array annotation (hg38 positions), same regions",
         "Criteria": f"≥ {c['array_cpg_recall_min']:.0%} found, none at a wrong position",
         "Result": (f"{t['array_cpgs']['found']}/{t['array_cpgs']['array_cpgs']} found, {t['array_cpgs']['wrong_position']} wrong")
         if "found" in t["array_cpgs"] else "–", "": yn(t["array_cpgs"]["passed"])},
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(f"Run {model['date']}. Criteria fixed before the results were seen, except the island check: a first "
               "sliding-window island finder called many extra small islands, so the UCSC algorithm was implemented "
               "and the criteria set before testing it on all regions. Expected methylation describes normal "
               f"{model['tissue']} tissue and is shown only if both of its checks pass.")


# ================================================================ Methods
def page_methods():
    st.markdown("""
### Data
- **TCGA** Illumina HumanMethylation450 arrays from the NCI Genomic Data Commons, processed by the GDC with the
  SeSAMe pipeline (genome build hg38), with matched normal tissue where TCGA has it.
- **Probe annotation:** Zhou lab HM450 hg38 manifest with GENCODE v41 genes (Zhou, Laird & Shen, NAR 2017).
- Sample groups: *Tumor* (primary tumor; blood for LAML; metastatic for SKCM) and *Normal* (solid tissue normal).

### Methods
- Gene value = mean beta over its CpGs (promoter = within ±1.5 kb of a transcription start site of any GENCODE transcript of that gene).
- Tumor vs normal: two-sided Mann–Whitney U test; Benjamini–Hochberg FDR. Δβ = mean tumor − mean normal. A CpG is called
  *meaningful* only if FDR < 0.05 **and** |Δβ| ≥ the chosen threshold (default 0.1), because with hundreds of samples tiny
  differences become "significant".
- Many cancers methylate a gene in only a subset of tumors, so the table also shows the % of samples with β > 0.3.

### Your sequence
- CpG sites: every C followed by G (0-based position of the C). CpG observed/expected = CpGs × length ÷ (C × G).
- CpG islands: UCSC Genome Browser algorithm (each CpG +17, other bases −1; maximal-scoring segments ≥ 200 bp with
  GC ≥ 50% and obs/exp > 0.6), or Takai & Jones (2002): 200-bp windows with GC ≥ 55% and obs/exp ≥ 0.65, islands ≥ 500 bp.
- Array CpGs: recognised by the 42 bp around the CpG and confirmed with up to 122 bp of context from the Illumina
  450K manifest (either strand); their tumor/normal values are the TCGA data used everywhere in the app.
- Expected methylation: the number of other CpGs within 60 bp predicts how methylated a CpG typically is
  (CpG-dense DNA is protected from methylation; Bird 1986, Weber et al. 2007). Probabilities of β < 0.3 and β > 0.7 per
  density class come from TCGA normal lung; a call is made when one state has probability ≥ 0.6, otherwise 'uncertain'.

### Limitations
- Positions are 0-based hg38 coordinates (add 1 for UCSC/1-based).
- No adjustment for **tumor purity, cell-type mixture, age, sex, smoking or batch effects**.
- Some cancers have few or no normal samples, so no test is possible.
- Normal tissue is often adjacent to the tumor and may not be fully healthy.
- Associations are exploratory and not proof of cause. **Not for clinical use.**

### Citing
Please cite TCGA and the NCI GDC, Zhou, Laird & Shen (2017, Nucleic Acids Research) for the probe annotation, and the
validation cohorts listed on the Validation page.
""")


# ================================================================ main
st.markdown(f"# 🧬 {APP_NAME}")
if data.is_demo():
    st.warning("**DEVELOPMENT MODE – SYNTHETIC DEMO DATA.** Random numbers with no biological meaning.", icon="⚠️")
page = st.segmented_control("Navigation", PAGES, key="page", default="About", label_visibility="collapsed") or "About"
{"About": page_about, "Explorer": page_explorer, "Compare cancers": page_compare, "Gene list": page_gene_list,
 "Your sequence": page_sequence, "Validation": page_validation, "Methods": page_methods}[page]()
st.divider()
st.caption("Research use only — not for diagnosis or treatment decisions. Data: TCGA via the NCI Genomic Data Commons; "
           "probe annotation: Zhou, Laird & Shen (2017).")
