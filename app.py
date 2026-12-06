import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.stats import false_discovery_control, mannwhitneyu

import data

st.set_page_config(page_title="MethylScope – Lung", page_icon="🧬", layout="wide")
COLORS = {"Normal": "#6BA8A0", "Tumor": "#0F766E"}

st.title("MethylScope · Lung cancer methylation explorer")
st.caption("Compare tumor vs normal lung tissue for a gene or CpG site. Research use only — not for diagnosis.")

if data.is_demo():
    st.warning("**SYNTHETIC DEMO DATA** – random numbers with no biological meaning. "
               "Run `python prepare_tcga.py` to load real TCGA-LUAD/LUSC data.", icon="⚠️")

with st.sidebar:
    st.header("Search")
    query = st.text_input("Gene or CpG", value="CDKN2A", help="e.g. CDKN2A, SHOX2, or a CpG ID like cg00000001")
    cancer = st.selectbox("Cancer type", ["Both (LUAD + LUSC)", "LUAD – adenocarcinoma", "LUSC – squamous cell"])
    promoter_only = st.checkbox("Promoter CpGs only (TSS −1500 to +500)", value=True)

project = {"Both (LUAD + LUSC)": None, "LUAD – adenocarcinoma": "LUAD", "LUSC – squamous cell": "LUSC"}[cancer]
hits = data.find_cpgs(query, promoter_only)
if hits.empty:
    st.info("No CpGs found. Try another gene symbol, untick 'Promoter only', or enter a CpG ID.")
    st.stop()

samples = data.load_samples()
if project:
    samples = samples[samples["project"] == project]
betas = data.get_betas(tuple(hits["cpg"]))
betas = betas[[c for c in samples.index if c in betas.columns]]
tumor_ids = samples.index[samples["group"] == "Tumor"]
normal_ids = samples.index[samples["group"] == "Normal"]
tumor_ids = [s for s in tumor_ids if s in betas.columns]
normal_ids = [s for s in normal_ids if s in betas.columns]

rows = []
for cpg, r in betas.iterrows():
    t, n = r[tumor_ids].dropna(), r[normal_ids].dropna()
    p = mannwhitneyu(t, n).pvalue if len(t) > 2 and len(n) > 2 else np.nan
    rows.append({"CpG": cpg, "Mean β tumor": t.mean(), "Mean β normal": n.mean(),
                 "Δβ": t.mean() - n.mean(), "p-value": p})
res = pd.DataFrame(rows)
ok = res["p-value"].notna()
res["FDR"] = np.nan
if ok.any():
    res.loc[ok, "FDR"] = false_discovery_control(res.loc[ok, "p-value"].values, method="bh")
res = res.merge(hits[["cpg", "genes", "chrom", "pos", "cgi"]].rename(columns={"cpg": "CpG"}), on="CpG")
res = res.sort_values("p-value")

c1, c2, c3, c4 = st.columns(4)
c1.metric("CpGs", len(res))
c2.metric("Tumor samples", len(tumor_ids))
c3.metric("Normal samples", len(normal_ids))
best = res.iloc[0]
c4.metric("Top CpG Δβ", f"{best['Δβ']:+.2f}", help=f"{best['CpG']}, FDR={best['FDR']:.2g}")

left, right = st.columns([3, 2])
with left:
    choice = st.selectbox("Plot", ["Mean across selected CpGs"] + list(res["CpG"]))
    vals = betas.mean(axis=0) if choice.startswith("Mean") else betas.loc[choice]
    plot_df = pd.DataFrame({"β": vals, "Group": samples["group"].reindex(vals.index)}).dropna()
    fig = px.box(plot_df, x="Group", y="β", color="Group", points="all", color_discrete_map=COLORS,
                 category_orders={"Group": ["Normal", "Tumor"]})
    fig.update_layout(yaxis_range=[0, 1], yaxis_title="Beta value (methylation)", xaxis_title=None,
                      showlegend=False, height=460, margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")
with right:
    st.subheader("CpGs")
    show = res[["CpG", "genes", "Δβ", "p-value", "FDR", "cgi"]]
    st.dataframe(show.style.format({"Δβ": "{:+.2f}", "p-value": "{:.2g}", "FDR": "{:.2g}"}),
                 hide_index=True, width="stretch", height=400)
    st.download_button("Download CSV", res.to_csv(index=False), f"{query}_methylation.csv", "text/csv")

st.caption("Tests: two-sided Mann–Whitney U, Benjamini–Hochberg FDR across the CpGs shown. "
           "Not adjusted for tumor purity, age, smoking or batch effects.")
