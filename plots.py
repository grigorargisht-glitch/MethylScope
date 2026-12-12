import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

COLORS = {"Normal": "#6BA8A0", "Tumor": "#0F766E"}
BETA_LABEL = "Methylation (beta value, 0–1)"


def box_fig(vals: pd.Series, samples: pd.DataFrame):
    df = pd.DataFrame({"β": vals, "Group": samples["group"].reindex(vals.index)}).dropna()
    fig = px.box(df, x="Group", y="β", color="Group", points="all", color_discrete_map=COLORS,
                 category_orders={"Group": ["Normal", "Tumor"]})
    fig.update_layout(yaxis_range=[0, 1], yaxis_title=BETA_LABEL, xaxis_title=None, showlegend=False,
                      height=460, margin=dict(t=20))
    return fig


def hist_fig(vals: pd.Series, samples: pd.DataFrame):
    df = pd.DataFrame({"β": vals, "Group": samples["group"].reindex(vals.index)}).dropna()
    fig = px.histogram(df, x="β", color="Group", barmode="overlay", opacity=0.65, nbins=30,
                       histnorm="percent", color_discrete_map=COLORS)
    fig.update_layout(xaxis_range=[0, 1], xaxis_title=BETA_LABEL, yaxis_title="% of samples", height=460,
                      margin=dict(t=20))
    return fig


def track_fig(res: pd.DataFrame):
    """Mean beta of each CpG along the genome (CpGs sorted by position)."""
    fig = go.Figure()
    for grp, col in (("Normal", "mean_normal"), ("Tumor", "mean_tumor")):
        if res[col].notna().any():
            fig.add_trace(go.Scatter(x=res["pos"], y=res[col], mode="lines+markers", name=grp,
                                     line=dict(color=COLORS[grp]), text=res.index,
                                     hovertemplate="%{text}<br>position %{x:,}<br>mean β %{y:.2f}<extra>" + grp + "</extra>"))
    chrom = res["chrom"].iloc[0] if len(res) else ""
    fig.update_layout(xaxis_title=f"Genomic position on {chrom}", yaxis_title="Mean beta", yaxis_range=[0, 1],
                      height=420, margin=dict(t=20))
    return fig


def heatmap_fig(betas: pd.DataFrame, samples: pd.DataFrame, cpg_order, max_per_group=80):
    g = samples["group"].reindex(betas.columns)
    cols, counts = [], {}
    for grp in ("Normal", "Tumor"):
        ids = sorted([c for c in betas.columns if g[c] == grp], key=lambda c: betas[c].mean())
        if len(ids) > max_per_group:
            ids = [ids[i] for i in np.linspace(0, len(ids) - 1, max_per_group).astype(int)]
        cols += ids
        counts[grp] = len(ids)
    z = betas.loc[list(cpg_order), cols]
    fig = go.Figure(go.Heatmap(z=z.values, x=list(range(len(cols))), y=list(z.index), zmin=0, zmax=1,
                               colorscale="Viridis", colorbar=dict(title="β"),
                               hovertemplate="%{y}<br>β %{z:.2f}<extra></extra>"))
    start = 0
    for grp in ("Normal", "Tumor"):
        if counts[grp]:
            fig.add_annotation(x=start + counts[grp] / 2 - 0.5, y=1.05, yref="paper", showarrow=False,
                               text=f"{grp} (n={counts[grp]} shown)")
            if grp == "Normal" and counts["Tumor"]:
                fig.add_vline(x=counts["Normal"] - 0.5, line_color="white", line_width=3)
            start += counts[grp]
    fig.update_layout(xaxis=dict(showticklabels=False, title="Samples (sorted by mean β within group)"),
                      yaxis=dict(type="category", autorange="reversed", title=None),
                      height=max(360, 28 * len(z) + 140), margin=dict(t=50))
    return fig


def pancancer_bar(df: pd.DataFrame):
    d = df.dropna(subset=["delta"]).sort_values("delta", ascending=False).copy()
    d["Status"] = np.where(d["fdr"] < 0.05, "Significant (FDR < 0.05)", "Not significant")
    fig = px.bar(d, x="cancer", y="delta", color="Status",
                 color_discrete_map={"Significant (FDR < 0.05)": "#0F766E", "Not significant": "#9AA7AD"},
                 hover_data={"fdr": ":.2g", "delta": ":+.2f"})
    fig.update_layout(yaxis_title="Δβ (tumor − normal)", xaxis_title=None, height=420, margin=dict(t=20))
    return fig


def pancancer_box(long: pd.DataFrame):
    fig = px.box(long, x="cancer", y="beta", color="group", color_discrete_map=COLORS,
                 category_orders={"group": ["Normal", "Tumor"]})
    fig.update_layout(yaxis_range=[0, 1], yaxis_title="Beta value", xaxis_title=None, legend_title=None,
                      height=460, margin=dict(t=20))
    return fig


def gene_heatmap(delta: pd.DataFrame, fdr: pd.DataFrame):
    stars = np.where(fdr.values < 0.05, "●", "")
    fig = go.Figure(go.Heatmap(z=delta.values, x=list(delta.columns), y=list(delta.index), zmid=0, zmin=-0.6,
                               zmax=0.6, colorscale="RdBu_r", text=stars, texttemplate="%{text}",
                               customdata=fdr.values, colorbar=dict(title="Δβ"),
                               hovertemplate="%{y} in %{x}<br>Δβ %{z:+.2f}<br>FDR %{customdata:.2g}<extra></extra>"))
    fig.update_layout(yaxis=dict(autorange="reversed", type="category"), xaxis=dict(type="category"),
                      height=max(340, 24 * len(delta) + 140), margin=dict(t=20))
    return fig


def volcano(df: pd.DataFrame, min_delta=0.1):
    d = df.dropna(subset=["delta", "fdr"]).copy()
    d["−log10 FDR"] = -np.log10(d["fdr"].clip(lower=1e-300))
    d["Class"] = "Not significant"
    d.loc[(d["fdr"] < 0.05) & (d["delta"] >= min_delta), "Class"] = "Hypermethylated in tumor"
    d.loc[(d["fdr"] < 0.05) & (d["delta"] <= -min_delta), "Class"] = "Hypomethylated in tumor"
    fig = px.scatter(d, x="delta", y="−log10 FDR", color="Class", hover_name="gene",
                     color_discrete_map={"Hypermethylated in tumor": "#B45309", "Hypomethylated in tumor": "#0F766E",
                                         "Not significant": "#9AA7AD"})
    fig.add_hline(y=-np.log10(0.05), line_dash="dash", line_color="#9AA7AD")
    fig.add_vline(x=min_delta, line_dash="dash", line_color="#9AA7AD")
    fig.add_vline(x=-min_delta, line_dash="dash", line_color="#9AA7AD")
    fig.update_layout(xaxis_title="Δβ (tumor − normal)", height=460, margin=dict(t=20), legend_title=None)
    return fig


CALL_COLORS = {"likely methylated": "#B45309", "likely unmethylated": "#0F766E", "uncertain": "#9AA7AD",
               "unknown (sequence end)": "#D5DCDF", "not predicted": "#9AA7AD"}


def sequence_fig(profile: pd.DataFrame, islands: pd.DataFrame, cpgs: pd.DataFrame, probes: pd.DataFrame, length: int):
    """Top: GC content and CpG observed/expected in sliding windows (with the island thresholds).
    Bottom: CpG islands, every CpG coloured by expected methylation, and CpGs measured on the 450K array."""
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.55, 0.45], vertical_spacing=0.06)
    if len(profile):
        fig.add_trace(go.Scatter(x=profile["pos"], y=profile["gc"], name="GC content", line=dict(color="#64748B"),
                                 hovertemplate="position %{x:,}<br>GC %{y:.0%}<extra></extra>"), row=1, col=1)
        fig.add_trace(go.Scatter(x=profile["pos"], y=profile["obs_exp"], name="CpG observed/expected",
                                 line=dict(color="#0F766E"),
                                 hovertemplate="position %{x:,}<br>CpG obs/exp %{y:.2f}<extra></extra>"), row=1, col=1)
        fig.add_hline(y=0.6, line_dash="dot", line_color="#0F766E", row=1, col=1)
        fig.add_hline(y=0.5, line_dash="dot", line_color="#64748B", row=1, col=1)
    for a, b in zip(islands.get("start", []), islands.get("end", [])):
        fig.add_shape(type="rect", x0=a, x1=b, y0=2.6, y1=3.4, fillcolor="#0F766E", opacity=0.35, line_width=0, row=2, col=1)
    if len(islands):
        fig.add_trace(go.Scatter(x=(islands["start"] + islands["end"]) / 2, y=[3] * len(islands), mode="markers",
                                 marker=dict(size=1, color="#0F766E"), name="CpG island", showlegend=False,
                                 customdata=np.c_[islands["start"], islands["end"], islands["length"]],
                                 hovertemplate="CpG island %{customdata[0]:,}–%{customdata[1]:,} "
                                               "(%{customdata[2]:,} bp)<extra></extra>"), row=2, col=1)
    for call, col in CALL_COLORS.items():
        d = cpgs[cpgs["call"] == call]
        if len(d):
            fig.add_trace(go.Scattergl(x=d["pos"], y=[2] * len(d), mode="markers", name=f"CpG: {call}",
                                       marker=dict(symbol="line-ns-open", size=14, color=col, line=dict(width=1.5)),
                                       hovertemplate="CpG at %{x:,}<extra>" + call + "</extra>"), row=2, col=1)
    if len(probes):
        fig.add_trace(go.Scatter(x=probes["pos"], y=[1] * len(probes), mode="markers", name="On the 450K array",
                                 marker=dict(symbol="diamond", size=8, color="#1F2937"), text=probes["cpg"],
                                 hovertemplate="%{text} at %{x:,}<extra>450K array CpG</extra>"), row=2, col=1)
    fig.update_yaxes(title_text="fraction / ratio", rangemode="tozero", row=1, col=1)
    fig.update_yaxes(tickvals=[1, 2, 3], ticktext=["Array CpGs", "CpG sites", "CpG islands"], range=[0.4, 3.6],
                     showgrid=False, row=2, col=1)
    fig.update_xaxes(title_text="Position in your sequence (bp)", range=[0, length], row=2, col=1)
    fig.update_layout(height=520, margin=dict(t=20), legend=dict(orientation="h", y=-0.25), hovermode="closest")
    return fig
