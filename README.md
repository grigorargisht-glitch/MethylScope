# MethylScope – cancer DNA methylation explorer (prototype)

Open-source Streamlit app to compare DNA methylation of genes in tumor vs normal tissue across TCGA cancer types
(Illumina 450K, hg38).

## Features
- **Explorer**: gene/CpG search → box plot, methylation along the gene, sample heatmap, distribution, CpG table (CSV).
- **Pan-cancer**: one gene across all cancer types (Δβ bar chart + box plots).
- **Gene list**: paste or upload your own genes → heatmap across cancers, volcano plot, results table (CSV).
- **Survival**: Kaplan–Meier, log-rank test and hazard ratio by methylation level.

## Run
    pip install -r requirements.txt
    python make_demo_data.py          # SYNTHETIC demo data (6 fake cancer types)
    streamlit run app.py

## Use real TCGA data
    python prepare_tcga.py --projects LUAD LUSC BRCA COAD     # choose any TCGA codes, or: --projects all
    streamlit run app.py              # automatically uses data/tcga when present

Notes: downloads come from the NCI GDC (open access). 'all' means tens of GB and many hours; start small.
Already-built cancer types are skipped on re-run. Set METHYLSCOPE_DATA to use another data folder.
If you built data with the earlier lung-only version (data/tcga_lung), re-run the command above.

## Limitations
No adjustment for tumor purity, age, smoking or batch effects. Some cancers have few/no normal samples.
Research use only. Cite TCGA and the GDC.
