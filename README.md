# MethylScope – lung cancer methylation explorer (prototype)

Open-source Streamlit app to compare DNA methylation in tumor vs normal lung tissue (TCGA-LUAD / TCGA-LUSC, Illumina 450K, hg38).

## Run it
    pip install -r requirements.txt
    python make_demo_data.py      # SYNTHETIC demo data (skip if data/demo exists)
    streamlit run app.py

## Use real TCGA data
    python prepare_tcga.py        # downloads open-access GDC files, builds data/tcga_lung/*.parquet
    streamlit run app.py          # automatically uses the real data

## Notes / limitations
- Demo data is random and has no biological meaning.
- Tests are Mann–Whitney U with BH-FDR; no adjustment for tumor purity, age, smoking or batch effects.
- Research use only. Not for diagnosis or treatment decisions.
- Data: NCI GDC / TCGA (open access). Cite the TCGA and GDC when publishing.
