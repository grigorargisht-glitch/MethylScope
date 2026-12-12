# LocusLabus – cancer DNA methylation explorer (prototype)

Open-source Streamlit app to compare DNA methylation of genes in tumor vs normal tissue across TCGA cancer types
(Illumina 450K, hg38). **Rule: a cancer type or result is offered only if it has been checked against an independent cohort.**

## Features
- **Explorer**: gene/CpG search → box plot, methylation along the gene, sample heatmap, distribution, CpG table (CSV).
  CpGs are *called* hyper/hypo only if FDR < 0.05 **and** |Δβ| ≥ a threshold you choose (default 0.1).
- **Pan-cancer**: one gene across validated cancer types.
- **Gene list**: paste/upload your own genes and/or CpG IDs, or a FASTA file (genes are read from the headers; sequences are not analysed) → heatmap across cancers, volcano plot, results table (CSV).
- **Your sequence**: upload or paste a DNA sequence (FASTA, GenBank/EMBL or plain) → every CpG site, CpG islands
  (UCSC Genome Browser algorithm, or Takai & Jones 2002), GC and CpG observed/expected profiles, the **expected**
  methylation of each CpG in normal tissue (from its local CpG density; validated, see below), the CpGs measured on the
  450K array with their real TCGA tumor/normal values, and bisulfite-converted sequences for primer design.
  A sequence cannot show whether a site *is* methylated in a person; the page says so.
- **Validation**: which cancer types were checked, against which cohort, with which result.
- Removed because they cannot be checked externally: survival analysis (see `experimental/`).

## Run
    pip install -r requirements.txt
    streamlit run app.py
The app opens on an **About** page (what it is, what it does and does not do), then Explorer, Compare cancers, Gene list, Validation, Methods.
It never shows synthetic data on its own: without real data it shows an error. For development only:
    python make_demo_data.py          # SYNTHETIC data
    $env:METHYLSCOPE_DEMO=1           # PowerShell (Linux/macOS: export METHYLSCOPE_DEMO=1); the app then shows a warning banner
    streamlit run app.py

## Use real TCGA data
    python prepare_tcga.py --projects LUAD LUSC BRCA COAD READ PRAD     # any TCGA codes, or: --projects all
    streamlit run app.py
GDC beta files contain only probe IDs and values; gene annotation (Zhou lab HM450 hg38, GENCODE v41) is downloaded once from
GitHub (or pass `--annotation FILE`). Downloads resume: finished cancer types are skipped; use `--threads 2` on flaky connections.
**Loaded cancer types stay hidden in the app until they are validated.**

## Sequence page setup
    python prepare_sequence.py      # once, after prepare_tcga.py; needs internet
Downloads the Illumina 450K manifest (~200 MB) into data/tcga/, writes data/tcga/probe_context.parquet, and runs the
checks below, writing validation/sequence_model.json. The page works without it (CpG sites and islands), but then shows
no array CpGs and no expected methylation.

| Check | Against | Result (2026-12-10) |
|---|---|---|
| Expected methylation, held-out chromosomes | TCGA normal lung (74), even chromosomes + X | AUC 0.83, calibration error 0.02 |
| Expected methylation, independent cohort | GSE56044 (12 normal lung) | AUC 0.82, calibration error 0.02 |
| CpG islands (UCSC method) | UCSC hg38 CpG-island track, 20 gene regions | 55/56 found, 54 identical to the base, 95% of ours confirmed |
| Recognising 450K CpGs | array annotation, same regions | 1030/1036 found, 0 at a wrong position |

## Validation
**Policy.** Results are shown only for cancer types whose tumor-vs-normal differences (or, if no normals exist externally,
tumor methylation levels) agree with an independent GEO cohort. Criteria were fixed in advance (they are heuristics):

| Test | Pass criteria |
|---|---|
| Tumor vs normal | Spearman ρ of Δβ ≥ 0.70 over probes with \|Δβ_TCGA\| ≥ 0.10; ≥ 90% of strong TCGA hits (FDR < 0.05, \|Δβ\| ≥ 0.20) same direction; ≥ 8 external normals |
| Tumor levels only | Spearman ρ of per-probe mean β ≥ 0.90 and median \|difference\| ≤ 0.05 (then only tumor values are shown) |

**Current status (live version: app → Validation tab; raw data: `validation/validation.json`)**

| Cohort | TCGA types | Test | Result |
|---|---|---|---|
| GSE56044 (124 lung carcinomas, 12 normal) | LUAD+LUSC pooled | tumor vs normal | PASS: ρ = 0.93 (17,954 probes), 100% of 4,514 strong hits same direction, 96.5% also significant, slope 0.88 |
| GSE39279 (122 squamous tumors; no normals in GEO) | LUSC | tumor levels only | PASS: ρ = 0.986 (87,646 probes), median \|difference\| 0.040 |

Not yet validated (hidden in the app): all other cancer types. Candidate cohorts are listed in `validation/cohorts.json`
(breast GSE69914/GSE60185, colorectal GSE77718/GSE48684, prostate GSE76938/GSE112047, kidney GSE61441, liver GSE56588/GSE77269,
lung adenocarcinoma GSE66836, pancreas GSE49149). Sample counts come from publications. Labels have been checked for GSE77718 (96 tumour + 96 normal) and GSE76938 (73 cancer + 63 benign); they are marked `confirmed` and ready to run once the TCGA side is built. The others still need `--labels`.

**Add a cancer type**
1. `python prepare_tcga.py --projects BRCA` (TCGA side).
2. `python run_validation.py --labels --only GSE69914` → look at the label report (`validation/label_report.txt`), then set
   `normal_regex`, `tumor_regex`, optional `subtype_regex` and `"confirmed": true` for that cohort in `validation/cohorts.json`.
3. `python run_validation.py --run --only GSE69914` → the result is recorded; if it passes the cancer appears in the app.
Manual run for one cohort: `python validate_external.py --gse GSE76938 --cancer PRAD --normal-regex ... --tumor-regex ... --expect-tumor 65 80 --expect-normal 55 70 --record`
(`--expect-*` aborts if the label regexes select an unexpected number of samples).

**What validation does NOT show**
- Only the listed cancer types were tested; agreement with one cohort is consistent-with, not proof.
- No adjustment for tumor purity, age, smoking or batch effects. External cohorts differ in processing (GDC SeSAMe vs authors'
  pipelines) and in the type of "normal" tissue.
- Small normal groups (e.g. 12) cannot confirm small effects: for CDKN2A in lung, two promoter CpGs went the same direction but
  were not significant in GSE56044.

## Deploy
See DEPLOY.md (checklist, Docker, HTTPS, Hugging Face Spaces, privacy notes).

## Tests
    python tests/validate.py       # 72 checks on simulated ground-truth data (statistics, calibration, end-to-end, policy, parsing)
    python check_data.py CDKN2A LUSC    # summary of your data and validation status
Research use only. Not for diagnosis or treatment decisions. Cite TCGA, the GDC and the validation cohorts you use.
