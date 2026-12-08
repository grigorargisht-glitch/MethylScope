"""Validate many cancer types against the candidate cohorts in validation/cohorts.json.

Step A - look at the labels of every candidate cohort (downloads GEO files; takes a while):
    python run_validation.py --labels                 (add --only GSE76938 GSE69914 to pick some)
  -> prints a report and saves validation/label_report.txt. Send it to the developer, who sets the label regexes.
Step B - run the validated tests for cohorts marked "confirmed": true whose TCGA cancer types you have built:
    python run_validation.py --run
  -> results are stored in validation/validation.json and decide which cancers the app shows.
Prerequisite: python prepare_tcga.py --projects BRCA COAD READ PRAD ...   (the TCGA side)"""
import argparse
import json
import logging
import sys
from pathlib import Path

logging.disable(logging.CRITICAL)
import validate_external as VE  # noqa: E402
import validation  # noqa: E402

COHORTS = Path(__file__).parent / "validation" / "cohorts.json"


def labels_report(c, data):
    path = Path(__file__).parent / "data" / "external" / f"{c['gse']}_series_matrix.txt.gz"
    mat, smp = VE.load_matrix(c["gse"], path, set(data.load_annotation()["cpg"]))
    smp["group"] = VE.assign_groups(smp)
    lines = [f"=== {c['gse']} (for TCGA {'+'.join(c['cancers'])}); expected tumor {c['expect_tumor']}, normal {c['expect_normal']} ===",
             f"samples: {mat.shape[1]}, probes: {len(mat):,}", "default classification: " + str(smp["group"].value_counts(dropna=False).to_dict()),
             "label fields with few distinct values:"] + (VE.summarize_labels(smp) or ["  (none)"])
    for g in ("Tumor", "Normal", None):
        sub = smp[smp["group"].isna()] if g is None else smp[smp["group"] == g]
        lines.append(f"examples of {g or 'UNCLASSIFIED'}:")
        lines += ["   " + t[:170] for t in sub["text"].head(3)]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    import data
    cohorts = [c for c in json.loads(COHORTS.read_text())["cohorts"] if not a.only or c["gse"] in a.only]
    have = set(data.projects())
    if a.labels:
        out = []
        for c in cohorts:
            try:
                txt = labels_report(c, data)
            except Exception as e:  # keep going if one download fails
                txt = f"=== {c['gse']} === FAILED: {e}"
            print(txt + "\n")
            out.append(txt)
        rep = Path(__file__).parent / "validation" / "label_report.txt"
        rep.write_text("\n\n".join(out), encoding="utf-8")
        print("Saved", rep)
    if a.run:
        for c in cohorts:
            if not c.get("confirmed"):
                print(f"skip {c['gse']}: label regexes not confirmed yet")
                continue
            if not set(c["cancers"]) <= have:
                print(f"skip {c['gse']}: TCGA data missing for {sorted(set(c['cancers']) - have)} (run prepare_tcga.py)")
                continue
            argv = ["--gse", c["gse"], "--cancer", *c["cancers"], "--normal-regex", c["normal_regex"], "--tumor-regex", c["tumor_regex"],
                    "--expect-tumor", *map(str, c["expect_tumor"]), "--expect-normal", *map(str, c["expect_normal"]), "--record",
                    "--note", c.get("notes", "")]
            if c.get("subtype_regex"):
                argv += ["--subtype-regex", c["subtype_regex"]]
            print(f"\n######## {c['gse']} ########")
            try:
                VE.main(argv)
            except SystemExit as e:
                print("stopped:", e)
        print("\n=== Validation registry ===")
        for p in data.projects():
            print(f"  {p:6s} {validation.status(p)}")
    if not (a.labels or a.run):
        ap.print_help()


if __name__ == "__main__":
    main()
