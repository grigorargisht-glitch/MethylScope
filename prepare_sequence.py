"""Build and validate everything the Sequence page needs. Run once (needs internet and the TCGA data):
    python prepare_sequence.py                       # LUAD+LUSC normal lung, external check on GSE56044
Steps
 1. Illumina 450K manifest (downloaded once to data/tcga/, or --manifest FILE): the 122-bp genomic context of every
    CpG probe -> data/tcga/probe_context.parquet (42-bp key for recognising array CpGs in a sequence, local CpG density).
 2. Calibration: how methylated is a CpG in NORMAL tissue, given the number of other CpGs within 60 bp?
    Measured on TCGA normal samples of --projects (mean β per probe).
 3. Tests, criteria fixed in advance (written before the results were seen; do not tune them afterwards):
    a. held-out chromosomes: calibrate on odd chromosomes, test on even ones + X
    b. independent cohort: normal samples of --gse (default GSE56044, 12 normal lung), using the full calibration
       pass for (a) and (b): AUC >= 0.75 for telling unmethylated (β<0.3) from methylated (β>0.7) CpGs by density,
                             and every density bin's predicted P(β<0.3) and P(β>0.7) within 0.10 of the observed share
    c. CpG-island finder (UCSC method) vs the UCSC Genome Browser unmasked CpG-island track (cpgIslandExtUnmasked)
       on 20 real hg38 gene regions: pass if >= 90% of UCSC islands are found (>= 50% of their length covered) AND
       >= 80% of our islands overlap a UCSC island. (Set after a first version, a sliding-window finder, called many
       extra small islands; the UCSC algorithm was then implemented and checked on 8 of these regions first.)
       Agreement with the repeat-masked track (cpgIslandExt) is reported but not judged.
    d. array-CpG recognition on the same regions: pass if >= 95% of annotated 450K CpGs in the regions are found,
       and none at a wrong position.
 4. Results -> validation/sequence_model.json. The app shows methylation predictions only if 3a and 3b pass, and
    flags islands / array CpGs as unvalidated if 3c / 3d fail.
"""
import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.stats import mannwhitneyu

import sequence as sq

ROOT = Path(__file__).parent
TCGA = ROOT / "data" / "tcga"
MANIFEST_URL = "https://webdata.illumina.com/downloads/productfiles/humanmethylation450/humanmethylation450_15017482_v1-2.csv"
UCSC = "https://api.genome.ucsc.edu/getData"
OUT = ROOT / "validation" / "sequence_model.json"

# fixed in advance
BIN_EDGES = [0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 14]     # bins: 0,1,2,3,4,5,6,7-8,9-10,11-13,14+ other CpGs within 60 bp
LOW, HIGH = 0.3, 0.7                                   # unmethylated / methylated β cut-offs
CALL_THRESHOLD = 0.6                                   # a call is made when one state has probability >= 0.6
MIN_BIN_N = 500                                        # bins with fewer probes are not used to judge calibration
AUC_MIN, CAL_MAX, ISLAND_RECALL_MIN, ISLAND_PRECISION_MIN, PROBE_RECALL_MIN = 0.75, 0.10, 0.90, 0.80, 0.95
REGION_GENES = ["CDKN2A", "MGMT", "SHOX2", "GSTP1", "MLH1", "RASSF1", "APC", "CDH1", "BRCA1", "VIM", "SEPTIN9",
                "TERT", "HOXA9", "DAPK1", "PAX6", "SOX17", "TP53", "PTEN", "RB1", "WT1"]
TEST_FASTA = ROOT / "examples" / "CDKN2A_region_hg38.fa"   # used by the app (example) and the tests


def load_manifest(path: Path) -> pd.DataFrame:
    if not path.exists():
        print("Downloading the Illumina 450K manifest (~200 MB) ...")
        with requests.get(MANIFEST_URL, stream=True, timeout=120) as r:
            r.raise_for_status()
            tmp = path.with_suffix(".part")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
            tmp.rename(path)
    m = pd.read_csv(path, skiprows=7, usecols=["IlmnID", "Forward_Sequence", "CHR"], dtype=str, low_memory=False)
    m = m[m["IlmnID"].str.startswith("cg", na=False)].rename(columns={"IlmnID": "cpg", "CHR": "chr"})
    ok = m["Forward_Sequence"].str.upper().str.fullmatch(r"[ACGT]{60}\[CG\][ACGT]{60}")
    if (~ok).sum():
        print(f"  {int((~ok).sum())} probes without a clean 60+CG+60 context dropped")
    m = m[ok.fillna(False)].copy()
    m["context"] = m["Forward_Sequence"].str.upper().str.replace(r"[\[\]]", "", regex=True)
    m["density"] = m["context"].str.count("CG") - 1
    return m[["cpg", "chr", "context", "density"]].reset_index(drop=True)


def normal_beta(projects) -> pd.Series:
    """Mean β per probe over the TCGA normal samples of the given projects (only normal columns are read)."""
    parts, n = [], 0
    for p in projects:
        smp = pd.read_parquet(TCGA / p / "samples.parquet")
        cols = smp.loc[smp["group"] == "Normal", "sample_id"].tolist()
        n += len(cols)
        parts.append(pd.read_parquet(TCGA / p / "beta.parquet", columns=["cpg"] + cols).set_index("cpg"))
    b = pd.concat(parts, axis=1)
    print(f"  TCGA normals: {n} samples from {'+'.join(projects)}")
    return b.mean(axis=1).rename("beta"), n


def calibrate(df: pd.DataFrame) -> list:
    """Per density bin: number of probes, median and quartiles of β, share unmethylated / methylated."""
    k = np.searchsorted(BIN_EDGES, df["density"].to_numpy(), side="right") - 1
    bins = []
    for i, lo in enumerate(BIN_EDGES):
        b = df["beta"].to_numpy()[k == i]
        hi = BIN_EDGES[i + 1] - 1 if i + 1 < len(BIN_EDGES) else None
        bins.append({"min": lo, "max": hi, "n": int(len(b)), "median": round(float(np.median(b)), 4),
                     "q25": round(float(np.quantile(b, .25)), 4), "q75": round(float(np.quantile(b, .75)), 4),
                     "p_low": round(float((b < LOW).mean()), 4), "p_high": round(float((b > HIGH).mean()), 4)})
    return bins


def evaluate(bins: list, df: pd.DataFrame, name: str) -> dict:
    """AUC of density for unmethylated vs methylated CpGs, calibration error per bin, accuracy of the calls."""
    low, high = df[df["beta"] < LOW]["density"], df[df["beta"] > HIGH]["density"]
    auc = float(mannwhitneyu(low, high).statistic / (len(low) * len(high)))
    obs = calibrate(df)
    err = max(max(abs(b["p_low"] - o["p_low"]), abs(b["p_high"] - o["p_high"]))
              for b, o in zip(bins, obs) if o["n"] >= MIN_BIN_N)
    pred = sq.predict(df["density"].to_numpy(), {"bins": bins, "call_threshold": CALL_THRESHOLD})
    calls = pred["call"].to_numpy()
    meth, unm = calls == "likely methylated", calls == "likely unmethylated"
    beta = df["beta"].to_numpy()
    r = {"name": name, "n_probes": int(len(df)), "auc": round(auc, 3), "max_calibration_error": round(float(err), 3),
         "share_called": round(float((meth | unm).mean()), 3),
         "called_methylated_with_beta_gt_0.5": round(float((beta[meth] > 0.5).mean()), 3),
         "called_unmethylated_with_beta_lt_0.5": round(float((beta[unm] < 0.5).mean()), 3),
         "observed_bins": [{k: o[k] for k in ("min", "n", "median", "p_low", "p_high")} for o in obs]}
    r["passed"] = bool(auc >= AUC_MIN and err <= CAL_MAX)
    print(f"  {name}: AUC {auc:.3f}, max calibration error {err:.3f}, {r['share_called']:.0%} of CpGs called, "
          f"calls right {r['called_methylated_with_beta_gt_0.5']:.0%} (methylated) / "
          f"{r['called_unmethylated_with_beta_lt_0.5']:.0%} (unmethylated) -> {'PASS' if r['passed'] else 'FAIL'}")
    return r


def external_normals(gse: str, keep: set, n_expect):
    import validate_external as ve
    path = ROOT / "data" / "external" / f"{gse}_series_matrix.txt.gz"
    if not path.exists():
        ve.download(gse, path)
    mat, smp = ve.read_series_matrix(path, keep=keep)
    grp = ve.assign_groups(smp)
    normals = grp.index[grp == "Normal"]
    if n_expect is not None and len(normals) != n_expect:
        sys.exit(f"{gse}: {len(normals)} normal samples found, expected {n_expect} - check the labels.")
    print(f"  {gse}: {len(normals)} normal samples")
    return mat[normals].mean(axis=1).rename("beta"), len(normals)


def ucsc(kind, **params):
    q = ";".join(f"{k}={v}" for k, v in params.items())
    for attempt in range(4):
        try:
            r = requests.get(f"{UCSC}/{kind}?{q}", timeout=60)
            r.raise_for_status()
            time.sleep(0.3)               # be polite to the public API
            return r.json()
        except requests.RequestException:
            time.sleep(2 ** attempt)
    raise RuntimeError(f"UCSC API failed: {kind} {q}")


def regions_check(manifest: pd.DataFrame) -> dict:
    """Islands and array-CpG recognition on real hg38 regions around well-known genes, compared with UCSC / annotation."""
    ann = pd.read_parquet(TCGA / "annotation.parquet")
    genes = ann.assign(gene=ann["genes"].str.split(";")).explode("gene")
    index = sq.probe_index(manifest)
    ann_pos = ann.set_index("cpg")["pos"]
    tot = {"ucsc": 0, "found_masked": 0, "found_unmasked": 0, "ours_unmasked_bp": 0, "ours_unmasked_bp_in_ucsc": 0,
           "ours_masked_bp": 0, "ours_masked_bp_in_ucsc": 0, "ours_n": 0, "ours_n_in_ucsc": 0, "exact": 0,
           "ucsc_masked": 0, "probes": 0, "probes_found": 0, "probes_wrong_pos": 0, "bp": 0}
    per = []
    for g in REGION_GENES:
        sel = genes[genes["gene"] == g]
        if sel.empty:
            print(f"  {g}: not in annotation, skipped")
            continue
        chrom = sel["chrom"].mode().iloc[0]
        p = sel.loc[sel["chrom"] == chrom, "pos"]
        start, end = int(p.min()) - 2000, int(p.max()) + 2000
        end = min(end, start + 100_000)
        raw = ucsc("sequence", genome="hg38", chrom=chrom, start=start, end=end)["dna"]
        tracks = {}
        for trk in ("cpgIslandExtUnmasked", "cpgIslandExt"):
            t = ucsc("track", genome="hg38", track=trk, chrom=chrom, start=start, end=end).get(trk, [])
            tracks[trk] = [(i["chromStart"] - start, i["chromEnd"] - start) for i in t
                           if i["chromStart"] >= start and i["chromEnd"] <= end]
        unmasked = raw.upper()
        masked = "".join("N" if c.islower() else c for c in raw).upper()
        res = {}
        for name, s, isl in (("unmasked", unmasked, tracks["cpgIslandExtUnmasked"]), ("masked", masked, tracks["cpgIslandExt"])):
            ours = sq.cpg_islands(s, "ucsc")
            cover = np.zeros(len(s), bool)
            for a, b in zip(ours["start"], ours["end"]):
                cover[a:b] = True
            ucsc_cover = np.zeros(len(s), bool)
            for a, b in isl:
                ucsc_cover[a:b] = True
            res[name] = (sum(cover[a:b].mean() >= 0.5 for a, b in isl), int(cover.sum()), int((cover & ucsc_cover).sum()), len(ours))
            if name == "unmasked":
                tot["ours_n"] += len(ours)
                tot["ours_n_in_ucsc"] += int(sum(ucsc_cover[a:b].any() for a, b in zip(ours["start"], ours["end"])))
                tot["exact"] += len(set(zip(ours["start"], ours["end"])) & set(isl))
        isl = tracks["cpgIslandExtUnmasked"]
        tot["ucsc_masked"] += len(tracks["cpgIslandExt"])
        tot["ucsc"] += len(isl)
        tot["found_unmasked"] += res["unmasked"][0]
        tot["found_masked"] += res["masked"][0]
        tot["ours_unmasked_bp"] += res["unmasked"][1]
        tot["ours_unmasked_bp_in_ucsc"] += res["unmasked"][2]
        tot["ours_masked_bp"] += res["masked"][1]
        tot["ours_masked_bp_in_ucsc"] += res["masked"][2]
        tot["bp"] += len(unmasked)
        # array CpGs: annotated positions in the region vs what the sequence matching finds
        hits = sq.match_probes(unmasked, sq.cpg_sites(unmasked), index, manifest)
        found = dict(zip(hits["cpg"], hits["pos"] + start))
        truth = ann[(ann["chrom"] == chrom) & (ann["pos"] >= start + sq.KEY_FLANK) & (ann["pos"] < end - sq.KEY_FLANK - 2)]
        truth = truth[truth["cpg"].isin(manifest["cpg"])].set_index("cpg")["pos"]
        hit = [c for c in truth.index if c in found]
        tot["probes"] += len(truth)
        tot["probes_found"] += len(hit)
        wrong = [c for c in hit if found[c] != truth[c]] + [c for c in found if c in ann_pos.index and c not in truth.index]
        tot["probes_wrong_pos"] += len(wrong)
        if wrong:
            print(f"    at a wrong position: {wrong[:5]}")
        per.append({"gene": g, "region": f"{chrom}:{start}-{end}", "ucsc_islands": len(isl),
                    "found_masked": int(res["masked"][0]), "found_unmasked": int(res["unmasked"][0]),
                    "array_cpgs": len(truth), "array_cpgs_found": len(hit)})
        print(f"  {g:8s} {chrom}:{start}-{end}  UCSC islands {len(isl)}, found {res['masked'][0]} (masked) / "
              f"{res['unmasked'][0]} (unmasked); array CpGs {len(hit)}/{len(truth)}; our islands {res['masked'][3]} (masked) / {res['unmasked'][3]} (unmasked)")
        if g == "CDKN2A":                     # keep one real region for the offline test suite
            TEST_FASTA.parent.mkdir(parents=True, exist_ok=True)
            body = "\n".join(unmasked[i:i + 70] for i in range(0, len(unmasked), 70))
            TEST_FASTA.write_text(f">hg38_{chrom}:{start}-{end} CDKN2A/CDKN2B region (UCSC Genome Browser)\n{body}\n")
            (TEST_FASTA.with_suffix(".json")).write_text(json.dumps(
                {"chrom": chrom, "start": start, "end": end, "ucsc_islands_unmasked": tracks["cpgIslandExtUnmasked"],
                 "array_cpgs": {c: int(v) - start for c, v in truth.items()}}, indent=1))
    rec_m, rec_u = tot["found_masked"] / max(tot["ucsc_masked"], 1), tot["found_unmasked"] / tot["ucsc"]
    prec_n = tot["ours_n_in_ucsc"] / max(tot["ours_n"], 1)
    prec_m = tot["ours_masked_bp_in_ucsc"] / max(tot["ours_masked_bp"], 1)
    prec_u = tot["ours_unmasked_bp_in_ucsc"] / max(tot["ours_unmasked_bp"], 1)
    probe_rec = tot["probes_found"] / max(tot["probes"], 1)
    islands = {"method": "ucsc", "reference": "UCSC cpgIslandExtUnmasked (hg38)", "n_regions": len(per), "bp": tot["bp"],
               "ucsc_islands": tot["ucsc"], "our_islands": tot["ours_n"], "recall": round(rec_u, 3),
               "share_of_ours_overlapping_ucsc": round(prec_n, 3), "identical_to_the_base": tot["exact"],
               "share_of_our_island_bp_in_ucsc": round(prec_u, 3),
               "masked_track": {"ucsc_islands": tot["ucsc_masked"], "recall": round(rec_m, 3),
                                "share_of_our_island_bp_in_ucsc": round(prec_m, 3)},
               "passed": bool(rec_u >= ISLAND_RECALL_MIN and prec_n >= ISLAND_PRECISION_MIN), "regions": per}
    probes = {"array_cpgs": tot["probes"], "found": tot["probes_found"], "recall": round(probe_rec, 4),
              "wrong_position": int(tot["probes_wrong_pos"]),
              "passed": bool(probe_rec >= PROBE_RECALL_MIN and tot["probes_wrong_pos"] == 0)}
    print(f"  islands: {tot['found_unmasked']}/{tot['ucsc']} UCSC islands found ({rec_u:.0%}), {tot['exact']} identical to the "
          f"base; {tot['ours_n_in_ucsc']}/{tot['ours_n']} of ours overlap UCSC ({prec_n:.0%}) -> "
          f"{'PASS' if islands['passed'] else 'FAIL'}   [masked track: {rec_m:.0%} found]")
    print(f"  array CpGs: {tot['probes_found']}/{tot['probes']} found ({probe_rec:.1%}), {tot['probes_wrong_pos']} at a wrong "
          f"position -> {'PASS' if probes['passed'] else 'FAIL'}")
    return islands, probes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=TCGA / "humanmethylation450_15017482_v1-2.csv")
    ap.add_argument("--projects", nargs="+", default=["LUAD", "LUSC"], help="TCGA projects whose normals calibrate")
    ap.add_argument("--gse", default="GSE56044", help="independent cohort with normal samples of the same tissue")
    ap.add_argument("--expect-normal", type=int, default=12, help="abort unless this many external normals are found")
    ap.add_argument("--tissue", default="lung")
    ap.add_argument("--skip-regions", action="store_true", help="skip the UCSC comparison (no internet)")
    a = ap.parse_args(argv)

    print("1. Probe contexts")
    man = load_manifest(a.manifest)
    ann_cpgs = set(pd.read_parquet(TCGA / "annotation.parquet", columns=["cpg"])["cpg"])
    man["in_data"] = man["cpg"].isin(ann_cpgs)
    man.to_parquet(TCGA / "probe_context.parquet", index=False)
    print(f"  {len(man):,} array CpGs ({int(man['in_data'].sum()):,} in this app's data) -> data/tcga/probe_context.parquet")

    print("2. Calibration on TCGA normal tissue")
    beta, n_norm = normal_beta(a.projects)
    df = man.set_index("cpg").join(beta, how="inner").dropna(subset=["beta"])
    bins = calibrate(df)

    print("3. Tests")
    odd = df["chr"].isin([str(i) for i in range(1, 23, 2)])
    even = df["chr"].isin([str(i) for i in range(2, 23, 2)] + ["X"])
    heldout = evaluate(calibrate(df[odd]), df[even], "held-out chromosomes (calibrate odd, test even+X)")
    ext_beta, n_ext = external_normals(a.gse, set(df.index), a.expect_normal)
    ext = evaluate(bins, man.set_index("cpg").join(ext_beta, how="inner").dropna(subset=["beta"]),
                   f"{a.gse} normals (independent cohort)")
    islands, probes = ({"passed": None, "note": "skipped"}, {"passed": None, "note": "skipped"}) if a.skip_regions \
        else regions_check(man)

    model = {"date": str(date.today()), "tissue": a.tissue, "projects": a.projects, "n_normal_tcga": n_norm,
             "n_probes": int(len(df)), "context_bp": sq.CONTEXT, "low": LOW, "high": HIGH, "call_threshold": CALL_THRESHOLD,
             "criteria": {"auc_min": AUC_MIN, "calibration_error_max": CAL_MAX, "min_bin_n": MIN_BIN_N,
                          "island_recall_min": ISLAND_RECALL_MIN, "island_precision_min": ISLAND_PRECISION_MIN, "array_cpg_recall_min": PROBE_RECALL_MIN},
             "bins": bins, "tests": {"heldout": heldout, "external": dict(ext, gse=a.gse, n_normal=n_ext),
                                     "islands": islands, "array_cpgs": probes},
             "prediction_passed": bool(heldout["passed"] and ext["passed"])}
    OUT.write_text(json.dumps(model, indent=1), encoding="utf-8")
    print(f"-> {OUT.relative_to(ROOT)}  methylation prediction {'PASSED' if model['prediction_passed'] else 'FAILED'}")


if __name__ == "__main__":
    main()
