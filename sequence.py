"""Analysis of a DNA sequence supplied by the user (no Streamlit here, so it can be tested directly).

What can be determined from sequence alone, and what cannot:
- CpG sites: exact. In human cells DNA methylation occurs almost only at cytosines followed by guanine (CpG).
- CpG islands: the UCSC Genome Browser algorithm (reproduces UCSC's track), or Takai & Jones 2002 (stricter).
- GC content and CpG observed/expected ratio: exact.
- Whether a CpG IS methylated in a given person or tissue can NOT be read from sequence: that needs bisulfite
  sequencing or an array. What the sequence does predict is how LIKELY methylation is: CpG-poor DNA is mostly
  methylated, CpG-dense DNA (islands) mostly unmethylated. The probabilities used here come from TCGA normal lung
  and are checked on held-out chromosomes and an independent cohort (prepare_sequence.py, validation/sequence_model.json).
- Which CpGs are measured on the Illumina 450K array (and so have real TCGA data in this app): exact match of the
  42-bp genomic context of each probe's CpG (either strand).
Coordinates are 0-based positions in the uploaded sequence; a CpG's position is that of its C.
"""
import re

import numpy as np
import pandas as pd

CONTEXT = 60          # bases each side of a CpG used for local CpG density (= the 450K manifest's Forward_Sequence)
KEY_FLANK = 20        # bases each side of a CpG used to recognise array probes (key length 2*20+2 = 42)
MAX_LEN = 5_000_000   # longest total sequence analysed

# CpG-island criteria: (window/min length, min GC fraction, min CpG observed/expected)
ISLAND_METHODS = {
    "UCSC Genome Browser (CpG +17 / other base −1 segments; ≥200 bp, GC ≥ 50%, O/E > 0.6)": "ucsc",
    "Takai & Jones 2002, stricter (≥500 bp, GC ≥ 55%, O/E ≥ 0.65)": "takai_jones",
}

_COMP = str.maketrans("ACGTN", "TGCAN")
_PROTEIN_ONLY = set("EFILPQ*")          # letters that occur in protein but are not nucleotide / IUPAC codes


def revcomp(s: str) -> str:
    return s.translate(_COMP)[::-1]


# ------------------------------------------------------------------ reading
def _clean(raw: str):
    """Upper-case DNA with U->T and IUPAC ambiguity codes -> N; digits, spaces and '-' / '*' removed.
    Returns (sequence, error message or None)."""
    letters = re.sub(r"[^A-Za-z*]", "", raw).upper()
    if not letters:
        return "", "no sequence letters found"
    if sum(c in _PROTEIN_ONLY for c in letters) > 0.01 * len(letters):
        return "", "looks like a protein sequence, not DNA"
    acgt = sum(c in "ACGTUN" for c in letters)
    if acgt < 0.9 * len(letters):
        return "", f"only {acgt / len(letters):.0%} of the letters are A, C, G, T/U or N"
    seq = re.sub(r"[^ACGTN]", "N", letters.replace("U", "T").replace("*", ""))
    return seq, None


def read_sequences(text: str):
    """Parse FASTA (one or more records), GenBank / EMBL flat files (ORIGIN / SQ section) or plain sequence.
    Returns (records, problems): records = list of (name, sequence); problems = list of (name, reason)."""
    text = text.replace("\r", "")
    blocks = []
    if re.search(r"^\s*>", text, re.M):                                   # FASTA
        name, buf = None, []
        for line in text.split("\n"):
            if line.startswith(">"):
                if name is not None:
                    blocks.append((name, "".join(buf)))
                name, buf = (line[1:].strip() or f"record {len(blocks) + 1}"), []
            elif name is not None:
                buf.append(line)
        if name is not None:
            blocks.append((name, "".join(buf)))
    elif re.search(r"^(LOCUS|ID)\s", text, re.M) and re.search(r"^(ORIGIN|SQ)\b", text, re.M):   # GenBank / EMBL
        for entry in re.split(r"^//\s*$", text, flags=re.M):
            m = re.search(r"^(?:ORIGIN|SQ)\b[^\n]*\n(.*)", entry, re.M | re.S)
            if not m:
                continue
            nm = re.search(r"^(?:LOCUS|ID)\s+(\S+)", entry, re.M)
            blocks.append((nm.group(1).rstrip(";") if nm else f"record {len(blocks) + 1}", m.group(1)))
    else:                                                                  # plain sequence
        blocks.append(("sequence", text))
    records, problems, total = [], [], 0
    for name, raw in blocks:
        name = name[:80]
        seq, err = _clean(raw)
        if err:
            problems.append((name, err))
        elif total + len(seq) > MAX_LEN:
            problems.append((name, f"skipped: total length limit of {MAX_LEN:,} bases reached"))
        else:
            records.append((name, seq))
            total += len(seq)
    return records, problems


# ------------------------------------------------------------------ basic counts
def _arrays(seq: str):
    b = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    is_c, is_g = b == ord("C"), b == ord("G")
    is_n = b == ord("N")
    cg = np.zeros(len(b), dtype=bool)
    if len(b) > 1:
        cg[:-1] = is_c[:-1] & is_g[1:]          # cg[i]: a CpG starts at i
    return is_c, is_g, is_n, cg


def _cum(x):
    return np.concatenate([[0], np.cumsum(x, dtype=np.int64)])


def cpg_sites(seq: str) -> np.ndarray:
    """0-based positions of the C of every CpG (the same site on the other strand is the G at position + 1)."""
    return np.flatnonzero(_arrays(seq)[3])


def summary(seq: str) -> dict:
    is_c, is_g, is_n, cg = _arrays(seq)
    L = len(seq) - int(is_n.sum())
    c, g, n_cg = int(is_c.sum()), int(is_g.sum()), int(cg.sum())
    return {"length": len(seq), "n_bases": L, "n_N": int(is_n.sum()), "gc": (c + g) / L if L else np.nan,
            "n_cpg": n_cg, "cpg_per_100bp": 100 * n_cg / L if L else np.nan,
            "obs_exp": n_cg * L / (c * g) if c and g else 0.0}


def window_profile(seq: str, window: int = 200, max_points: int = 2000) -> pd.DataFrame:
    """GC fraction and CpG observed/expected in sliding windows (centre position), for plotting."""
    if len(seq) < window:
        return pd.DataFrame(columns=["pos", "gc", "obs_exp", "cpg_per_100bp"])
    is_c, is_g, is_n, cg = _arrays(seq)
    C, G, N, CG = _cum(is_c), _cum(is_g), _cum(is_n), _cum(cg)
    starts = np.arange(0, len(seq) - window + 1, max(1, (len(seq) - window + 1) // max_points))
    e = starts + window
    c, g = C[e] - C[starts], G[e] - G[starts]
    L = window - (N[e] - N[starts])
    ncg = CG[e - 1] - CG[starts]                 # CpGs fully inside the window
    with np.errstate(divide="ignore", invalid="ignore"):
        gc = np.where(L > 0, (c + g) / L, np.nan)
        oe = np.where((c > 0) & (g > 0), ncg * L / (c * g), 0.0)
        dens = np.where(L > 0, 100 * ncg / L, np.nan)
    return pd.DataFrame({"pos": starts + window // 2, "gc": gc, "obs_exp": oe, "cpg_per_100bp": dens})


# ------------------------------------------------------------------ CpG islands
def _stats(C, G, N, CG, s, e):
    L = (e - s) - (N[e] - N[s])
    c, g, ncg = C[e] - C[s], G[e] - G[s], CG[e - 1] - CG[s]
    gc = (c + g) / L if L else 0.0
    oe = ncg * L / (c * g) if c and g else 0.0
    return gc, oe, int(ncg)


def cpg_islands(seq: str, method: str = "ucsc") -> pd.DataFrame:
    """CpG islands. method 'ucsc': the UCSC Genome Browser algorithm (cpg_lh, G. Micklem; used for the 'CpG Islands'
    track): each C of a CpG scores +17, every other base (also the G of a CpG, and N) −1; maximal-scoring segments
    (running score reset when it drops below 0) are kept if ≥ 200 bp, GC ≥ 50% and CpG observed/expected > 0.6.
    method 'takai_jones': sliding 200-bp windows with GC ≥ 55% and O/E ≥ 0.65, merged and trimmed; islands kept if
    ≥ 500 bp and still meeting both (Takai & Jones 2002, PNAS; excludes most Alu repeats). Returns start (0-based), end (exclusive), length, gc, obs_exp, n_cpg."""
    if method == "takai_jones":
        return _window_islands(seq, 200, 500, 0.55, 0.65)
    cols = ["start", "end", "length", "gc", "obs_exp", "n_cpg"]
    is_c, is_g, is_n, cg = _arrays(seq)
    C, G, N, CG = _cum(is_c), _cum(is_g), _cum(is_n), _cum(cg)
    segs, score, best, st, end, prev = [], 0, 0, None, 0, 0
    for p in np.flatnonzero(cg):                  # between CpGs the score only falls (−1 per base)
        p = int(p)
        if st is not None:
            score -= p - prev
            if score < 0:
                segs.append((st, end))
                st = None
        if st is None:
            st, score, best = p, 0, 0
        score += 17                               # the C of the CpG
        if score > best:
            best, end = score, p + 2
        score -= 1                                # its G
        prev = p + 2
    if st is not None:
        segs.append((st, end))
    rows = []
    for a, b in segs:
        L = (b - a) - int(N[b] - N[a])
        c, g, n_cg = int(C[b] - C[a]), int(G[b] - G[a]), int(CG[b - 1] - CG[a])
        if L >= 200 and c + g >= 0.5 * L and c and g and n_cg * L > 0.6 * c * g:
            rows.append((a, b, b - a, (c + g) / L, n_cg * L / (c * g), n_cg))
    return pd.DataFrame(rows, columns=cols)


def _window_islands(seq: str, window: int, min_len: int, min_gc: float, min_oe: float) -> pd.DataFrame:
    """Sliding-window CpG islands: every window of `window` bp is tested (step 1 bp); windows meeting the GC and O/E criteria are
    merged; each merged region is trimmed from its ends until it meets the criteria itself, and kept if it is still
    ≥ min_len. Windows with > 10% N are not used. Returns start (0-based), end (exclusive), length, gc, obs_exp, n_cpg."""
    cols = ["start", "end", "length", "gc", "obs_exp", "n_cpg"]
    if len(seq) < min_len:
        return pd.DataFrame(columns=cols)
    is_c, is_g, is_n, cg = _arrays(seq)
    C, G, N, CG = _cum(is_c), _cum(is_g), _cum(is_n), _cum(cg)
    s = np.arange(0, len(seq) - window + 1)
    e = s + window
    L = window - (N[e] - N[s])
    c, g, ncg = C[e] - C[s], G[e] - G[s], CG[e - 1] - CG[s]
    with np.errstate(divide="ignore", invalid="ignore"):
        ok = (L >= 0.9 * window) & ((c + g) >= min_gc * L) & (c > 0) & (g > 0) & (ncg * L >= min_oe * c * g)
    rows = []
    idx = np.flatnonzero(ok)
    if len(idx):
        breaks = np.flatnonzero(np.diff(idx) > window)  # passing windows that overlap or touch form one region
        for a, b in zip(np.r_[0, breaks + 1], np.r_[breaks, len(idx) - 1]):
            rs, re_ = int(idx[a]), int(idx[b]) + window
            while re_ - rs >= min_len:
                # an island starts at its first CpG and ends after its last one
                inside = np.flatnonzero(cg[rs:re_ - 1])
                if len(inside) == 0:
                    break
                ts, te = rs + int(inside[0]), rs + int(inside[-1]) + 2
                if te - ts >= min_len:
                    rs, re_ = ts, te
                gc_, oe_, n_ = _stats(C, G, N, CG, rs, re_)
                if gc_ >= min_gc and oe_ >= min_oe:
                    rows.append((rs, re_, re_ - rs, gc_, oe_, n_))
                    break
                # trim the end whose outermost 10 bp hold fewer CpGs
                left, right = CG[min(rs + 10, re_)] - CG[rs], CG[re_ - 1] - CG[max(re_ - 11, rs)]
                if left <= right:
                    rs += 1
                else:
                    re_ -= 1
    return pd.DataFrame(rows, columns=cols)


# ------------------------------------------------------------------ per-CpG context
def local_density(seq: str, pos: np.ndarray) -> np.ndarray:
    """Number of OTHER CpGs within 60 bp each side of each CpG (window = the 122-bp context the 450K manifest gives).
    NaN when the window runs past the end of the sequence or contains N."""
    is_c, is_g, is_n, cg = _arrays(seq)
    CG, N = _cum(cg), _cum(is_n)
    pos = np.asarray(pos, dtype=np.int64)
    lo, hi = pos - CONTEXT, pos + CONTEXT + 2               # window [lo, hi) is 60 + CG + 60 bases
    ok = (lo >= 0) & (hi <= len(seq))
    out = np.full(len(pos), np.nan)
    lo_, hi_ = lo[ok], hi[ok]
    n = CG[hi_ - 1] - CG[lo_] - 1                          # CpGs starting in [lo, hi-1); minus the CpG itself
    clean = (N[hi_] - N[lo_]) == 0
    out[np.flatnonzero(ok)] = np.where(clean, n, np.nan)
    return out


def context_keys(seq: str, pos: np.ndarray):
    """42-bp key (20 bp + CG + 20 bp) around each CpG; None if too close to an end."""
    return [seq[p - KEY_FLANK:p + KEY_FLANK + 2] if p >= KEY_FLANK and p + KEY_FLANK + 2 <= len(seq) else None
            for p in pos]


def probe_index(probes: pd.DataFrame) -> pd.DataFrame:
    """Lookup table for recognising array CpGs: from columns cpg and context (122 bp = 60 + CG + 60, as in the
    manifest's Forward_Sequence, brackets removed) build the 42-bp key around the CpG for both strands.
    Keys shared by more than one probe are dropped (they cannot say which probe it is).
    Returns a frame indexed by key with columns row (position in `probes`) and strand."""
    ctx = probes["context"].astype("string[pyarrow]").str.upper()
    fwd = ctx.str.slice(CONTEXT - KEY_FLANK, CONTEXT + KEY_FLANK + 2)
    rev = fwd.map(revcomp, na_action="ignore").astype("string[pyarrow]")
    n = len(ctx)
    both = pd.DataFrame({"key": pd.concat([fwd, rev], ignore_index=True),
                         "row": np.r_[np.arange(n), np.arange(n)].astype(np.int32),
                         "strand": pd.Categorical(["+"] * n + ["-"] * n)})
    return both.drop_duplicates("key", keep=False).set_index("key")


def match_probes(seq: str, pos: np.ndarray, index: pd.DataFrame, probes: pd.DataFrame) -> pd.DataFrame:
    """Array CpGs in the sequence: the 42-bp key must match exactly, and so must every base of the probe's 122-bp
    context that lies inside the sequence (this rejects repeats whose 42 bp happen to equal a probe elsewhere).
    Returns pos, cpg, strand ('+' = the manifest context reads as given, '-' = as its reverse complement),
    context_bp_checked."""
    pos = np.asarray(pos)
    keys = pd.Series(context_keys(seq, pos), index=pos, dtype=object).dropna()
    hits = keys[keys.isin(index.index)]
    rows = []
    for p, k in hits.items():
        r = index.loc[k]
        ctx = str(probes["context"].iat[int(r["row"])]).upper()
        if r["strand"] == "-":
            ctx = revcomp(ctx)
        lo, hi = max(0, p - CONTEXT), min(len(seq), p + CONTEXT + 2)
        if ctx[CONTEXT - (p - lo):CONTEXT + (hi - p)] == seq[lo:hi]:
            rows.append((int(p), probes["cpg"].iat[int(r["row"])], r["strand"], hi - lo))
    return pd.DataFrame(rows, columns=["pos", "cpg", "strand", "context_bp_checked"])


def predict(density: np.ndarray, model: dict) -> pd.DataFrame:
    """Expected methylation in normal tissue for each local CpG density, from the calibration table in `model`
    (validation/sequence_model.json). Columns: p_unmethylated (β<0.3), p_methylated (β>0.7), median_beta, call."""
    bins = model["bins"]
    edges = [b["min"] for b in bins]
    d = np.asarray(density, dtype=float)
    out = pd.DataFrame({"p_unmethylated": np.nan, "p_methylated": np.nan, "median_beta": np.nan,
                        "call": "unknown (sequence end)"}, index=range(len(d)))
    ok = ~np.isnan(d)
    if ok.any():
        k = np.searchsorted(edges, d[ok], side="right") - 1
        tab = pd.DataFrame(bins).iloc[k]
        out.loc[ok, "p_unmethylated"] = tab["p_low"].to_numpy()
        out.loc[ok, "p_methylated"] = tab["p_high"].to_numpy()
        out.loc[ok, "median_beta"] = tab["median"].to_numpy()
        t = model["call_threshold"]
        out.loc[ok, "call"] = np.where(tab["p_high"].to_numpy() >= t, "likely methylated",
                                       np.where(tab["p_low"].to_numpy() >= t, "likely unmethylated", "uncertain"))
    return out


def bisulfite(seq: str, methylated_cpg: bool) -> str:
    """In-silico bisulfite conversion of the given strand: unmethylated C -> T. With methylated_cpg=True every CpG C
    is assumed methylated (kept as C) and all other C become T; with False every C becomes T. Used for primer design
    (e.g. methylation-specific PCR)."""
    if not methylated_cpg:
        return seq.replace("C", "T")
    return re.sub(r"C(?!G)", "T", seq)
