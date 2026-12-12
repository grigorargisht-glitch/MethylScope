"""Read gene symbols / CpG IDs from FASTA headers.

Only the header lines ('>...') are used: the app looks up genes in public TCGA data, it does not align or analyse the
sequences themselves (the probe annotation has no sequences to match against). Recognised header styles:
    >cg04026675                                              CpG ID as the first word
    >CDKN2A some description                                 gene symbol as the first word
    >NM_000077.5 Homo sapiens ... 2A (CDKN2A), mRNA          NCBI RefSeq / GenBank: symbol in parentheses
    >sp|P42771|CDN2A_HUMAN Cyclin... OS=Homo sapiens GN=CDKN2A PE=1   UniProt: GN=
    >ENST00000304494.10 cdna chromosome:... gene_symbol:CDKN2A        Ensembl: gene_symbol:
    >seq1 gene=CDKN2A ...   or   [gene=CDKN2A]                       NCBI datasets / generic key=value
"""
import re

FASTA_EXTENSIONS = ["fa", "fasta", "fas", "fna", "ffn", "faa", "frn"]

_CPG = re.compile(r"^cg\d{8}$", re.I)
_SYMBOL = re.compile(r"^[A-Z][A-Z0-9-]{0,14}(\.\d+)?$")                  # HGNC-style symbol (upper case)
_ACCESSION = re.compile(r"^([A-Z]{1,2}_\d+|ENS[A-Z]*\d{6,}|[A-Z]{1,2}\d{5,})(\.\d+)?$")  # NM_000077.5, ENST..., AB123456
_KEYED = re.compile(r"(?:\bGN=|\bgene_symbol:|\[?\bgene=)([A-Za-z0-9._-]+)", re.I)
_PAREN = re.compile(r"\(([A-Za-z0-9-]{1,15})\)")
_NOT_GENE = re.compile(r"^(HG\d+|GRCH\d+|T2T|CHM13|MRNA|DNA|RNA|CDNA|CDS|NCRNA|LNCRNA|PARTIAL|COMPLETE|PSEUDOGENE|"
                       r"HUMAN|MOUSE|PLUS|MINUS|FORWARD|REVERSE)$")


def is_fasta(text: str) -> bool:
    """True if the first non-empty line is a FASTA header."""
    for line in text.splitlines():
        if line.strip():
            return line.lstrip().startswith(">")
    return False


def _from_header(header: str):
    """Gene symbol or CpG ID named in one FASTA header (without '>'), or None."""
    words = header.split()
    if not words:
        return None
    first = words[0].split("|")[0]
    if _CPG.match(first):
        return first.lower()
    m = _KEYED.search(header)
    if m:
        return m.group(1).upper()
    paren = [p.upper() for p in _PAREN.findall(header)
             if _SYMBOL.match(p.upper()) and not p.isdigit() and not _NOT_GENE.match(p.upper())]
    if paren:
        return paren[-1]                  # RefSeq: '... inhibitor 2A (CDKN2A), transcript variant 1, mRNA'
    if _SYMBOL.match(first) and not _ACCESSION.match(first) and not _NOT_GENE.match(first):
        return first                      # '>CDKN2A ...' (symbols are upper case, so 'seq1' is not taken)
    return None


def parse_fasta(text: str):
    """(entries, n_records, unnamed): unique gene symbols / CpG IDs from the headers in order, the number of records,
    and the headers (first word, max 60 chars) from which no gene or CpG could be read."""
    entries, seen, unnamed, n = [], set(), [], 0
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith(">"):
            continue                       # sequence lines and blank lines are ignored
        n += 1
        header = line[1:].strip()
        hit = _from_header(header)
        if hit is None:
            unnamed.append((header.split() or ["(empty header)"])[0][:60])
        elif hit not in seen:
            seen.add(hit)
            entries.append(hit)
    return entries, n, unnamed
