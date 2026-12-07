"""Registry of external validation. A cancer type is shown in the app only if a PASSED entry exists for it.

status(cancer):  'full'       - tumor-vs-normal differences replicated in an independent cohort
                 'tumor_only' - only absolute tumor methylation levels replicated (tumor-vs-normal is hidden)
                 'none'       - not validated (hidden)
Entries are written by `validate_external.py --record` (or run_validation.py) into validation/validation.json."""
import json
import os
from pathlib import Path

MIN_EXT_NORMAL = 8   # a tumor-vs-normal validation needs at least this many external normal samples


def path() -> Path:
    return Path(os.environ.get("METHYLSCOPE_VALIDATION", Path(__file__).parent / "validation" / "validation.json"))


def load() -> list:
    p = path()
    return json.loads(p.read_text(encoding="utf-8"))["entries"] if p.exists() else []


def record(entry: dict) -> None:
    key = lambda e: (e["gse"], e["mode"], tuple(e["cancers"]))  # noqa: E731
    entries = [e for e in load() if key(e) != key(entry)] + [entry]
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"entries": entries}, indent=2), encoding="utf-8")


def evidence(cancer: str, entries=None) -> list:
    return [e for e in (load() if entries is None else entries) if e.get("passed") and cancer in e["cancers"]]


def status(cancer: str, entries=None) -> str:
    modes = {e["mode"] for e in evidence(cancer, entries)}
    return "full" if "tumor_vs_normal" in modes else "tumor_only" if "tumor_only" in modes else "none"


if __name__ == "__main__":
    for e in load():
        m = e["metrics"]
        print(f"{e['gse']:10s} {'+'.join(e['cancers']):10s} {e['mode']:16s} {'PASS' if e['passed'] else 'FAIL'}  "
              f"ext tumor/normal = {e['n_tumor_ext']}/{e['n_normal_ext']}  {m}")
