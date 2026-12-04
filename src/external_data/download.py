"""Checksum-verified download of the registered external datasets.

Files go to data/archive_unpaired/raw/<key>/<name>. A file that already exists with the
registered SHA-256 is not downloaded again; a file with a different hash is never
silently accepted (it is reported, and re-downloaded only with `force=True`).

Usage:
    python -m src.external_data.download                 # all downloadable datasets
    python -m src.external_data.download nhanes_2017_2018 byra
    (audit-only files are fetched into a temporary folder by scripts/prepare_external_datasets.py --audit)
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

from .registry import Dataset, RemoteFile, downloadable

REPO = Path(__file__).resolve().parents[2]
RAW_ROOT = REPO / "data" / "archive_unpaired" / "raw"                       # verified original files, one folder per dataset
PROCESSED_ROOT = REPO / "data" / "archive_unpaired" / "processed" / "nafld_cohorts"
FEATURES_ROOT = REPO / "data" / "archive_unpaired" / "processed" / "features"
USER_AGENT = "hepatofusion-dataset-fetch/1.0 (research; python-urllib)"


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def raw_dir(key: str, root: Path = RAW_ROOT) -> Path:
    return root / key


def _fetch(url: str, dest: Path, timeout: int = 600) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
        while True:
            block = r.read(1 << 20)
            if not block:
                break
            f.write(block)
    tmp.replace(dest)


def fetch_file(rf: RemoteFile, dest_dir: Path, force: bool = False) -> Dict[str, str]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / rf.name
    if dest.exists():
        got = sha256(dest)
        if got == rf.sha256:
            return {"file": rf.name, "status": "present", "sha256": got}
        if not force:
            return {"file": rf.name, "status": "CHECKSUM MISMATCH (kept, not overwritten)", "sha256": got}
    errors = []
    for url in (rf.url, *rf.fallback_urls):
        try:
            _fetch(url, dest)
        except Exception as e:  # network errors are reported, not raised, so one bad file does not stop the rest
            errors.append(f"{url}: {e}")
            continue
        got = sha256(dest)
        if got == rf.sha256:
            return {"file": rf.name, "status": "downloaded", "sha256": got, "url": url}
        bad = dest.with_suffix(dest.suffix + ".unverified")
        dest.replace(bad)
        errors.append(f"{url}: sha256 {got} != registered {rf.sha256} (saved as {bad.name})")
    return {"file": rf.name, "status": "FAILED", "errors": "; ".join(errors)}


def fetch_dataset(ds: Dataset, root: Path = RAW_ROOT, force: bool = False) -> List[Dict[str, str]]:
    return [fetch_file(rf, raw_dir(ds.key, root), force) for rf in ds.files]


def fetch_all(keys: Optional[List[str]] = None, force: bool = False, audit_root: Optional[Path] = None) -> Dict[str, list]:
    """NAFLD datasets go to data/archive_unpaired/raw. Audit-only (non-NAFLD) files are fetched only when audit_root is given
    and are written there, never into the project's data folder."""
    out = {}
    for ds in downloadable(keys, audit=audit_root is not None):
        out[ds.key] = fetch_dataset(ds, audit_root if ds.audit_only else RAW_ROOT, force)
    return out


def main(argv: List[str]) -> int:
    report = fetch_all(argv or None)
    ok = True
    for key, rows in report.items():
        for r in rows:
            print(f"{key:20s} {r['file']:45s} {r['status']}")
            ok &= r["status"] in ("present", "downloaded")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
