"""Download the two HCC-after-TACE prognosis datasets (paired CT + clinical + survival), verifying each file.

  WAW-TACE       Zenodo record 12741586 (CC BY 4.0) - 233 patients, development set
                 every file is checked against the MD5 that Zenodo publishes
  HCC-TACE-Seg   TCIA collection (MD Anderson) - 105 patients, external test
                 one zip per DICOM series from the NBIA public API; each zip is tested and its DICOM count
                 compared with the series' ImageCount
                 clinical table from NCI Imaging Data Commons (v25 export; the TCIA web site was unreachable),
                 SHA-256 checked, then split into an inputs file and a read-only SEALED outcomes file

Resumable: finished files are skipped, partial files are continued. Usage:
    python scripts/download_hcc_tace.py --root /mnt/e/datasets [--only waw|tcia]
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

UA = "hepatofusion-dataset-fetch/1.0"
ZENODO = "https://zenodo.org/api/records/12741586"
NBIA = "https://services.cancerimagingarchive.net/nbia-api/services/v1"


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def get_json(url: str):
    # curl with -4: on this network IPv6 connections can hang forever (SYN-SENT) and urllib does not fall back
    # retried: after a reboot or network drop the first TLS handshake can fail (curl 35) and killed the whole run
    for attempt in range(20):
        r = subprocess.run(["curl", "-4", "-sS", "-L", "--retry", "5", "-m", "300", "-A", UA, url],
                           capture_output=True)
        if r.returncode == 0:
            try:
                return json.loads(r.stdout)
            except json.JSONDecodeError:
                pass
        log(f"metadata fetch failed (curl {r.returncode}), retry {attempt + 1} in 30 s: {url}")
        time.sleep(30)
    raise RuntimeError(f"could not fetch {url}")


def md5sum(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def curl(url: str, out: Path) -> None:
    # No curl --retry here: with "-C -" curl's own retry seeks back to the ORIGINAL resume offset and rewrites
    # everything after it (seen 2026-12-04: 6.7 GB fell back to 5.4 GB). The callers' loops re-run curl instead,
    # and each run resumes from the current file size.
    subprocess.run(["curl", "-4", "-sS", "-L", "--speed-limit", "10000", "--speed-time", "120", "-C", "-",
                    "-A", UA, "-o", str(out), url], check=True)


def waw(root: Path, only_files=None) -> None:
    dest = root / "waw_tace"; dest.mkdir(parents=True, exist_ok=True)
    rec = get_json(ZENODO)
    files = sorted(rec["files"], key=lambda f: f["size"])          # small clinical files first
    if only_files:                       # parallel workers: one process per large zip; a final full run writes the manifest
        files = [f for f in files if f["key"] in only_files]
    manifest = {}
    for f in files:
        out, want = dest / f["key"], f["checksum"].split(":", 1)[1]
        if out.exists() and out.stat().st_size == f["size"] and (dest / (f["key"] + ".md5ok")).exists():
            log(f"WAW ok (cached) {f['key']}"); manifest[f["key"]] = want; continue
        lock = open(dest / (f["key"] + ".lock"), "w")
        try:                             # one writer per file: parallel workers and the main run must never share it
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log(f"WAW {f['key']} is being downloaded by another worker - waiting for it")
            fcntl.flock(lock, fcntl.LOCK_EX)
            if out.exists() and out.stat().st_size == f["size"] and (dest / (f["key"] + ".md5ok")).exists():
                log(f"WAW ok (other worker) {f['key']}"); manifest[f["key"]] = want; lock.close(); continue
        log(f"WAW get {f['key']} ({f['size'] / 1e9:.2f} GB)")
        # stalls abort and resume (-C -). Network outages (curl 35/28/56 in a row) back off up to 5 min, so a
        # long outage does not exhaust the attempts; the counter only gives up after ~48 h without any progress.
        wait, last, still = 10, -1, 0.0
        for attempt in range(100000):
            try:
                curl(f"https://zenodo.org/records/12741586/files/{f['key']}?download=1", out)
            except subprocess.CalledProcessError as e:
                size = out.stat().st_size if out.exists() else 0
                wait, still = (10, 0.0) if size > last else (min(wait * 2, 300), still + wait)
                last = size
                log(f"WAW curl error {e.returncode} at {size / 1e9:.2f} GB, resume {attempt + 1}, next in {wait} s")
                if still > 48 * 3600:
                    sys.exit(f"WAW failed: no progress for 48 h on {f['key']}")
                time.sleep(wait); continue
            if out.stat().st_size == f["size"] and md5sum(out) == want:
                (dest / (f["key"] + ".md5ok")).write_text(want); manifest[f["key"]] = want
                log(f"WAW verified {f['key']}"); break
            log(f"WAW checksum/size mismatch {f['key']} - redownloading"); out.unlink(missing_ok=True)
        else:
            sys.exit(f"WAW failed: {f['key']}")
        lock.close()
    if only_files:
        log(f"WAW subset verified: {sorted(manifest)}"); return
    (dest / "MANIFEST_md5.json").write_text(json.dumps(manifest, indent=1))
    log("WAW-TACE complete and verified")


def tcia(root: Path) -> None:
    dest = root / "hcc_tace_seg"; (dest / "series").mkdir(parents=True, exist_ok=True)
    series = get_json(f"{NBIA}/getSeries?Collection=HCC-TACE-Seg")
    (dest / "series_index.json").write_text(json.dumps(series, indent=1))
    done = 0
    for s in series:
        uid, n_img = s["SeriesInstanceUID"], int(s.get("ImageCount") or 0)
        out = dest / "series" / f"{uid}.zip"; ok = out.with_suffix(".ok")
        if ok.exists():
            done += 1; continue
        for attempt in range(4):
            try:
                curl(f"{NBIA}/getImage?SeriesInstanceUID={uid}", out)
                with zipfile.ZipFile(out) as z:
                    bad = z.testzip()
                    n_dcm = sum(1 for n in z.namelist() if n.lower().endswith(".dcm"))
                if bad is None and (n_img == 0 or n_dcm == n_img):
                    ok.write_text(f"{n_dcm}"); done += 1; break
                log(f"TCIA mismatch {uid}: {n_dcm}/{n_img} dcm, bad={bad}")
            except (subprocess.CalledProcessError, zipfile.BadZipFile) as e:
                log(f"TCIA error {uid}: {e}")
            out.unlink(missing_ok=True); time.sleep(20)
        else:
            log(f"TCIA FAILED {uid} (will retry on next run)")
        if done % 25 == 0:
            log(f"TCIA {done}/{len(series)} series verified")
    log(f"TCIA HCC-TACE-Seg: {done}/{len(series)} series verified")


IDC_CLINICAL = ("https://idc-open-metadata.s3.amazonaws.com/bigquery_export/idc_v25_clinical/"
                "hcc_tace_seg_clinical/000000000000.parquet")


def tcia_clinical(root: Path) -> None:
    import os

    import pandas as pd
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.hcc.tcia import SHA256, TCIA_FORBIDDEN_AS_INPUT, TCIA_FORBIDDEN_PREFIXES
    dest = root / "hcc_tace_seg" / "clinical_idc"; dest.mkdir(parents=True, exist_ok=True)
    pq = dest / "hcc_tace_seg_clinical_idc_v25.parquet"
    if not pq.exists():
        curl(IDC_CLINICAL, pq)
    if hashlib.sha256(pq.read_bytes()).hexdigest() != SHA256[pq.name]:
        sys.exit("TCIA clinical table: SHA-256 mismatch")
    d = pd.read_parquet(pq)
    sealed = [c for c in d.columns if c in TCIA_FORBIDDEN_AS_INPUT or c.startswith(TCIA_FORBIDDEN_PREFIXES)]
    inp, out = dest / "hcc_tace_seg_inputs.csv", dest / "hcc_tace_seg_outcomes_SEALED.csv"
    if not inp.exists():
        d[[c for c in d.columns if c not in sealed]].to_csv(inp, index=False)
    if not out.exists():
        d[["dicom_patient_id", "tcia_id"] + sealed].to_csv(out, index=False)
        os.chmod(out, 0o400)
    for f in (inp, out):
        if hashlib.sha256(f.read_bytes()).hexdigest() != SHA256[f.name]:
            sys.exit(f"TCIA clinical split: SHA-256 mismatch for {f.name}")
    log(f"TCIA clinical table verified: {len(d)} patients, {len(sealed)} sealed columns")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--only", choices=["waw", "tcia"])
    ap.add_argument("--files", nargs="+", help="WAW-TACE: download only these file keys (for parallel workers)")
    a = ap.parse_args()
    if a.only in (None, "waw"): waw(a.root, a.files)
    if a.only in (None, "tcia"): tcia(a.root); tcia_clinical(a.root)
