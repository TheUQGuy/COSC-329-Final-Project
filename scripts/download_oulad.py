"""Download the Open University Learning Analytics Dataset (OULAD) into data/raw/.

    python scripts/download_oulad.py

Sources, tried in order:
  1. Kaggle via kagglehub: anlgrbz/student-demographics-online-education-dataoulad
     Public datasets usually download without an account. If Kaggle asks for
     credentials, create an API token at https://www.kaggle.com/settings and put
     KAGGLE_USERNAME and KAGGLE_KEY in .env (docker-compose passes them through).
  2. UCI mirror (zip), with retries that resume a cut-off download.

If both fail, download the zip manually from https://archive.ics.uci.edu/dataset/349
and unzip it so the seven CSVs sit directly in data/raw/.

OULAD is licensed CC-BY 4.0 (Kuzilek, Hlosta & Zdrahal, 2017, Scientific Data 4:170171).
"""
from __future__ import annotations

import io
import shutil
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
EXPECTED = [
    "assessments.csv", "courses.csv", "studentAssessment.csv", "studentInfo.csv",
    "studentRegistration.csv", "studentVle.csv", "vle.csv",
]
KAGGLE_DATASET = "anlgrbz/student-demographics-online-education-dataoulad"
UCI_URL = "https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip"


def missing_files() -> list[str]:
    return [f for f in EXPECTED if not (RAW_DIR / f).exists()]


def copy_csvs_from(folder: Path) -> None:
    """Find each expected CSV anywhere under folder (case-insensitive) and copy it to RAW_DIR."""
    by_name = {p.name.lower(): p for p in folder.rglob("*.csv")}
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for f in EXPECTED:
        src = by_name.get(f.lower())
        if src:
            shutil.copy2(src, RAW_DIR / f)


def from_kaggle() -> None:
    import kagglehub

    path = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    print(f"  kagglehub downloaded to {path}")
    # Some uploads ship the CSVs inside a zip; unpack any we find.
    for z in path.rglob("*.zip"):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(z.with_suffix(""))
    copy_csvs_from(path)


def download_with_resume(url: str, dest: Path, attempts: int = 5) -> None:
    """Stream url to dest, resuming with an HTTP Range request if the connection drops."""
    for attempt in range(1, attempts + 1):
        have = dest.stat().st_size if dest.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                mode = "ab" if have and r.status == 206 else "wb"  # server may ignore Range
                with open(dest, mode) as f:
                    shutil.copyfileobj(r, f, length=1 << 20)
            return
        except Exception as e:  # noqa: BLE001 - retry any network failure
            print(f"  attempt {attempt}/{attempts} failed: {e}")
            if attempt == attempts:
                raise
            time.sleep(2 ** attempt)


def extract_zip(zf: zipfile.ZipFile, out: Path) -> None:
    """Extract, descending into nested zips (the UCI archive nests the CSVs)."""
    zf.extractall(out)
    for info in zf.infolist():
        if info.filename.endswith(".zip"):
            extract_zip(zipfile.ZipFile(io.BytesIO(zf.read(info))), out)


def from_uci() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        download_with_resume(UCI_URL, tmp / "oulad.zip")
        with zipfile.ZipFile(tmp / "oulad.zip") as zf:
            extract_zip(zf, tmp / "x")
        copy_csvs_from(tmp / "x")


def main() -> int:
    if not missing_files():
        print(f"OULAD already present in {RAW_DIR}")
        return 0

    for name, fn in [("Kaggle (kagglehub)", from_kaggle), ("UCI mirror", from_uci)]:
        print(f"Trying {name}")
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - report and fall through to the next source
            print(f"  failed: {e}")
        missing = missing_files()
        if not missing:
            print(f"OULAD ready in {RAW_DIR}: all {len(EXPECTED)} CSVs present")
            return 0
        print(f"  still missing: {missing}")

    print("All sources failed; see manual steps in this script's docstring.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
