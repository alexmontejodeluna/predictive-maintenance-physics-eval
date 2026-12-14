"""Download, SHA-256 verify, and load the public synthetic UCI AI4I 2020 dataset."""

from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

UCI_AI4I_URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
EXPECTED_ZIP_SHA256 = "f601f14294bcf190f9d720676b7f0aea46a26cde9ab8ebc7b4f8174d9d26b252"
EXPECTED_CSV_SHA256 = "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"

SENSOR_COLUMNS = (
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)
FAILURE_MODES = ("TWF", "HDF", "PWF", "OSF", "RNF")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def csv_path_in(data_dir: Path | None = None) -> Path:
    base = Path(data_dir) if data_dir is not None else Path.cwd() / "data"
    return base / "ai4i2020.csv"


def download_ai4i(data_dir: Path | None = None, force: bool = False) -> Path:
    base = Path(data_dir) if data_dir is not None else Path.cwd() / "data"
    base.mkdir(parents=True, exist_ok=True)
    target = csv_path_in(base)

    if target.exists() and not force:
        digest = sha256_file(target)
        if digest == EXPECTED_CSV_SHA256:
            return target
        raise ValueError(f"Checksum mismatch on {target}: got {digest}")

    nested = base / "raw" / "ai4i2020.csv"
    if nested.exists() and not force and sha256_file(nested) == EXPECTED_CSV_SHA256:
        target.write_bytes(nested.read_bytes())
        return target

    zip_path = base / "ai4i2020.zip"
    if not zip_path.exists() or force:
        urllib.request.urlretrieve(UCI_AI4I_URL, zip_path)

    zip_sha = sha256_file(zip_path)
    if zip_sha != EXPECTED_ZIP_SHA256:
        raise ValueError(f"Zip checksum mismatch: got {zip_sha}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_bytes = zf.read("ai4i2020.csv")
    target.write_bytes(csv_bytes)

    csv_sha = sha256_file(target)
    if csv_sha != EXPECTED_CSV_SHA256:
        raise ValueError(f"Extracted CSV checksum mismatch: got {csv_sha}")
    return target


def load_ai4i(csv_path: Path | None = None) -> pd.DataFrame:
    path = Path(csv_path) if csv_path is not None else csv_path_in()
    if not path.exists():
        alt = path.parent / "raw" / "ai4i2020.csv"
        if alt.exists():
            path = alt
        else:
            raise FileNotFoundError(f"Dataset not found at {path}. Run `pmaint download` first.")
    return pd.read_csv(path)
