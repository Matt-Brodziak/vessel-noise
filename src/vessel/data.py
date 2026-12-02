"""Data loading. Paths are relative to the repo root."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
SUBMISSIONS = ROOT / "submissions"

TEST_COL = re.compile(r"^m(\d+)_TOL_([0-9.]+)$")
TOL_COL = re.compile(r"^TOL_([0-9.]+)$")


def load_test(path: Path | str = RAW / "Test.csv") -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Return (ids, X, bands). X has shape (N, 15, 25) in dB. Blank cells are NaN."""
    df = pl.read_csv(path, infer_schema_length=0)  # read as text first: blanks -> null
    ids = df["ID"].to_numpy()
    feat = [c for c in df.columns if c != "ID"]
    parsed = [TEST_COL.match(c) for c in feat]
    if not all(parsed):
        bad = [c for c, m in zip(feat, parsed) if not m][:5]
        raise ValueError(f"Unexpected column names: {bad}")
    minutes = sorted({int(m.group(1)) for m in parsed})
    bands = sorted({float(m.group(2)) for m in parsed})
    # Build the column order explicitly: minute, then band.
    lookup = {(int(m.group(1)), float(m.group(2))): c for m, c in zip(parsed, feat)}
    ordered = [lookup[(mi, b)] for mi in minutes for b in bands]
    vals = df.select([pl.col(c).cast(pl.Float64, strict=False) for c in ordered]).to_numpy()
    X = vals.reshape(len(df), len(minutes), len(bands))
    return ids, X, bands


def site_files(acoustics_dir: Path | str = RAW / "acoustics") -> list[Path]:
    return sorted(Path(acoustics_dir).glob("*.parquet"))


def tol_columns(columns: list[str]) -> dict[str, float]:
    """Map TOL_<freq> column names to their centre frequency."""
    return {c: float(m.group(1)) for c in columns if (m := TOL_COL.match(c))}


def scan_site(path: Path | str) -> pl.LazyFrame:
    """Lazy scan of one site's Parquet file. Call .collect() when needed."""
    return pl.scan_parquet(path)
