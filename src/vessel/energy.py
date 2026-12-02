"""Energy helpers. All energy maths is done in linear units, never in dB.

NaN means "missing observation". It is never treated as silence.
"""
from __future__ import annotations

import numpy as np


def db_to_lin(db: np.ndarray) -> np.ndarray:
    """dB -> linear energy. NaN stays NaN."""
    return np.power(10.0, np.asarray(db, dtype=np.float64) / 10.0)


def lin_to_db(e: np.ndarray) -> np.ndarray:
    """Linear energy -> dB. Zero or negative energy becomes NaN."""
    e = np.asarray(e, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 10.0 * np.log10(e)
    out[~(e > 0)] = np.nan
    return out


def mix_db(background_db: np.ndarray, added_db: np.ndarray | None) -> np.ndarray:
    """Add a component to a background in linear energy and return dB.

    Cells missing in the background stay missing. Cells missing in the
    added component add no energy.
    """
    bg = db_to_lin(background_db)
    if added_db is None:
        return lin_to_db(bg)
    add = np.nan_to_num(db_to_lin(added_db), nan=0.0)
    return lin_to_db(bg + add)


def share_target(background_db: np.ndarray, added_db: np.ndarray | None,
                 axis: tuple[int, ...] | None = None) -> np.ndarray | float:
    """Target = sum(added E) / sum(total E) over observed mixture cells.

    Use axis=(-2, -1) for a batch shaped (N, 15, 25).
    """
    if added_db is None:
        return 0.0 if axis is None else np.zeros(np.asarray(background_db).shape[0])
    bg = db_to_lin(background_db)
    add = np.nan_to_num(db_to_lin(added_db), nan=0.0)
    observed = np.isfinite(bg)
    add_sum = np.where(observed, add, 0.0).sum(axis=axis)
    tot_sum = np.where(observed, bg + add, 0.0).sum(axis=axis)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(tot_sum > 0, add_sum / tot_sum, 0.0)
