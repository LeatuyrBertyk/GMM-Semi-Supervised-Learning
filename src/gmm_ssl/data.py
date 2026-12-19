"""Dataset loading utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np

UNLABELED = -1
"""Label value used for unlabeled examples in the CSV files."""


def load_gmm_dataset(csv_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a GMM dataset from a CSV file.

    Columns whose header starts with ``x`` are treated as features and the
    column named ``z`` is treated as the (possibly missing) label.

    Args:
        csv_path: Path to the CSV file.

    Returns:
        x: Feature matrix of shape ``(m, n)``.
        z: Label vector of shape ``(m,)``; unlabeled rows contain ``UNLABELED``.
    """
    with open(csv_path, encoding="utf-8") as fh:
        headers = fh.readline().strip().split(",")

    x_cols = [i for i, h in enumerate(headers) if h.startswith("x")]
    z_cols = [i for i, h in enumerate(headers) if h == "z"]

    x = np.loadtxt(csv_path, delimiter=",", skiprows=1, usecols=x_cols, dtype=float, ndmin=2)
    z = np.loadtxt(csv_path, delimiter=",", skiprows=1, usecols=z_cols, dtype=int, ndmin=1)
    return x, z.reshape(-1)


def split_labeled(
    x: np.ndarray, z: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split a dataset into unlabeled and labeled parts.

    Returns:
        x_unlabeled: Shape ``(m, n)``.
        x_labeled: Shape ``(m_tilde, n)``.
        z_labeled: Shape ``(m_tilde,)``.
    """
    labeled = z != UNLABELED
    return x[~labeled], x[labeled], z[labeled]
