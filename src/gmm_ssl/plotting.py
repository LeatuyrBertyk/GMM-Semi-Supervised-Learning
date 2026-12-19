"""Visualisation helpers."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: figures are only saved to disk
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PLOT_COLORS = ["tab:red", "tab:green", "tab:blue", "tab:orange"]


def plot_gmm_preds(
    x: np.ndarray,
    z: np.ndarray,
    with_supervision: bool,
    save_path: str | Path,
    title_suffix: str = "",
) -> Path:
    """Scatter-plot GMM cluster assignments of a 2D dataset and save the figure.

    Points with a negative label are drawn in gray as unlabeled.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    kind = "Semi-supervised" if with_supervision else "Unsupervised"
    ax.set_title(f"{kind} GMM predictions{title_suffix}")
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")

    z = np.asarray(z).astype(int)
    unlabeled = z < 0
    if unlabeled.any():
        ax.scatter(*x[unlabeled].T, marker=".", c="gray", alpha=0.25)
    for j, color in enumerate(PLOT_COLORS):
        mask = z == j
        if mask.any():
            ax.scatter(*x[mask].T, marker=".", c=color, alpha=0.75, label=f"Cluster {j}")

    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    return save_path
