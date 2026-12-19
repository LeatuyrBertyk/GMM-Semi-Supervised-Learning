"""Gaussian Mixture Models trained with (semi-supervised) Expectation-Maximization."""

from gmm_ssl.data import UNLABELED, load_gmm_dataset, split_labeled
from gmm_ssl.em import (
    EMResult,
    gaussian_log_pdf,
    init_params,
    log_likelihood,
    run_em,
    run_semi_supervised_em,
)
from gmm_ssl.plotting import plot_gmm_preds

__all__ = [
    "UNLABELED",
    "EMResult",
    "gaussian_log_pdf",
    "init_params",
    "load_gmm_dataset",
    "log_likelihood",
    "plot_gmm_preds",
    "run_em",
    "run_semi_supervised_em",
    "split_labeled",
]

__version__ = "1.0.0"
