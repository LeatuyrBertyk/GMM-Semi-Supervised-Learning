"""Compare unsupervised and semi-supervised EM for Gaussian Mixture Models.

Usage:
    python src/main.py [--trials 3] [--seed 36] [--alpha 20] [--output-dir results]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from gmm_ssl import (
    init_params,
    load_gmm_dataset,
    plot_gmm_preds,
    run_em,
    run_semi_supervised_em,
    split_labeled,
)

ROOT = Path(__file__).resolve().parent.parent
K = 4  # Number of Gaussians in the mixture model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "ds4_train.csv",
                        help="Path to the training CSV file.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results",
                        help="Directory where figures are written.")
    parser.add_argument("--trials", type=int, default=3,
                        help="Number of random initialisations to compare.")
    parser.add_argument("--seed", type=int, default=36, help="Random seed.")
    parser.add_argument("--alpha", type=float, default=20.0,
                        help="Weight of labeled examples in semi-supervised EM.")
    parser.add_argument("--eps", type=float, default=1e-3, help="Convergence threshold.")
    parser.add_argument("--max-iter", type=int, default=1000, help="Maximum EM iterations.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    x_all, z_all = load_gmm_dataset(args.data)
    x, x_tilde, z_tilde = split_labeled(x_all, z_all)
    print(f"Loaded {len(x_all)} examples: {len(x)} unlabeled, {len(x_tilde)} labeled.\n")

    rows = []
    for t in range(args.trials):
        # Unsupervised EM on the unlabeled examples only
        phi, mu, sigma = init_params(x, K, rng)
        res = run_em(x, phi, mu, sigma, eps=args.eps, max_iter=args.max_iter)
        plot_gmm_preds(x, res.labels, False, args.output_dir / f"unsupervised_{t}.png",
                       title_suffix=f" (trial {t})")
        rows.append(("Unsupervised", t, res.n_iter, res.log_likelihoods[-1]))

        # Semi-supervised EM, same kind of random initialisation
        phi, mu, sigma = init_params(x, K, rng)
        res = run_semi_supervised_em(x, x_tilde, z_tilde, phi, mu, sigma,
                                     alpha=args.alpha, eps=args.eps, max_iter=args.max_iter)
        plot_gmm_preds(x, res.labels, True, args.output_dir / f"semi_supervised_{t}.png",
                       title_suffix=f" (trial {t})")
        rows.append(("Semi-supervised", t, res.n_iter, res.log_likelihoods[-1]))

    print(f"{'Method':<16} {'Trial':>5} {'Iterations':>10} {'Final objective':>16}")
    print("-" * 50)
    for method, t, n_iter, ll in rows:
        print(f"{method:<16} {t:>5} {n_iter:>10} {ll:>16.2f}")
    print(f"\nFigures saved to {args.output_dir}")


if __name__ == "__main__":
    main()
