"""Expectation-Maximization for Gaussian Mixture Models.

Implements both the classical (unsupervised) EM algorithm and its
semi-supervised extension, in which a small set of labeled examples is
weighted by a hyperparameter ``alpha`` in the objective

    l_semi-sup(theta) = l_unsup(theta) + alpha * l_sup(theta).

See ``docs/semi-supervised-em-gmm.pdf`` for the full derivation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class EMResult:
    """Output of an EM run.

    Attributes:
        w: Posterior responsibilities of shape ``(m, k)``; ``w[i, j]`` is the
            probability that example ``i`` belongs to Gaussian ``j``.
        phi: Mixture weights of shape ``(k,)``.
        mu: Means of shape ``(k, n)``.
        sigma: Covariances of shape ``(k, n, n)``.
        n_iter: Number of iterations performed.
        log_likelihoods: Objective value after each iteration.
    """

    w: np.ndarray
    phi: np.ndarray
    mu: np.ndarray
    sigma: np.ndarray
    n_iter: int
    log_likelihoods: list[float]

    @property
    def labels(self) -> np.ndarray:
        """Hard cluster assignments of shape ``(m,)``."""
        return np.argmax(self.w, axis=1)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def gaussian_log_pdf(x: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Log-density of a multivariate normal evaluated at each row of ``x``."""
    n = x.shape[1]
    diff = x - mu
    _, logdet = np.linalg.slogdet(sigma)
    maha = np.sum(diff @ np.linalg.inv(sigma) * diff, axis=1)
    return -0.5 * (n * np.log(2 * np.pi) + logdet + maha)


def _log_joint(x: np.ndarray, phi: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Return ``log p(x, z=j)`` for every example and component, shape ``(m, k)``."""
    return np.stack(
        [np.log(phi[j]) + gaussian_log_pdf(x, mu[j], sigma[j]) for j in range(len(phi))],
        axis=1,
    )


def _logsumexp(a: np.ndarray) -> np.ndarray:
    a_max = np.max(a, axis=1, keepdims=True)
    return (a_max + np.log(np.sum(np.exp(a - a_max), axis=1, keepdims=True))).ravel()


def _e_step(x, phi, mu, sigma) -> tuple[np.ndarray, float]:
    """Compute responsibilities and the marginal log-likelihood of ``x``."""
    log_p = _log_joint(x, phi, mu, sigma)
    log_norm = _logsumexp(log_p)
    w = np.exp(log_p - log_norm[:, None])
    return w, float(np.sum(log_norm))


def log_likelihood(x: np.ndarray, phi: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    """Marginal log-likelihood ``sum_i log sum_z p(x_i, z)``."""
    return float(np.sum(_logsumexp(_log_joint(x, phi, mu, sigma))))


def _supervised_log_likelihood(x_tilde, z_tilde, phi, mu, sigma) -> float:
    """Full log-likelihood ``sum_i log p(x_tilde_i, z_tilde_i)``."""
    log_p = _log_joint(x_tilde, phi, mu, sigma)
    return float(np.sum(log_p[np.arange(len(z_tilde)), z_tilde]))


def init_params(
    x: np.ndarray, k: int, rng: np.random.Generator | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Initialise GMM parameters.

    The examples are split uniformly at random into ``k`` groups; each
    component's mean and covariance are the sample statistics of one group.
    Mixture weights are uniform.

    Returns:
        phi ``(k,)``, mu ``(k, n)``, sigma ``(k, n, n)``.
    """
    rng = np.random.default_rng() if rng is None else rng
    groups = np.array_split(rng.permutation(x.shape[0]), k)
    mu = np.stack([x[g].mean(axis=0) for g in groups])
    sigma = np.stack([np.cov(x[g], rowvar=False, bias=True) for g in groups])
    phi = np.full(k, 1.0 / k)
    return phi, mu, sigma


# --------------------------------------------------------------------------- #
# EM algorithms
# --------------------------------------------------------------------------- #
def run_em(
    x: np.ndarray,
    phi: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    eps: float = 1e-3,
    max_iter: int = 1000,
) -> EMResult:
    """Unsupervised EM for a GMM.

    Iterates until the absolute change in log-likelihood is below ``eps``
    or ``max_iter`` iterations have been performed.
    """
    phi, mu, sigma = phi.copy(), mu.copy(), sigma.copy()
    k = len(phi)
    history: list[float] = []
    prev_ll = None
    w = np.full((x.shape[0], k), 1.0 / k)

    for _ in range(max_iter):
        # E-step
        w, _ = _e_step(x, phi, mu, sigma)

        # M-step
        nk = w.sum(axis=0)
        phi = nk / x.shape[0]
        mu = (w.T @ x) / nk[:, None]
        for j in range(k):
            diff = x - mu[j]
            sigma[j] = (w[:, j, None] * diff).T @ diff / nk[j]

        # Convergence check
        ll = log_likelihood(x, phi, mu, sigma)
        history.append(ll)
        if prev_ll is not None and abs(ll - prev_ll) < eps:
            break
        prev_ll = ll

    return EMResult(w, phi, mu, sigma, len(history), history)


def run_semi_supervised_em(
    x: np.ndarray,
    x_tilde: np.ndarray,
    z_tilde: np.ndarray,
    phi: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    alpha: float = 20.0,
    eps: float = 1e-3,
    max_iter: int = 1000,
) -> EMResult:
    """Semi-supervised EM for a GMM.

    Args:
        x: Unlabeled examples, shape ``(m, n)``.
        x_tilde: Labeled examples, shape ``(m_tilde, n)``.
        z_tilde: Integer labels in ``[0, k)``, shape ``(m_tilde,)``.
        phi, mu, sigma: Initial parameters (see :func:`init_params`).
        alpha: Weight of the labeled examples in the objective.
        eps: Convergence threshold on the change of the objective.
        max_iter: Maximum number of iterations.
    """
    phi, mu, sigma = phi.copy(), mu.copy(), sigma.copy()
    z_tilde = np.asarray(z_tilde, dtype=int).reshape(-1)
    k = len(phi)
    m, m_tilde = x.shape[0], x_tilde.shape[0]
    one_hot = np.eye(k)[z_tilde]  # (m_tilde, k)
    history: list[float] = []
    prev_ll = None
    w = np.full((m, k), 1.0 / k)

    for _ in range(max_iter):
        # E-step (only unlabeled examples have latent variables)
        w, _ = _e_step(x, phi, mu, sigma)

        # M-step: labeled examples act as hard assignments weighted by alpha
        weights = np.vstack([w, alpha * one_hot])  # (m + m_tilde, k)
        data = np.vstack([x, x_tilde])
        nk = weights.sum(axis=0)
        phi = nk / (m + alpha * m_tilde)
        mu = (weights.T @ data) / nk[:, None]
        for j in range(k):
            diff = data - mu[j]
            sigma[j] = (weights[:, j, None] * diff).T @ diff / nk[j]

        # Convergence check on the semi-supervised objective
        ll = log_likelihood(x, phi, mu, sigma) + alpha * _supervised_log_likelihood(
            x_tilde, z_tilde, phi, mu, sigma
        )
        history.append(ll)
        if prev_ll is not None and abs(ll - prev_ll) < eps:
            break
        prev_ll = ll

    return EMResult(w, phi, mu, sigma, len(history), history)
