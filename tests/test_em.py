import numpy as np
import pytest

from gmm_ssl import (
    UNLABELED,
    gaussian_log_pdf,
    init_params,
    load_gmm_dataset,
    run_em,
    run_semi_supervised_em,
    split_labeled,
)

MEANS = np.array([[-4.0, 0.0], [4.0, 0.0], [0.0, 5.0]])


@pytest.fixture
def blobs():
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(m, 0.6, size=(150, 2)) for m in MEANS])
    z = np.repeat(np.arange(len(MEANS)), 150)
    return x, z


def test_gaussian_log_pdf_matches_closed_form():
    x = np.array([[0.0, 0.0], [1.0, -1.0]])
    mu = np.zeros(2)
    sigma = np.eye(2)
    expected = -np.log(2 * np.pi) - 0.5 * np.sum(x**2, axis=1)
    np.testing.assert_allclose(gaussian_log_pdf(x, mu, sigma), expected)


def test_init_params_shapes(blobs):
    x, _ = blobs
    phi, mu, sigma = init_params(x, 3, np.random.default_rng(1))
    assert phi.shape == (3,) and np.isclose(phi.sum(), 1)
    assert mu.shape == (3, 2)
    assert sigma.shape == (3, 2, 2)


def test_em_log_likelihood_is_monotonic(blobs):
    x, _ = blobs
    res = run_em(x, *init_params(x, 3, np.random.default_rng(2)))
    ll = np.array(res.log_likelihoods)
    assert np.all(np.diff(ll) >= -1e-8)
    np.testing.assert_allclose(res.w.sum(axis=1), 1.0)
    np.testing.assert_allclose(res.phi.sum(), 1.0)


def test_semi_supervised_em_recovers_labels(blobs):
    x, z = blobs
    rng = np.random.default_rng(3)
    labeled = rng.choice(len(x), size=15, replace=False)
    z_obs = np.full_like(z, UNLABELED)
    z_obs[labeled] = z[labeled]

    x_u, x_l, z_l = split_labeled(x, z_obs)
    res = run_semi_supervised_em(x_u, x_l, z_l, *init_params(x_u, 3, rng))

    ll = np.array(res.log_likelihoods)
    assert np.all(np.diff(ll) >= -1e-8)
    # Labels are anchored by supervision, so no permutation matching is needed.
    accuracy = np.mean(res.labels == z[z_obs == UNLABELED])
    assert accuracy > 0.98


def test_load_gmm_dataset(tmp_path):
    csv = tmp_path / "d.csv"
    csv.write_text("x_1,x_2,z\n0.5,1.0,-1\n2.0,3.0,1\n")
    x, z = load_gmm_dataset(csv)
    assert x.shape == (2, 2)
    np.testing.assert_array_equal(z, [-1, 1])
