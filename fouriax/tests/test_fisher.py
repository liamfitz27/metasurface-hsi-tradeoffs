"""Tests for fouriax.analysis (Fisher information, sensitivity, tolerance)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from fouriax.analysis import (
    cramer_rao_bound,
    d_optimality,
    fisher_block,
    fisher_diagonal,
    fisher_information,
    gaussian_fisher_information,
    jacobian_matrix,
    linearize_gaussian_fisher,
    linearize_poisson_fisher,
    matrix_free_d_optimality,
    parameter_tolerance,
    poisson_fisher_information,
    randomized_fisher_spectrum,
    sensitivity_map,
)

# ---------------------------------------------------------------------------
# Jacobian
# ---------------------------------------------------------------------------


def test_jacobian_linear():
    """Jacobian of a linear map y = Ax should be A."""
    A = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

    def forward(params):
        return A @ params

    params = jnp.array([1.0, 1.0])
    jac = jacobian_matrix(forward, params)
    assert jac.shape == (3, 2)
    np.testing.assert_allclose(jac, A, atol=1e-5)


# ---------------------------------------------------------------------------
# Closed-form FIM
# ---------------------------------------------------------------------------


def test_fim_linear():
    """The deterministic unit-weight FIM is J^T J."""
    A = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

    def forward(params):
        return A @ params

    params = jnp.zeros(2)
    fim = fisher_information(forward, params)
    expected = A.T @ A
    np.testing.assert_allclose(fim, expected, atol=1e-5)


# ---------------------------------------------------------------------------
# Explicit Gaussian and Poisson FIMs
# ---------------------------------------------------------------------------


def test_gaussian_fim_with_diagonal_variance():
    """Known independent Gaussian variances weight each Jacobian row."""
    A = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    variance = jnp.array([1.0, 2.0, 4.0])

    fim = gaussian_fisher_information(lambda p: A @ p, jnp.zeros(2), variance=variance)
    expected = A.T @ (A / variance[:, None])
    np.testing.assert_allclose(fim, expected, atol=1e-5)


def test_gaussian_fim_with_full_covariance():
    """A full Gaussian covariance is applied through a linear solve."""
    A = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    covariance = jnp.array([[2.0, 0.5], [0.5, 1.5]])

    fim = gaussian_fisher_information(lambda p: A @ p, jnp.zeros(2), covariance=covariance)
    expected = A.T @ jnp.linalg.solve(covariance, A)
    np.testing.assert_allclose(fim, expected, atol=1e-5)


def test_poisson_fim_matches_expected_information():
    """Independent Poisson FIM uses the inverse expected-count weighting."""
    A = jnp.array([[1.0, 0.2], [0.3, 1.5], [1.0, 1.0]])
    params = jnp.array([0.2, -0.1])

    def mean_fn(p):
        return jnp.exp(A @ p)

    mean = mean_fn(params)
    jac = jax.jacobian(mean_fn)(params)
    fim = poisson_fisher_information(mean_fn, params)
    expected = jac.T @ (jac / mean[:, None])
    np.testing.assert_allclose(fim, expected, atol=1e-5)


def test_poisson_fim_rejects_negative_means():
    """Poisson expected counts must be nonnegative."""
    with np.testing.assert_raises(ValueError):
        poisson_fisher_information(lambda p: p, jnp.array([-1.0, 1.0]))


def test_gaussian_fisher_operator_matches_dense_and_adjoint():
    """The Gaussian matrix-free operator agrees with the exact dense FIM."""
    A = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    variance = jnp.array([1.0, 2.0, 4.0])
    params = jnp.zeros(2)
    operator = linearize_gaussian_fisher(lambda p: A @ p, params, variance=variance)
    dense = gaussian_fisher_information(lambda p: A @ p, params, variance=variance)

    vector = jnp.array([0.4, -0.7])
    measurement_vector = jnp.array([0.2, -0.4, 0.8])
    np.testing.assert_allclose(operator.fisher_matvec(vector), dense @ vector, atol=1e-5)
    np.testing.assert_allclose(
        jnp.vdot(operator.matvec(vector), measurement_vector),
        jnp.vdot(vector, operator.rmatvec(measurement_vector)),
        atol=1e-5,
    )
    np.testing.assert_allclose(operator.fisher_matrix(), dense, atol=1e-5)


def test_poisson_fisher_operator_matches_dense():
    """The Poisson matrix-free operator agrees with the exact dense FIM."""
    A = jnp.array([[1.0, 0.2], [0.3, 1.5], [1.0, 1.0]])
    params = jnp.array([0.2, -0.1])

    def mean_fn(p):
        return jnp.exp(A @ p)

    operator = linearize_poisson_fisher(mean_fn, params)
    dense = poisson_fisher_information(mean_fn, params)
    vector = jnp.array([-0.5, 0.9])
    np.testing.assert_allclose(operator.fisher_matvec(vector), dense @ vector, atol=1e-5)
    measurement_vector = jnp.array([0.4, -0.2, 0.7])
    np.testing.assert_allclose(
        jnp.vdot(operator.matvec(vector), measurement_vector),
        jnp.vdot(vector, operator.rmatvec(measurement_vector)),
        atol=1e-5,
    )


def test_full_covariance_fisher_operator_matches_dense():
    """Correlated Gaussian noise is handled by triangular solves in products."""
    A = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    covariance = jnp.array([[2.0, 0.5], [0.5, 1.5]])
    operator = linearize_gaussian_fisher(
        lambda p: A @ p, jnp.zeros(2), covariance=covariance
    )
    dense = gaussian_fisher_information(
        lambda p: A @ p, jnp.zeros(2), covariance=covariance
    )
    np.testing.assert_allclose(operator.fisher_matrix(), dense, atol=1e-5)


def test_fisher_block_and_diagonal_helpers():
    """Selected blocks and diagonal estimates use only operator products."""
    A = jnp.array([[1.0, 2.0, 0.5], [0.2, 1.5, 2.0], [1.0, 0.0, 1.0], [0.3, 0.7, 1.2]])
    operator = linearize_gaussian_fisher(lambda p: A @ p, jnp.zeros(3))
    dense = A.T @ A
    indices = jnp.array([0, 2])

    np.testing.assert_allclose(
        fisher_block(operator, indices), dense[jnp.ix_(indices, indices)], atol=1e-5
    )
    np.testing.assert_allclose(fisher_diagonal(operator), jnp.diag(dense), atol=1e-5)
    np.testing.assert_allclose(
        fisher_diagonal(operator, indices=indices), jnp.diag(dense)[indices], atol=1e-5
    )

    estimate = fisher_diagonal(
        operator,
        method="hutchinson",
        num_probes=1024,
        key=jax.random.PRNGKey(4),
    )
    np.testing.assert_allclose(estimate, jnp.diag(dense), rtol=0.08, atol=0.08)


def test_randomized_spectrum_and_matrix_free_d_optimality():
    """Full-rank randomized D-optimality matches the dense objective."""
    A = jnp.array([[1.0, 2.0, 0.5], [0.2, 1.5, 2.0], [1.0, 0.0, 1.0], [0.3, 0.7, 1.2]])
    params = jnp.zeros(3)
    operator = linearize_gaussian_fisher(lambda p: A @ p, params)
    singular_values, vectors = randomized_fisher_spectrum(
        operator, rank=3, oversample=2, power_iterations=1, key=jax.random.PRNGKey(5)
    )
    np.testing.assert_allclose(
        jnp.sort(singular_values),
        jnp.sort(jnp.linalg.svd(A, compute_uv=False)),
        rtol=1e-3,
        atol=1e-3,
    )
    assert vectors.shape == (3, 3)

    prior_precision = jnp.array([1.5, 2.0, 0.8])
    matrix_free = matrix_free_d_optimality(
        operator,
        prior_precision=prior_precision,
        rank=3,
        oversample=2,
        key=jax.random.PRNGKey(6),
    )
    dense = d_optimality(A.T @ A, prior_precision=prior_precision)
    np.testing.assert_allclose(matrix_free, dense, rtol=2e-3, atol=2e-3)

    scalar_prior = matrix_free_d_optimality(
        operator,
        prior_covariance=2.0,
        rank=3,
        oversample=2,
        key=jax.random.PRNGKey(7),
        relative_to_prior=False,
    )
    dense_scalar_prior = d_optimality(
        A.T @ A, prior_covariance=2.0, relative_to_prior=False
    )
    np.testing.assert_allclose(scalar_prior, dense_scalar_prior, rtol=2e-3, atol=2e-3)


def test_matrix_free_d_optimality_is_differentiable():
    """JAX gradients flow through the randomized operator objective."""
    A = jnp.array([[1.0, 2.0], [0.3, 1.5], [1.0, 0.2]])
    key = jax.random.PRNGKey(8)

    def objective(params):
        operator = linearize_gaussian_fisher(lambda p: A @ p, params)
        return matrix_free_d_optimality(
            operator, prior_precision=1.0, rank=2, oversample=1, key=key
        )

    gradient = jax.grad(objective)(jnp.array([0.1, -0.2]))
    assert gradient.shape == (2,)
    assert jnp.all(jnp.isfinite(gradient))


# ---------------------------------------------------------------------------
# CRB and D-optimality
# ---------------------------------------------------------------------------


def test_crb_diagonal():
    """Diagonal FIM → CRB is element-wise reciprocal."""
    diag_vals = jnp.array([2.0, 5.0, 10.0])
    fim = jnp.diag(diag_vals)
    crb = cramer_rao_bound(fim, regularize=0.0)
    expected = 1.0 / diag_vals
    np.testing.assert_allclose(crb, expected, atol=1e-5)


def test_d_optimality_matches_slogdet():
    """D-optimality should match jnp.linalg.slogdet."""
    fim = jnp.array([[4.0, 1.0], [1.0, 3.0]])
    d_opt = d_optimality(fim)
    _, expected = jnp.linalg.slogdet(fim)
    np.testing.assert_allclose(d_opt, expected, atol=1e-6)


def test_d_optimality_with_prior_covariance_matches_information_gain():
    """Prior-aware D-optimality should equal log det(I + Σ_prior FIM)."""
    fim = jnp.array([[2.0, 0.3], [0.3, 1.5]])
    sigma_prior = jnp.array([4.0, 9.0])
    d_opt = d_optimality(fim, prior_covariance=sigma_prior)
    _, expected = jnp.linalg.slogdet(jnp.eye(2) + jnp.diag(sigma_prior) @ fim)
    np.testing.assert_allclose(d_opt, expected, atol=1e-6)


def test_d_optimality_with_prior_precision_matches_posterior_precision():
    """Relative baseline can be disabled to return posterior precision log-det."""
    fim = jnp.array([[1.5, 0.2], [0.2, 0.9]])
    lambda_prior = jnp.array([2.0, 3.0])
    d_opt = d_optimality(fim, prior_precision=lambda_prior, relative_to_prior=False)
    _, expected = jnp.linalg.slogdet(fim + jnp.diag(lambda_prior))
    np.testing.assert_allclose(d_opt, expected, atol=1e-6)


# ---------------------------------------------------------------------------
# Sensitivity and tolerance
# ---------------------------------------------------------------------------


def test_sensitivity_map_finite_diff():
    """Sensitivity map should agree with finite-difference approximation."""
    A = jnp.array([[1.0, 3.0], [2.0, 1.0]])

    def forward(params):
        return A @ params

    params = jnp.array([1.0, 1.0])
    sens = sensitivity_map(forward, params)

    # For linear y = Ax, sensitivity of param j is ||A[:, j]||
    expected = jnp.sqrt(jnp.sum(A ** 2, axis=0))
    np.testing.assert_allclose(sens, expected, atol=1e-5)


def test_tolerance_inverse_of_sensitivity():
    """tolerance * sensitivity ≈ target_change."""
    A = jnp.array([[1.0, 3.0], [2.0, 1.0]])

    def forward(params):
        return A @ params

    params = jnp.array([1.0, 1.0])
    target = 0.01

    sens = sensitivity_map(forward, params)
    tol = parameter_tolerance(forward, params, target_change=target)

    product = sens * tol
    np.testing.assert_allclose(product, target, atol=1e-5)


# ---------------------------------------------------------------------------
# Differentiability
# ---------------------------------------------------------------------------


def test_fim_differentiable():
    """Verify jax.grad flows through the FIM computation."""

    def objective(params):
        def forward(p):
            return jnp.array([p[0] * p[1], p[0] + p[1]])

        fim = fisher_information(forward, params)
        return d_optimality(fim)

    params = jnp.array([1.0, 2.0])
    grad = jax.grad(objective)(params)
    assert grad.shape == (2,)
    assert jnp.all(jnp.isfinite(grad))


def test_poisson_fim_differentiable():
    """Verify jax.grad flows through the Poisson FIM computation."""

    def objective(params):
        fim = poisson_fisher_information(lambda p: jnp.exp(p), params)
        return d_optimality(fim)

    params = jnp.array([1.0, 2.0])
    grad = jax.grad(objective)(params)
    assert grad.shape == (2,)
    assert jnp.all(jnp.isfinite(grad))
