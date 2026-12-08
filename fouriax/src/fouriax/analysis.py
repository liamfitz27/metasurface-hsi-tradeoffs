"""Fisher information, sensitivity analysis, and design optimality utilities.

The Fisher-information helpers use deterministic Jacobians with explicit
Gaussian or Poisson measurement models.  Keeping the noise model explicit is
important for optical design: a unit-weight Jacobian objective is not the same
as a photon-counting objective when the expected counts vary strongly across a
detector.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal, TypeVar, cast

import jax
import jax.numpy as jnp

ParamsT = TypeVar("ParamsT")


def focal_spot_loss(
    intensity: jnp.ndarray,
    target_xy: tuple[int, int],
    window_px: int = 2,
    eps: float = 1e-12,
) -> jnp.ndarray:
    """Return one minus the fraction of power in a target focal window."""
    if window_px < 0:
        raise ValueError("window_px must be >= 0")

    arr = jnp.asarray(intensity)
    if arr.ndim == 3:
        arr2d = jnp.sum(arr, axis=0)
    elif arr.ndim == 2:
        arr2d = arr
    else:
        raise ValueError("intensity must have shape (ny, nx) or (num_channels, ny, nx)")

    ny, nx = arr2d.shape
    tx, ty = int(target_xy[0]), int(target_xy[1])
    x = jnp.arange(nx)
    y = jnp.arange(ny)
    xmask = (x >= (tx - window_px)) & (x <= (tx + window_px))
    ymask = (y >= (ty - window_px)) & (y <= (ty + window_px))
    mask = ymask[:, None] & xmask[None, :]
    spot_power = jnp.sum(arr2d * mask.astype(arr2d.dtype))
    total_power = jnp.sum(arr2d)
    return 1.0 - spot_power / (total_power + eps)


def _flatten_params(params: Any) -> tuple[jnp.ndarray, Callable[[jnp.ndarray], Any]]:
    """Flatten a pytree into a 1-D vector and return an unflatten function."""
    leaves, treedef = jax.tree_util.tree_flatten(params)
    shapes = [leaf.shape for leaf in leaves]
    sizes = [leaf.size for leaf in leaves]

    flat = jnp.concatenate([leaf.ravel() for leaf in leaves])

    def unflatten(flat_vec: jnp.ndarray) -> Any:
        splits = jnp.cumsum(jnp.array(sizes[:-1]))
        flat_leaves = jnp.split(flat_vec, splits)
        reshaped = [leaf.reshape(shape) for leaf, shape in zip(flat_leaves, shapes, strict=True)]
        return jax.tree_util.tree_unflatten(treedef, reshaped)

    return flat, unflatten


def jacobian_matrix(
    forward_fn: Callable[[Any], jnp.ndarray],
    params: Any,
    *,
    mode: Literal["forward", "reverse"] = "reverse",
) -> jnp.ndarray:
    """Compute the Jacobian d(output)/d(params).

    The parameter pytree is flattened internally, so the returned Jacobian has
    shape ``(n_outputs, n_params)`` regardless of pytree structure.

    Args:
        forward_fn: Maps params → 1-D output array.
        params: Parameter pytree to differentiate with respect to.
        mode: ``"reverse"`` (default) uses ``jax.jacobian``; ``"forward"``
            uses ``jax.jacfwd``.  Reverse is faster when ``n_outputs > n_params``.

    Returns:
        Jacobian array of shape ``(n_outputs, n_params)``.
    """
    flat_params, unflatten = _flatten_params(params)

    def flat_forward(flat_vec: jnp.ndarray) -> jnp.ndarray:
        return forward_fn(unflatten(flat_vec)).ravel()

    jac_fn = jax.jacobian if mode == "reverse" else jax.jacfwd
    return cast(jnp.ndarray, jac_fn(flat_forward)(flat_params))


def _validate_positive_weights(values: jnp.ndarray, *, name: str) -> None:
    """Validate static positive weights while remaining compatible with JAX tracing."""
    if isinstance(values, jax.core.Tracer):
        return
    if not bool(jnp.all(jnp.isfinite(values))) or not bool(jnp.all(values > 0.0)):
        raise ValueError(f"{name} must contain finite, strictly positive values")


def _validate_nonnegative_mean(values: jnp.ndarray, *, name: str) -> None:
    """Validate a Poisson mean while remaining compatible with JAX tracing."""
    if isinstance(values, jax.core.Tracer):
        return
    if not bool(jnp.all(jnp.isfinite(values))) or not bool(jnp.all(values >= 0.0)):
        raise ValueError(f"{name} must contain finite, nonnegative values")


@dataclass(frozen=True)
class FisherOperator:
    """Matrix-free weighted-Jacobian and Fisher-information operator.

    ``matvec`` and ``rmatvec`` apply the weighted Jacobian ``B`` and its
    adjoint ``B.T`` respectively.  ``fisher_matvec`` applies the Fisher
    matrix ``F = B.T @ B`` without materializing either ``B`` or ``F``.
    The weighting is determined by :func:`linearize_gaussian_fisher` or
    :func:`linearize_poisson_fisher`.
    """

    parameter_size: int
    measurement_size: int
    parameter_dtype: jnp.dtype
    measurement_dtype: jnp.dtype
    mean: jnp.ndarray
    weighted_jvp_fn: Callable[[jnp.ndarray], jnp.ndarray]
    weighted_vjp_fn: Callable[[jnp.ndarray], jnp.ndarray]

    @property
    def in_shape(self) -> tuple[int, ...]:
        """Parameter-space shape, matching :class:`fouriax.LinearOperator`."""
        return (self.parameter_size,)

    @property
    def out_shape(self) -> tuple[int, ...]:
        """Weighted measurement-space shape."""
        return (self.measurement_size,)

    @property
    def in_dtype(self) -> jnp.dtype:
        """Parameter-space dtype, matching :class:`fouriax.LinearOperator`."""
        return self.parameter_dtype

    @property
    def out_dtype(self) -> jnp.dtype:
        """Weighted measurement-space dtype."""
        return self.measurement_dtype

    @property
    def shape(self) -> tuple[int, int]:
        """Square Fisher-matrix shape."""
        return (self.parameter_size, self.parameter_size)

    def matvec(self, vector: jnp.ndarray) -> jnp.ndarray:
        """Apply the weighted Jacobian to one parameter-space vector."""
        vector = jnp.asarray(vector, dtype=self.parameter_dtype)
        if vector.shape != (self.parameter_size,):
            raise ValueError(
                f"matvec expects shape ({self.parameter_size},), got {vector.shape}"
            )
        return self.weighted_jvp_fn(vector)

    def rmatvec(self, vector: jnp.ndarray) -> jnp.ndarray:
        """Apply the weighted-Jacobian adjoint to one measurement vector."""
        vector = jnp.asarray(vector, dtype=self.measurement_dtype)
        if vector.shape != (self.measurement_size,):
            raise ValueError(
                f"rmatvec expects shape ({self.measurement_size},), got {vector.shape}"
            )
        return self.weighted_vjp_fn(vector)

    def matmat(self, matrix: jnp.ndarray) -> jnp.ndarray:
        """Apply the weighted Jacobian to a stack of column vectors."""
        matrix = jnp.asarray(matrix, dtype=self.parameter_dtype)
        if matrix.ndim != 2 or matrix.shape[0] != self.parameter_size:
            raise ValueError(
                f"matmat expects shape ({self.parameter_size}, k), got {matrix.shape}"
            )
        return jax.vmap(self.matvec, in_axes=1, out_axes=1)(matrix)

    def rmatmat(self, matrix: jnp.ndarray) -> jnp.ndarray:
        """Apply the weighted-Jacobian adjoint to a stack of columns."""
        matrix = jnp.asarray(matrix, dtype=self.measurement_dtype)
        if matrix.ndim != 2 or matrix.shape[0] != self.measurement_size:
            raise ValueError(
                "rmatmat expects shape "
                f"({self.measurement_size}, k), got {matrix.shape}"
            )
        return jax.vmap(self.rmatvec, in_axes=1, out_axes=1)(matrix)

    def fisher_matvec(self, vector: jnp.ndarray) -> jnp.ndarray:
        """Apply ``F = B.T @ B`` to one parameter-space vector."""
        return self.rmatvec(self.matvec(vector))

    def fisher_matmat(self, matrix: jnp.ndarray) -> jnp.ndarray:
        """Apply the Fisher matrix to a stack of parameter vectors."""
        return self.rmatmat(self.matmat(matrix))

    def normal(self, vector: jnp.ndarray) -> jnp.ndarray:
        """Alias for :meth:`fisher_matvec` following ``LinearOperator``."""
        return self.fisher_matvec(vector)

    def fisher_matrix(self) -> jnp.ndarray:
        """Materialize the Fisher matrix (use only for moderate dimensions)."""
        basis = jnp.eye(self.parameter_size, dtype=self.parameter_dtype)
        return self.fisher_matmat(basis)

    def to_dense(self) -> jnp.ndarray:
        """Alias for :meth:`fisher_matrix`."""
        return self.fisher_matrix()


def _build_fisher_operator(
    forward_fn: Callable[[Any], jnp.ndarray],
    params: Any,
    *,
    variance: jnp.ndarray | float | None = None,
    covariance: jnp.ndarray | None = None,
    poisson_eps: float | None = None,
) -> FisherOperator:
    """Construct a weighted-Jacobian operator shared by all FIM models."""
    if poisson_eps is not None and (variance is not None or covariance is not None):
        raise ValueError("Poisson weighting cannot be combined with Gaussian weights")
    if variance is not None and covariance is not None:
        raise ValueError("provide at most one of variance or covariance")
    if poisson_eps is not None and poisson_eps <= 0.0:
        raise ValueError("eps must be strictly positive")

    flat_params, unflatten = _flatten_params(params)

    def flat_forward(flat_vec: jnp.ndarray) -> jnp.ndarray:
        return jnp.asarray(forward_fn(unflatten(flat_vec))).ravel()

    mean, jvp_fn = jax.linearize(flat_forward, flat_params)
    mean = cast(jnp.ndarray, mean)
    _, vjp_fn = jax.vjp(flat_forward, flat_params)
    measurement_size = int(mean.shape[0])
    parameter_size = int(flat_params.shape[0])

    if poisson_eps is not None:
        _validate_nonnegative_mean(mean, name="Poisson mean")
        sqrt_weight = jnp.reciprocal(jnp.sqrt(jnp.maximum(mean, poisson_eps)))

        def weighted_jvp(vector: jnp.ndarray) -> jnp.ndarray:
            jacobian_vector = cast(jnp.ndarray, jvp_fn(vector))
            return sqrt_weight * jacobian_vector

        def weighted_vjp(vector: jnp.ndarray) -> jnp.ndarray:
            parameter_vector = vjp_fn(sqrt_weight * vector)[0]
            return cast(jnp.ndarray, parameter_vector)

    elif covariance is not None:
        cov = jnp.asarray(covariance, dtype=mean.dtype)
        if cov.ndim != 2 or cov.shape != (measurement_size, measurement_size):
            raise ValueError(
                "covariance must have shape "
                f"({measurement_size}, {measurement_size}), got {cov.shape}"
            )
        chol = jnp.linalg.cholesky(cov)

        def weighted_jvp(vector: jnp.ndarray) -> jnp.ndarray:
            jacobian_vector = cast(jnp.ndarray, jvp_fn(vector))
            return jax.scipy.linalg.solve_triangular(chol, jacobian_vector, lower=True)

        def weighted_vjp(vector: jnp.ndarray) -> jnp.ndarray:
            unweighted = jax.scipy.linalg.solve_triangular(
                chol.T, vector, lower=False
            )
            parameter_vector = vjp_fn(unweighted)[0]
            return cast(jnp.ndarray, parameter_vector)

    else:
        if variance is None:
            var = jnp.ones((measurement_size,), dtype=mean.dtype)
        else:
            var = jnp.asarray(variance, dtype=mean.dtype)
            if var.ndim == 0:
                var = jnp.broadcast_to(var, (measurement_size,))
            elif var.ndim != 1 or var.shape[0] != measurement_size:
                raise ValueError(
                    "variance must be a scalar or a vector with one value per measurement output"
                )
            _validate_positive_weights(var, name="variance")
        sqrt_weight = jnp.reciprocal(jnp.sqrt(var))

        def weighted_jvp(vector: jnp.ndarray) -> jnp.ndarray:
            jacobian_vector = cast(jnp.ndarray, jvp_fn(vector))
            return sqrt_weight * jacobian_vector

        def weighted_vjp(vector: jnp.ndarray) -> jnp.ndarray:
            parameter_vector = vjp_fn(sqrt_weight * vector)[0]
            return cast(jnp.ndarray, parameter_vector)

    return FisherOperator(
        parameter_size=parameter_size,
        measurement_size=measurement_size,
        parameter_dtype=flat_params.dtype,
        measurement_dtype=mean.dtype,
        mean=mean,
        weighted_jvp_fn=weighted_jvp,
        weighted_vjp_fn=weighted_vjp,
    )


def linearize_gaussian_fisher(
    forward_fn: Callable[[Any], jnp.ndarray],
    params: Any,
    *,
    variance: jnp.ndarray | float | None = None,
    covariance: jnp.ndarray | None = None,
) -> FisherOperator:
    """Linearize a Gaussian measurement model into a :class:`FisherOperator`."""
    return _build_fisher_operator(
        forward_fn, params, variance=variance, covariance=covariance
    )


def linearize_poisson_fisher(
    forward_fn: Callable[[Any], jnp.ndarray],
    params: Any,
    *,
    eps: float = 1e-12,
) -> FisherOperator:
    """Linearize an independent-Poisson model into a :class:`FisherOperator`."""
    return _build_fisher_operator(forward_fn, params, poisson_eps=eps)


def gaussian_fisher_information(
    forward_fn: Callable[[Any], jnp.ndarray],
    params: Any,
    *,
    variance: jnp.ndarray | float | None = None,
    covariance: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Return the Fisher information for a Gaussian measurement model.

    The forward function returns the measurement mean ``mu(params)``.  The
    covariance is assumed to be known and independent of ``params``.  A scalar
    or per-output ``variance`` gives diagonal weighting; ``covariance`` accepts
    a full covariance matrix.  If neither is supplied, unit covariance is
    used, matching :func:`fisher_information`.

    Args:
        forward_fn: Maps parameters to a measurement-mean array.
        params: Parameter pytree.
        variance: Positive scalar or vector of independent measurement
            variances.
        covariance: Positive-definite full measurement covariance matrix.

    Returns:
        Fisher information matrix of shape ``(n_params, n_params)``.

    Note:
        If the Gaussian covariance itself depends on the parameters, this
        mean-only formula is incomplete; the covariance-derivative term is not
        currently modeled here.
    """
    return linearize_gaussian_fisher(
        forward_fn, params, variance=variance, covariance=covariance
    ).fisher_matrix()


def poisson_fisher_information(
    forward_fn: Callable[[Any], jnp.ndarray],
    params: Any,
    *,
    eps: float = 1e-12,
) -> jnp.ndarray:
    """Return the Fisher information for independent Poisson measurements.

    The forward function must return the expected count in each measurement
    bin, ``mu(params)``.  For independent counts this computes

    ``F = J.T @ diag(1 / mu) @ J``.

    ``eps`` protects zero-count bins numerically.  Optical throughput,
    exposure, detector quantum efficiency and background should be included in
    ``forward_fn`` so that the weighting reflects the actual measurement.

    Args:
        forward_fn: Maps parameters to expected nonnegative counts.
        params: Parameter pytree.
        eps: Positive floor applied to expected counts in the weighting.

    Returns:
        Fisher information matrix of shape ``(n_params, n_params)``.
    """
    return linearize_poisson_fisher(forward_fn, params, eps=eps).fisher_matrix()


def fisher_information(
    forward_fn: Callable[[Any], jnp.ndarray],
    params: Any,
) -> jnp.ndarray:
    """Return the unit-variance Gaussian Fisher information matrix.

    This is equivalent to ``gaussian_fisher_information(forward_fn, params)``.
    Use :func:`gaussian_fisher_information` or
    :func:`poisson_fisher_information` when the detector noise model matters.

    Args:
        forward_fn: Maps params → 1-D predicted measurement vector.
        params: Parameter pytree.
    Returns:
        FIM of shape ``(n_params, n_params)``.
    """
    return gaussian_fisher_information(forward_fn, params)


def cramer_rao_bound(fim: jnp.ndarray, *, regularize: float = 1e-10) -> jnp.ndarray:
    """Cramér–Rao lower bound: diagonal of the inverse FIM.

    Each element gives the minimum achievable variance for the corresponding
    parameter under any unbiased estimator.

    Args:
        fim: Fisher information matrix of shape ``(n, n)``.
        regularize: Small constant added to the diagonal before inversion
            for numerical stability.

    Returns:
        Array of shape ``(n,)`` with per-parameter variance lower bounds.
    """
    n = fim.shape[0]
    fim_reg = fim + regularize * jnp.eye(n, dtype=fim.dtype)
    return jnp.diag(jnp.linalg.inv(fim_reg))


def _as_square_matrix(
    value: jnp.ndarray | float,
    *,
    size: int,
    name: str,
    dtype: jnp.dtype,
) -> jnp.ndarray:
    arr = jnp.asarray(value, dtype=dtype)
    if arr.ndim == 0:
        return arr * jnp.eye(size, dtype=dtype)
    if arr.ndim == 1:
        if arr.shape[0] != size:
            raise ValueError(f"{name} length mismatch: got {arr.shape[0]}, expected {size}")
        return jnp.diag(arr)
    if arr.ndim == 2:
        if arr.shape != (size, size):
            raise ValueError(f"{name} shape mismatch: got {arr.shape}, expected {(size, size)}")
        return arr
    raise ValueError(f"{name} must be scalar, shape ({size},), or shape ({size}, {size})")


def d_optimality(
    fim: jnp.ndarray,
    *,
    prior_covariance: jnp.ndarray | float | None = None,
    prior_precision: jnp.ndarray | float | None = None,
    relative_to_prior: bool = True,
) -> jnp.ndarray:
    """D-optimality criterion, optionally with a Gaussian prior.

    Higher values indicate more information in the measurement. This is
    differentiable and commonly used as an optimization objective for
    experimental design.

    With a Gaussian prior on the parameter vector, this computes the
    posterior-precision log-determinant. If `relative_to_prior=True` (default),
    the prior baseline is subtracted:

    ``log det(FIM + Lambda_prior) - log det(Lambda_prior)``

    which is equivalent to ``log det(I + Sigma_prior FIM)`` and is proportional
    to the mutual information for a linear-Gaussian model.

    Args:
        fim: Fisher information matrix of shape ``(n, n)``.
        prior_covariance: Optional prior covariance ``Sigma_prior``. Scalar,
            diagonal vector, or full matrix.
        prior_precision: Optional prior precision ``Lambda_prior``. Scalar,
            diagonal vector, or full matrix.
        relative_to_prior: When a prior is provided, subtract the prior
            log-determinant baseline so the result measures information gain.

    Returns:
        Scalar log-determinant.
    """
    if prior_covariance is not None and prior_precision is not None:
        raise ValueError("provide at most one of prior_covariance or prior_precision")

    fim = jnp.asarray(fim)
    if fim.ndim != 2 or fim.shape[0] != fim.shape[1]:
        raise ValueError("fim must be a square matrix")

    if prior_covariance is None and prior_precision is None:
        sign, logdet = jnp.linalg.slogdet(fim)
        return cast(jnp.ndarray, jnp.where(sign > 0, logdet, -1e12))

    if prior_covariance is not None:
        sigma_prior = _as_square_matrix(
            prior_covariance,
            size=fim.shape[0],
            name="prior_covariance",
            dtype=fim.dtype,
        )
        lambda_prior = jnp.linalg.inv(sigma_prior)
    else:
        if prior_precision is None:
            raise ValueError(
                "prior_precision must be provided when prior_covariance is not set"
            )
        lambda_prior = _as_square_matrix(
            prior_precision,
            size=fim.shape[0],
            name="prior_precision",
            dtype=fim.dtype,
        )

    posterior_precision = fim + lambda_prior
    sign, logdet = jnp.linalg.slogdet(posterior_precision)
    if not relative_to_prior:
        return cast(jnp.ndarray, jnp.where(sign > 0, logdet, -1e12))

    prior_sign, prior_logdet = jnp.linalg.slogdet(lambda_prior)
    valid = (sign > 0) & (prior_sign > 0)
    return cast(jnp.ndarray, jnp.where(valid, logdet - prior_logdet, -1e12))


def _normalize_indices(indices: Any, *, size: int) -> jnp.ndarray:
    """Convert and validate a one-dimensional parameter-index array."""
    idx = jnp.asarray(indices, dtype=jnp.int32)
    if idx.ndim != 1:
        raise ValueError(f"indices must be one-dimensional, got shape {idx.shape}")
    if not isinstance(idx, jax.core.Tracer):
        if bool(jnp.any(idx < 0)) or bool(jnp.any(idx >= size)):
            raise ValueError(f"indices must lie in [0, {size})")
    return idx


def fisher_block(operator: FisherOperator, indices: Any) -> jnp.ndarray:
    """Return a selected principal block of a matrix-free Fisher matrix.

    Only the requested parameter columns are probed.  This is useful for a
    small set of scientifically important parameters even when the full FIM is
    too large to materialize.
    """
    idx = _normalize_indices(indices, size=operator.parameter_size)
    basis = jnp.eye(operator.parameter_size, dtype=operator.parameter_dtype)[:, idx]
    weighted_columns = operator.matmat(basis)
    return weighted_columns.T @ weighted_columns


def fisher_diagonal(
    operator: FisherOperator,
    *,
    indices: Any | None = None,
    method: Literal["exact", "hutchinson"] = "exact",
    num_probes: int = 32,
    key: jax.Array | None = None,
) -> jnp.ndarray:
    """Estimate selected or full Fisher diagonal entries.

    ``method="exact"`` forms basis vectors (appropriate for moderate
    parameter counts).  ``method="hutchinson"`` uses Rademacher probes and
    needs only Fisher matrix-vector products; its estimate is unbiased and its
    variance decreases as ``num_probes`` increases.
    """
    if method not in ("exact", "hutchinson"):
        raise ValueError("method must be 'exact' or 'hutchinson'")
    if num_probes <= 0:
        raise ValueError("num_probes must be positive")

    if method == "exact":
        if indices is None:
            basis = jnp.eye(operator.parameter_size, dtype=operator.parameter_dtype)
            weighted = operator.matmat(basis)
            diagonal = jnp.sum(weighted * weighted, axis=0)
            return diagonal
        idx = _normalize_indices(indices, size=operator.parameter_size)
        return jnp.diag(fisher_block(operator, idx))

    if key is None:
        raise ValueError("key is required for method='hutchinson'")
    probes = jax.random.rademacher(
        key,
        (operator.parameter_size, num_probes),
        dtype=operator.parameter_dtype,
    )
    fisher_probes = operator.fisher_matmat(probes)
    diagonal = jnp.mean(probes * fisher_probes, axis=1)
    if indices is not None:
        diagonal = diagonal[_normalize_indices(indices, size=operator.parameter_size)]
    return diagonal


def _randomized_spectrum_impl(
    operator: FisherOperator,
    *,
    right_scale: jnp.ndarray | None,
    rank: int = 32,
    oversample: int = 8,
    power_iterations: int = 1,
    key: jax.Array | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Approximate a (possibly right-scaled) weighted-Jacobian spectrum."""
    if rank <= 0:
        raise ValueError("rank must be positive")
    if oversample < 0:
        raise ValueError("oversample must be nonnegative")
    if power_iterations < 0:
        raise ValueError("power_iterations must be nonnegative")
    if key is None:
        raise ValueError("key is required for randomized spectrum estimation")

    if right_scale is None:
        scale = jnp.ones((operator.parameter_size,), dtype=operator.parameter_dtype)
    else:
        scale = jnp.asarray(right_scale, dtype=operator.parameter_dtype)
        if scale.ndim != 1 or scale.shape[0] != operator.parameter_size:
            raise ValueError("right_scale must have one value per parameter")

    def scaled_matmat(matrix: jnp.ndarray) -> jnp.ndarray:
        return operator.matmat(scale[:, None] * matrix)

    def scaled_rmatmat(matrix: jnp.ndarray) -> jnp.ndarray:
        return scale[:, None] * operator.rmatmat(matrix)

    max_rank = min(operator.parameter_size, operator.measurement_size)
    effective_rank = min(rank, max_rank)
    sketch_size = min(max_rank, rank + oversample)
    omega = jax.random.normal(
        key,
        (operator.parameter_size, sketch_size),
        dtype=operator.parameter_dtype,
    )
    sample = scaled_matmat(omega)

    for _ in range(power_iterations):
        q, _ = jnp.linalg.qr(sample, mode="reduced")
        sample = scaled_matmat(scaled_rmatmat(q))

    q, _ = jnp.linalg.qr(sample, mode="reduced")
    compressed = scaled_rmatmat(q).T
    _, singular_values, vh = jnp.linalg.svd(compressed, full_matrices=False)
    return singular_values[:effective_rank], vh[:effective_rank].T


def randomized_fisher_spectrum(
    operator: FisherOperator,
    *,
    rank: int = 32,
    oversample: int = 8,
    power_iterations: int = 1,
    key: jax.Array | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Approximate the leading singular spectrum of the weighted Jacobian.

    Returns ``(singular_values, right_singular_vectors)``.  The vectors have
    shape ``(n_params, rank_eff)`` and approximate the dominant eigenspace of
    the Fisher matrix.  All matrix applications use JVP/VJP calls exposed by
    ``operator``.
    """
    return _randomized_spectrum_impl(
        operator,
        right_scale=None,
        rank=rank,
        oversample=oversample,
        power_iterations=power_iterations,
        key=key,
    )


def _resolve_diagonal_prior_precision(
    operator: FisherOperator,
    *,
    prior_covariance: jnp.ndarray | float | None,
    prior_precision: jnp.ndarray | float | None,
) -> jnp.ndarray:
    """Resolve scalar/vector prior inputs to a positive precision vector."""
    if prior_covariance is not None and prior_precision is not None:
        raise ValueError("provide at most one of prior_covariance or prior_precision")
    if prior_covariance is None and prior_precision is None:
        raise ValueError("a scalar or diagonal prior covariance/precision is required")

    if prior_covariance is not None:
        prior = jnp.asarray(prior_covariance, dtype=operator.parameter_dtype)
        if prior.ndim == 0:
            prior = jnp.broadcast_to(prior, (operator.parameter_size,))
        elif prior.ndim != 1 or prior.shape[0] != operator.parameter_size:
            raise ValueError(
                "prior_covariance must be a scalar or a vector with one value per parameter"
            )
        _validate_positive_weights(prior, name="prior_covariance")
        return jnp.reciprocal(prior)

    assert prior_precision is not None
    precision = jnp.asarray(prior_precision, dtype=operator.parameter_dtype)
    if precision.ndim == 0:
        precision = jnp.broadcast_to(precision, (operator.parameter_size,))
    elif precision.ndim != 1 or precision.shape[0] != operator.parameter_size:
        raise ValueError(
            "prior_precision must be a scalar or a vector with one value per parameter"
        )
    _validate_positive_weights(precision, name="prior_precision")
    return precision


def matrix_free_d_optimality(
    operator: FisherOperator,
    *,
    prior_covariance: jnp.ndarray | float | None = None,
    prior_precision: jnp.ndarray | float | None = None,
    rank: int = 32,
    oversample: int = 8,
    power_iterations: int = 1,
    key: jax.Array | None = None,
    relative_to_prior: bool = True,
) -> jnp.ndarray:
    """Randomized low-rank D-optimality from matrix-free Fisher products.

    The prior-whitened weighted Jacobian ``B Lambda⁻¹ᐟ²`` is approximated by a
    randomized SVD.  Its leading singular values give the small determinant
    ``sum(log1p(s**2))``; this is the determinant-lemma form of the
    prior-relative D-optimality objective.  This avoids an ``n_params ×
    n_params`` allocation and scales with the requested rank.
    ``relative_to_prior=False`` returns the posterior-precision log determinant
    of the same low-rank approximation.
    """
    prior_precision_vec = _resolve_diagonal_prior_precision(
        operator,
        prior_covariance=prior_covariance,
        prior_precision=prior_precision,
    )
    inv_sqrt_prior = jnp.reciprocal(jnp.sqrt(prior_precision_vec))
    singular_values, _ = _randomized_spectrum_impl(
        operator,
        right_scale=inv_sqrt_prior,
        rank=rank,
        oversample=oversample,
        power_iterations=power_iterations,
        key=key,
    )
    logdet_small = jnp.sum(jnp.log1p(singular_values**2))

    if relative_to_prior:
        return cast(jnp.ndarray, logdet_small)

    # The low-rank determinant lemma gives the posterior precision determinant
    # when the prior is diagonal: det(Lambda + V S² V.T).
    prior_logdet = jnp.sum(jnp.log(prior_precision_vec))
    return cast(jnp.ndarray, logdet_small + prior_logdet)


def sensitivity_map(
    forward_fn: Callable[[Any], jnp.ndarray],
    params: Any,
    *,
    metric_fn: Callable[[jnp.ndarray], jnp.ndarray] | None = None,
) -> Any:
    """Per-parameter sensitivity of an output metric."""
    flat_params, unflatten = _flatten_params(params)

    def composed(flat_vec: jnp.ndarray) -> jnp.ndarray:
        output = forward_fn(unflatten(flat_vec))
        if metric_fn is not None:
            output = metric_fn(output)
        return output.ravel()

    jac = jax.jacobian(composed)(flat_params)
    col_norms = jnp.sqrt(jnp.sum(jac * jac, axis=0))

    leaves, treedef = jax.tree_util.tree_flatten(params)
    sizes = [leaf.size for leaf in leaves]
    shapes = [leaf.shape for leaf in leaves]
    splits = jnp.cumsum(jnp.array(sizes[:-1]))
    norm_leaves = jnp.split(col_norms, splits)
    reshaped = [leaf.reshape(shape) for leaf, shape in zip(norm_leaves, shapes, strict=True)]
    return jax.tree_util.tree_unflatten(treedef, reshaped)


def parameter_tolerance(
    forward_fn: Callable[[Any], jnp.ndarray],
    params: Any,
    *,
    target_change: float,
    metric_fn: Callable[[jnp.ndarray], jnp.ndarray] | None = None,
) -> Any:
    """Estimate allowable perturbation per parameter for a given output change."""
    sens = sensitivity_map(forward_fn, params, metric_fn=metric_fn)

    def safe_reciprocal(leaf: jnp.ndarray) -> jnp.ndarray:
        return target_change / jnp.maximum(leaf, 1e-12)

    return jax.tree.map(safe_reciprocal, sens)


__all__ = [
    "focal_spot_loss",
    "jacobian_matrix",
    "FisherOperator",
    "linearize_gaussian_fisher",
    "linearize_poisson_fisher",
    "gaussian_fisher_information",
    "poisson_fisher_information",
    "fisher_information",
    "cramer_rao_bound",
    "d_optimality",
    "fisher_block",
    "fisher_diagonal",
    "randomized_fisher_spectrum",
    "matrix_free_d_optimality",
    "sensitivity_map",
    "parameter_tolerance",
]
