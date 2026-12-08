"""Shared normalization utilities for optical arrays."""

from __future__ import annotations

import jax.numpy as jnp

_NORMALIZATION_FLOOR = 1e-12


def normalize_array(
    values: jnp.ndarray,
    *,
    axis: int | tuple[int, ...] | None = None,
    reference: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Normalize an array by its Euclidean magnitude along ``axis``.

    ``reference`` can provide the magnitude to use while preserving the
    values being scaled.  This is used when a PSF is calibrated at one
    propagation distance and evaluated at another.  Zero-magnitude slices
    remain zero, and all operations remain compatible with JAX transforms.
    """
    data = jnp.asarray(values)
    reference_data = data if reference is None else jnp.asarray(reference)
    magnitude = jnp.sqrt(
        jnp.sum(jnp.square(jnp.abs(reference_data)), axis=axis, keepdims=True)
    )
    return data / jnp.maximum(magnitude, jnp.asarray(_NORMALIZATION_FLOOR, dtype=magnitude.dtype))


__all__ = ["normalize_array"]
