import jax
import jax.numpy as jnp
import numpy as np

from fouriax.optics import normalize_array


def test_normalize_array_normalizes_each_requested_axis_slice():
    values = jnp.asarray(
        [
            [3.0, 0.0],
            [4.0, 0.0],
        ],
        dtype=jnp.float32,
    )

    normalized = normalize_array(values, axis=0)

    np.testing.assert_allclose(
        np.asarray(normalized),
        np.asarray([[0.6, 0.0], [0.8, 0.0]], dtype=np.float32),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(jnp.sqrt(jnp.sum(jnp.square(normalized), axis=0))),
        np.asarray([1.0, 0.0], dtype=np.float32),
        atol=1e-6,
    )


def test_normalize_array_can_scale_with_a_separate_reference():
    values = jnp.asarray([[3.0, 4.0]], dtype=jnp.float32)
    reference = jnp.asarray([[6.0, 8.0]], dtype=jnp.float32)

    normalized = normalize_array(values, axis=(-2, -1), reference=reference)

    np.testing.assert_allclose(
        np.asarray(normalized),
        np.asarray([[0.3, 0.4]], dtype=np.float32),
        atol=1e-6,
    )


def test_normalize_array_preserves_zero_slices_and_supports_jit():
    values = jnp.asarray([[0.0, 1.0], [0.0, 1.0]], dtype=jnp.float32)

    normalized = jax.jit(lambda data: normalize_array(data, axis=0))(values)

    assert bool(jnp.all(jnp.isfinite(normalized)))
    np.testing.assert_array_equal(np.asarray(normalized[:, 0]), np.zeros((2,), dtype=np.float32))
    np.testing.assert_allclose(
        np.asarray(jnp.sqrt(jnp.sum(jnp.square(normalized[:, 1])))),
        1.0,
        atol=1e-6,
    )
