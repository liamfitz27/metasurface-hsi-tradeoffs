"""The RS per-wavelength convolution (`_rs_propagate_flat`) runs the bands through
`lax.map`; it must match an explicit per-band loop, and its gradient must not hold one
zero-padded copy of the whole stack per band (the cause of a 69 GiB GPU step)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fouriax.fft import fftconvolve_same_with_otf
from fouriax.optics.propagation import _rs_propagate_flat


def _reference(flat_data, transfer_stack, *, is_jones, kernel_shape):
    outputs = []
    for i in range(flat_data.shape[1]):
        wl_input = flat_data[:, i]
        if is_jones:
            batch, channels, ny, nx = wl_input.shape
            wl_input = wl_input.reshape((batch * channels, ny, nx))
        wl_output = fftconvolve_same_with_otf(
            wl_input, transfer_stack[i], kernel_shape=kernel_shape, axes=(-2, -1)
        )
        outputs.append(wl_output.reshape(flat_data[:, i].shape))
    return jnp.stack(outputs, axis=1)


def _complex(rng, shape):
    return jnp.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape), jnp.complex64)


@pytest.mark.parametrize("is_jones", [False, True])
def test_matches_per_band_loop_forward_and_vjp(is_jones):
    rng = np.random.default_rng(0)
    n_wl, ny, nx = 5, 12, 10
    shape = (3, n_wl, 2, ny, nx) if is_jones else (3, n_wl, ny, nx)
    x = _complex(rng, shape)
    otf = _complex(rng, (n_wl, 2 * ny - 1, 2 * nx - 1))
    cotangent = _complex(rng, shape)
    kw = dict(is_jones=is_jones, kernel_shape=(ny, nx))

    out, vjp = jax.vjp(lambda a: _rs_propagate_flat(a, otf, **kw), x)
    ref_out, ref_vjp = jax.vjp(lambda a: _reference(a, otf, **kw), x)

    np.testing.assert_allclose(out, ref_out, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(vjp(cotangent)[0], ref_vjp(cotangent)[0], rtol=1e-6, atol=1e-6)


def test_gradient_has_no_per_band_full_stack_pads():
    n_wl, n = 16, 8
    x = jnp.ones((1, n_wl, n, n), jnp.complex64)
    otf = jnp.ones((n_wl, 2 * n - 1, 2 * n - 1), jnp.complex64)

    def loss(a):
        out = _rs_propagate_flat(a, otf, is_jones=False, kernel_shape=(n, n))
        return jnp.sum(jnp.abs(out) ** 2)

    def count(jaxpr, name):
        total = 0
        for eqn in jaxpr.eqns:
            total += eqn.primitive.name == name
            for param in eqn.params.values():
                inner = getattr(param, "jaxpr", None)
                if inner is not None:
                    total += count(getattr(inner, "jaxpr", inner), name)
        return total

    jaxpr = jax.make_jaxpr(jax.grad(loss))(x).jaxpr
    assert count(jaxpr, "pad") < n_wl
