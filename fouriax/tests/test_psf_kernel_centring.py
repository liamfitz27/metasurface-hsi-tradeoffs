"""PSF-to-kernel binning: kernels are centred on the calibration source on any grid."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

import fouriax as fx
from fouriax.optics.imaging import _bin_psf_to_convolution_kernel
from fouriax.optics.sensors import _area_bin, _pixel_edges


def _imager(n: int, source: str, dx: float = 0.5, wl: float = 1.0) -> tuple[fx.PSFImager, fx.Grid]:
    grid = fx.Grid.from_extent(nx=n, ny=n, dx_um=dx, dy_um=dx)
    if source == "impulse":
        layer = fx.ComplexMask(amplitude_map=jnp.ones((n, n)), phase_map_rad=jnp.zeros((n, n)))
        prop = fx.ASMPropagator(
            distance_um=0.5, use_sampling_planner=False, warn_on_regime_mismatch=False
        )
        imager = fx.PSFImager(
            optical_layer=layer, propagator=prop, output_distance_um=0.5,
            calibration_source="impulse",
        )
    else:
        z = 20.0
        x, y = grid.spatial_grid()
        phase = -(2 * jnp.pi / wl) * (jnp.sqrt(x**2 + y**2 + z**2) - z)
        layer = fx.ComplexMask(amplitude_map=jnp.ones((n, n)), phase_map_rad=phase)
        prop = fx.ASMPropagator(
            distance_um=z, use_sampling_planner=False, warn_on_regime_mismatch=False
        )
        imager = fx.PSFImager.for_far_field(
            optical_layer=layer, propagator=prop, output_distance_um=z
        )
    return imager, grid


@pytest.mark.parametrize("n", [32, 33])
@pytest.mark.parametrize("source", ["impulse", "plane_wave_focus"])
def test_forward_images_a_point_without_shifting_it(n, source):
    """Before 0.2 even grids shifted the image by ~1 px (impulse) and ~0.5 px (plane wave)."""
    imager, grid = _imager(n, source)
    scene = np.zeros((1, n, n), np.float32)
    c = n // 2
    scene[0, c, c] = 1.0
    out = imager.forward(
        fx.Intensity(data=jnp.asarray(scene), grid=grid, spectrum=fx.Spectrum.from_scalar(1.0))
    )
    image = np.asarray(out.data)[0]
    weights = image / image.sum()
    idx = np.arange(n)
    assert (weights * idx[None, :]).sum() == pytest.approx(c, abs=1e-3)
    assert (weights * idx[:, None]).sum() == pytest.approx(c, abs=1e-3)


def test_calibration_origin_is_the_impulse_pixel_or_the_axis():
    imager, _ = _imager(4, "impulse")
    assert imager.calibration_origin_um(fx.Grid.from_extent(nx=4, ny=6, dx_um=1.0, dy_um=2.0)) == (
        0.5,
        1.0,
    )
    assert imager.calibration_origin_um(fx.Grid.from_extent(nx=5, ny=5, dx_um=1.0, dy_um=1.0)) == (
        0.0,
        0.0,
    )
    far, _ = _imager(4, "plane_wave_focus")
    assert far.calibration_origin_um(fx.Grid.from_extent(nx=4, ny=4, dx_um=1.0, dy_um=1.0)) == (
        0.0,
        0.0,
    )


def test_separable_area_bin_equals_dense_overlap_sum():
    rng = np.random.default_rng(0)
    src = fx.Grid.from_extent(nx=7, ny=6, dx_um=0.3, dy_um=0.45)
    data = rng.random((2, 6, 7)).astype(np.float32)
    edges_y = np.array([-1.2, -0.5, 0.1, 0.9], np.float32)
    edges_x = np.array([-0.8, -0.2, 0.25, 0.6, 1.3], np.float32)
    got = np.asarray(_area_bin(jnp.asarray(data), src, jnp.asarray(edges_y), jnp.asarray(edges_x)))

    sx = np.asarray(_pixel_edges(src, axis="x"))
    sy = np.asarray(_pixel_edges(src, axis="y"))

    def overlap(a0, a1, b0, b1):
        return max(0.0, min(a1, b1) - max(a0, b0))

    expected = np.zeros((2, len(edges_y) - 1, len(edges_x) - 1))
    for a in range(len(edges_y) - 1):
        for b in range(len(edges_x) - 1):
            for y in range(src.ny):
                for x in range(src.nx):
                    area = overlap(sy[y], sy[y + 1], edges_y[a], edges_y[a + 1]) * overlap(
                        sx[x], sx[x + 1], edges_x[b], edges_x[b + 1]
                    )
                    expected[:, a, b] += area * data[:, y, x]
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("n", [8, 9])
def test_same_grid_kernel_is_an_exact_shift_when_windows_align(n):
    grid = fx.Grid.from_extent(nx=n, ny=n, dx_um=1.0, dy_um=1.0)
    psf = jnp.asarray(np.random.default_rng(1).random((1, n, n)), dtype=jnp.float32)
    origin = ((n // 2 - (n - 1) / 2.0),) * 2  # the impulse pixel
    kernel = np.asarray(_bin_psf_to_convolution_kernel(psf, grid, grid, origin_um=origin))
    k = 1 if n % 2 == 0 else 0  # windows sit k whole pixels after the PSF pixels
    expected = np.zeros_like(np.asarray(psf))
    expected[..., : n - k, : n - k] = np.asarray(psf)[..., k:, k:]
    np.testing.assert_array_equal(kernel, expected)
    # The general area-overlap path gives the same kernel.
    edges = (jnp.arange(n + 1, dtype=jnp.float32) - (n - 1) // 2 - 0.5) + origin[0]
    np.testing.assert_allclose(
        np.asarray(_area_bin(psf, grid, edges, edges)), expected, rtol=1e-5, atol=1e-6
    )


def test_half_pixel_windows_average_neighbouring_psf_pixels_and_keep_power():
    n = 8
    grid = fx.Grid.from_extent(nx=n, ny=n, dx_um=1.0, dy_um=1.0)
    psf = np.zeros((1, n, n), np.float32)
    psf[0, 3:5, 3:5] = 1.0  # compact, so no power leaves the kernel windows
    kernel = np.asarray(_bin_psf_to_convolution_kernel(jnp.asarray(psf), grid, grid))
    # Even grid, on-axis origin: windows are half a pixel off the PSF pixels.
    assert kernel.sum() == pytest.approx(psf.sum(), rel=1e-6)
    assert kernel[0, 3, 3] == pytest.approx(1.0)  # window [-0.5, 0.5]^2 fully inside the block
    assert kernel[0, 2, 3] == pytest.approx(0.5)
    assert kernel[0, 2, 2] == pytest.approx(0.25)
