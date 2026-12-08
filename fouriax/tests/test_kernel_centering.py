"""Convolution kernels must have a sample at zero displacement.

Both tests target even grids, which have no sample on the optical axis: the
same-mode convolution treats kernel index (n - 1) // 2 as zero shift, so kernels
must be sampled (or binned) at whole-sample displacements around that index.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

import fouriax as fx
from fouriax.optics.imaging import _bin_psf_to_convolution_kernel
from fouriax.optics.sensors import DetectorArray


def _centred_lens_intensity(
    mode: str, n: int = 128, dx: float = 0.25
) -> tuple[np.ndarray, np.ndarray]:
    wavelength, z = 1.0, 30.0
    grid = fx.Grid.from_extent(nx=n, ny=n, dx_um=dx, dy_um=dx)
    spectrum = fx.Spectrum.from_scalar(wavelength)
    x, y = grid.spatial_grid()
    phase = -(2 * jnp.pi / wavelength) * (jnp.sqrt(x**2 + y**2 + z**2) - z)
    field = fx.ComplexMask(amplitude_map=jnp.ones_like(phase), phase_map_rad=phase).forward(
        fx.Field.plane_wave(grid=grid, spectrum=spectrum)
    )
    out = fx.plan_propagation(mode=mode, grid=grid, spectrum=spectrum, distance_um=z).forward(field)
    intensity = np.abs(np.asarray(out.data)).reshape(n, n) ** 2
    coords = (np.arange(n) - (n - 1) / 2) * dx
    return intensity, coords


def test_rs_focuses_a_centred_lens_on_the_axis_like_asm():
    for mode in ("rs", "asm"):
        intensity, c = _centred_lens_intensity(mode)
        w = intensity / intensity.sum()
        cx, cy = (w * c[None, :]).sum(), (w * c[:, None]).sum()
        # Before the fix RS gave (+dx/2, +dx/2) = (0.125, 0.125) um.
        assert abs(cx) < 0.005 and abs(cy) < 0.005, (mode, cx, cy)
    rs, _ = _centred_lens_intensity("rs")
    asm, _ = _centred_lens_intensity("asm")
    rs, asm = rs / rs.sum(), asm / asm.sum()
    assert np.linalg.norm(rs - asm) / np.linalg.norm(asm) < 0.02


def test_psf_on_axis_gives_identity_convolution_on_even_grid():
    # PSF on an 8 x 8, 0.5 um grid, concentrated on the axis (the corner of the four
    # central cells); convolution grid 4 x 4 at 1.0 um.
    psf_grid = fx.Grid.from_extent(nx=8, ny=8, dx_um=0.5, dy_um=0.5)
    conv_grid = fx.Grid.from_extent(nx=4, ny=4, dx_um=1.0, dy_um=1.0)
    psf = np.zeros((1, 8, 8), np.float32)
    psf[0, 3:5, 3:5] = 1.0
    kernel = np.asarray(_bin_psf_to_convolution_kernel(jnp.asarray(psf), psf_grid, conv_grid))[0]
    zero = (4 - 1) // 2
    assert kernel[zero, zero] > 0 and np.count_nonzero(kernel) == 1
    op = fx.PSFImager.linear_operator_from_psf(
        jnp.asarray(kernel[None]), num_wavelengths=1, pixel_area_um2=1.0
    )
    scene = np.random.default_rng(0).random((1, 4, 4)).astype(np.float32)
    image = np.asarray(op.matvec(jnp.asarray(scene)))
    np.testing.assert_allclose(image, scene * kernel[zero, zero], rtol=1e-5, atol=1e-6)


def test_psf_binning_matches_detector_pixels_on_odd_grid():
    # For odd n the zero-centred windows are the detector pixels themselves.
    psf_grid = fx.Grid.from_extent(nx=10, ny=10, dx_um=0.5, dy_um=0.5)
    conv_grid = fx.Grid.from_extent(nx=5, ny=5, dx_um=1.0, dy_um=1.0)
    spectrum = fx.Spectrum.from_scalar(1.0)
    psf = np.random.default_rng(1).random((1, 10, 10)).astype(np.float32)
    binned = np.asarray(_bin_psf_to_convolution_kernel(jnp.asarray(psf), psf_grid, conv_grid))
    detector = DetectorArray(detector_grid=conv_grid, qe_curve=1.0, sum_wavelengths=False)
    template = fx.Intensity(data=jnp.asarray(psf), grid=psf_grid, spectrum=spectrum)
    reference = np.asarray(detector.linear_operator(template).matvec(jnp.asarray(psf)))
    np.testing.assert_allclose(binned, reference / conv_grid.pixel_area_um2, rtol=1e-5)
