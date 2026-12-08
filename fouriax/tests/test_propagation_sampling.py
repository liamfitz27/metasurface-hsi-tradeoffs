"""Sampling of inputs on the propagation grid: cell vs bilinear, samples per cell, output grid."""

from __future__ import annotations

import warnings

import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy import ndimage as jndimage

import fouriax as fx
from fouriax.optics.propagation import (
    _cell_upsample,
    _prepare_field_with_grid,
    recommend_nyquist_grid,
)


def _random_cell_field(
    n: int, dx: float, wavelengths: tuple[float, ...], seed: int = 0
) -> fx.Field:
    grid = fx.Grid.from_extent(nx=n, ny=n, dx_um=dx, dy_um=dx)
    spectrum = fx.Spectrum.from_array(jnp.asarray(wavelengths))
    rng = np.random.default_rng(seed)
    phase = jnp.asarray(rng.uniform(-np.pi, np.pi, size=(n, n)), dtype=jnp.float32)
    amplitude = jnp.asarray(rng.uniform(0.3, 1.0, size=(n, n)), dtype=jnp.float32)
    return fx.ComplexMask(amplitude_map=amplitude, phase_map_rad=phase).forward(
        fx.Field.plane_wave(grid=grid, spectrum=spectrum)
    )


# --- planner -------------------------------------------------------------------------


def test_planner_cell_rounds_refinement_up_to_odd_and_bilinear_keeps_ceil():
    grid = fx.Grid.from_extent(nx=20, ny=20, dx_um=0.7, dy_um=0.7)
    spectrum = fx.Spectrum.from_scalar(0.8)  # Nyquist spacing 0.2 um -> ceil(3.5) = 4
    cell = recommend_nyquist_grid(grid, spectrum, input_sampling="cell")
    bilinear = recommend_nyquist_grid(grid, spectrum, input_sampling="bilinear")
    assert round(0.7 / cell.dx_um) == 5
    assert round(0.7 / bilinear.dx_um) == 4
    assert bilinear.nx == 256  # unchanged historical rule: next power of two of 2 * 20 * 4


def test_planner_matches_input_parity_for_cell_sampling():
    spectrum = fx.Spectrum.from_scalar(1.0)
    odd = fx.Grid.from_extent(nx=21, ny=21, dx_um=0.7, dy_um=0.7)
    planned = recommend_nyquist_grid(odd, spectrum, samples_per_cell=3)
    assert planned.nx % 2 == 1 and planned.nx >= 2 * 21 * 3
    m = planned.nx
    for f in (3, 5, 7):
        while m % f == 0:
            m //= f
    assert m == 1
    even = fx.Grid.from_extent(nx=20, ny=20, dx_um=0.7, dy_um=0.7)
    assert recommend_nyquist_grid(even, spectrum, samples_per_cell=3).nx == 128


def test_planner_explicit_samples_per_cell_and_validation():
    grid = fx.Grid.from_extent(nx=16, ny=16, dx_um=0.7, dy_um=0.7)
    spectrum = fx.Spectrum.from_scalar(1.0)
    planned = recommend_nyquist_grid(grid, spectrum, samples_per_cell=7)
    assert planned.dx_um == pytest.approx(0.1)
    with pytest.warns(UserWarning, match="Nyquist"):
        recommend_nyquist_grid(grid, spectrum, samples_per_cell=1)
    for bad in (0, -3, 2.5, True):
        with pytest.raises(ValueError, match="samples_per_cell"):
            recommend_nyquist_grid(grid, spectrum, samples_per_cell=bad)
    with pytest.raises(ValueError, match="input_sampling"):
        recommend_nyquist_grid(grid, spectrum, input_sampling="nearest")


# --- moving the input onto the propagation grid --------------------------------------


@pytest.mark.parametrize("n", [8, 9])
@pytest.mark.parametrize("u", [3, 4, 7])
def test_cell_upsample_equals_order_zero_interpolation_and_keeps_power(n, u):
    """Cell sampling is the order-0 resampling of hsi 4fd1971, without its edge ambiguity."""
    field = _random_cell_field(n, 0.7, (1.0, 1.3))
    planned = recommend_nyquist_grid(field.grid, field.spectrum, samples_per_cell=u)
    if (planned.nx - n * u) % 2:
        pytest.skip("parity mismatch is rejected; covered below")
    refined = _prepare_field_with_grid(field, planned, "cell")
    data = np.asarray(refined.data)
    # Every input cell becomes a constant u x u block, centred on the propagation grid.
    pad = (planned.nx - n * u) // 2
    block = data[..., pad : pad + n * u, pad : pad + n * u]
    expected = np.repeat(np.repeat(np.asarray(field.data), u, axis=-2), u, axis=-1)
    np.testing.assert_array_equal(block, expected)
    assert np.count_nonzero(data) == np.count_nonzero(block)
    np.testing.assert_allclose(
        np.asarray(refined.power()), np.asarray(field.power()), rtol=1e-6
    )
    if u % 2:  # odd: no target sample on a cell edge, so order 0 is unambiguous
        x_dst, y_dst = planned.spatial_grid()
        coords = [
            y_dst / field.grid.dy_um + (n - 1) / 2.0,
            x_dst / field.grid.dx_um + (n - 1) / 2.0,
        ]
        ref = jndimage.map_coordinates(
            jnp.asarray(field.data[0].real), coords, order=0, mode="constant", cval=0.0
        )
        np.testing.assert_array_equal(data[0].real, np.asarray(ref))


def test_bilinear_sampling_loses_power_on_a_cell_mask_and_cell_does_not():
    field = _random_cell_field(16, 0.7, (1.0,))
    planned = recommend_nyquist_grid(field.grid, field.spectrum, samples_per_cell=5)
    p_in = float(field.power()[0])
    p_cell = float(_prepare_field_with_grid(field, planned, "cell").power()[0])
    p_bilinear = float(_prepare_field_with_grid(field, planned, "bilinear").power()[0])
    assert p_cell == pytest.approx(p_in, rel=1e-6)
    assert p_bilinear < 0.9 * p_in


def test_cell_sampling_rejects_non_integer_or_misaligned_grids():
    field = _random_cell_field(8, 0.7, (1.0,))
    non_integer = fx.Grid.from_extent(nx=64, ny=64, dx_um=0.3, dy_um=0.3)
    with pytest.raises(ValueError, match="input_sampling='cell'"):
        _cell_upsample(field.data, field.grid, non_integer)
    misaligned = fx.Grid.from_extent(nx=33, ny=33, dx_um=0.7 / 3, dy_um=0.7 / 3)  # 33 - 24 odd
    with pytest.raises(ValueError, match="input_sampling='cell'"):
        _cell_upsample(field.data, field.grid, misaligned)
    # bilinear accepts any grid
    out = _prepare_field_with_grid(field, non_integer, "bilinear")
    assert out.grid == non_integer


def test_propagators_reject_unknown_options():
    field = _random_cell_field(8, 0.7, (1.0,))
    with pytest.raises(ValueError, match="input_sampling"):
        fx.ASMPropagator(distance_um=5.0, input_sampling="nearest").forward(field)
    with pytest.raises(ValueError, match="output_grid"):
        fx.RSPropagator(distance_um=5.0, output_grid="padded").forward(field)
    with pytest.raises(ValueError, match="samples_per_cell"):
        fx.plan_propagation(
            mode="asm", grid=field.grid, spectrum=field.spectrum, distance_um=5.0,
            samples_per_cell=0,
        )


# --- output grid ---------------------------------------------------------------------


def _plan(field: fx.Field, mode: str, u: int, output_grid: str, distance_um: float = 6.0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return fx.plan_propagation(
            mode=mode,
            grid=field.grid,
            spectrum=field.spectrum,
            distance_um=distance_um,
            samples_per_cell=u,
            output_grid=output_grid,
            warn_on_regime_mismatch=False,
        )


@pytest.mark.parametrize("mode", ["asm", "rs"])
@pytest.mark.parametrize("n", [16, 15])
def test_propagation_output_decimated_at_cell_centres_equals_input_output(mode, n):
    field = _random_cell_field(n, 0.7, (1.0, 1.3))
    u = 5
    fine = _plan(field, mode, u, "propagation").forward(field)
    coarse = _plan(field, mode, u, "input").forward(field)
    assert fine.grid.nx == n * u and fine.grid.dx_um == pytest.approx(0.7 / u)
    centres = np.asarray(fine.data)[..., u // 2 :: u, u // 2 :: u]
    np.testing.assert_allclose(centres, np.asarray(coarse.data), rtol=2e-5, atol=2e-6)


def test_rs_propagation_output_is_exact_inside_the_input_extent():
    # Same physical field embedded in a twice larger zero-padded input: inside the
    # small input's extent both RS outputs must agree to float precision.
    small = _random_cell_field(12, 0.7, (1.0,))
    big_data = jnp.zeros((1, 24, 24), dtype=small.data.dtype).at[:, 6:18, 6:18].set(small.data)
    big = fx.Field(
        data=big_data,
        grid=fx.Grid.from_extent(nx=24, ny=24, dx_um=0.7, dy_um=0.7),
        spectrum=small.spectrum,
    )
    u = 3
    out_small = np.asarray(_plan(small, "rs", u, "propagation").forward(small).data)
    out_big = np.asarray(_plan(big, "rs", u, "propagation").forward(big).data)
    start = (24 * u - 12 * u) // 2
    np.testing.assert_allclose(
        out_big[..., start : start + 12 * u, start : start + 12 * u],
        out_small,
        rtol=1e-4,
        atol=1e-5 * np.abs(out_small).max(),
    )


def test_fine_grid_readout_is_closer_to_the_converged_reading_than_point_samples():
    field = _random_cell_field(10, 0.7, (1.0,), seed=3)
    detector = fx.DetectorArray(
        detector_grid=fx.Grid.from_extent(nx=2, ny=2, dx_um=3.5, dy_um=3.5),
        qe_curve=1.0,
        sum_wavelengths=False,
    )
    z = 3.0
    reference = np.asarray(detector.read(_plan(field, "asm", 21, "propagation", z).forward(field)))
    fine = np.asarray(detector.read(_plan(field, "asm", 5, "propagation", z).forward(field)))
    point = np.asarray(detector.read(_plan(field, "asm", 5, "input", z).forward(field)))
    err_fine = np.linalg.norm(fine - reference) / np.linalg.norm(reference)
    err_point = np.linalg.norm(point - reference) / np.linalg.norm(reference)
    assert err_fine < err_point


def test_layers_on_the_input_grid_reject_a_propagation_grid_field():
    field = _random_cell_field(8, 0.7, (1.0,))
    fine = _plan(field, "asm", 3, "propagation").forward(field)
    mask = fx.ComplexMask(amplitude_map=jnp.ones((8, 8)), phase_map_rad=jnp.zeros((8, 8)))
    with pytest.raises(ValueError):
        mask.forward(fine)
