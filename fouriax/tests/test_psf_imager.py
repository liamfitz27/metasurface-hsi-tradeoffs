import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fouriax.optics import (
    ASMPropagator,
    Field,
    Grid,
    Intensity,
    PhaseMask,
    PSFImager,
    RSPropagator,
    Spectrum,
    ThinLens,
    plan_propagation,
)
from fouriax.optics.imaging import _bin_psf_to_convolution_kernel


def _test_grid_and_spectrum() -> tuple[Grid, Spectrum]:
    grid = Grid.from_extent(nx=21, ny=21, dx_um=1.0, dy_um=1.0)
    spectrum = Spectrum.from_array(jnp.array([0.532, 0.633], dtype=jnp.float32))
    return grid, spectrum


def _point_source_field(
    grid: Grid,
    spectrum: Spectrum,
    *,
    distance_um: float,
) -> Field:
    x, y = grid.spatial_grid()
    r = jnp.sqrt(x * x + y * y + distance_um**2)
    data = jnp.stack(
        [
            jnp.exp(1j * ((2.0 * jnp.pi) / wavelength_um) * r) / r
            for wavelength_um in spectrum.wavelengths_um
        ],
        axis=0,
    ).astype(jnp.complex64)
    return Field(data=data, grid=grid, spectrum=spectrum)


def test_psf_imager_build_psf_matches_manual_impulse_path():
    grid, spectrum = _test_grid_and_spectrum()
    lens = ThinLens(focal_length_um=60.0, aperture_diameter_um=14.0)
    rs = RSPropagator(use_sampling_planner=False, warn_on_regime_mismatch=False)
    imager = PSFImager(
        optical_layer=lens,
        propagator=rs,
        output_distance_um=60.0,
        calibration_source="impulse",
    )

    field_ref = Field.plane_wave(grid=grid, spectrum=spectrum)
    psf = imager.build_psf(field_ref)

    impulse = Field.zeros(grid=grid, spectrum=spectrum)
    cy = grid.ny // 2
    cx = grid.nx // 2
    impulse = Field(
        data=impulse.data.at[:, cy, cx].set(1.0 + 0.0j),
        grid=grid,
        spectrum=spectrum,
    )
    expected = (
        RSPropagator(
            use_sampling_planner=False,
            warn_on_regime_mismatch=False,
            distance_um=60.0,
        )
        .forward(lens.forward(impulse))
        .to_spatial()
        .intensity()
    )
    expected_data = jnp.maximum(expected, 0.0) / impulse.power()[:, None, None]
    np.testing.assert_allclose(np.asarray(psf.data), np.asarray(expected_data), atol=1e-6)


def test_psf_imager_build_psf_matches_manual_plane_wave_path():
    grid, spectrum = _test_grid_and_spectrum()
    lens = ThinLens(focal_length_um=70.0, aperture_diameter_um=16.0)
    rs = RSPropagator(use_sampling_planner=False, warn_on_regime_mismatch=False)
    imager = PSFImager.for_far_field(
        optical_layer=lens,
        propagator=rs,
        output_distance_um=70.0,
    )

    field_ref = Field.plane_wave(grid=grid, spectrum=spectrum)
    psf = imager.build_psf(field_ref)
    expected = (
        RSPropagator(
            use_sampling_planner=False,
            warn_on_regime_mismatch=False,
            distance_um=70.0,
        )
        .forward(lens.forward(field_ref))
        .to_spatial()
        .intensity()
    )
    expected_data = jnp.maximum(expected, 0.0) / field_ref.power()[:, None, None]
    np.testing.assert_allclose(np.asarray(psf.data), np.asarray(expected_data), atol=1e-6)


def test_psf_imager_build_psf_matches_manual_finite_distance_point_source_path():
    grid, spectrum = _test_grid_and_spectrum()
    object_distance_um = 120.0
    image_distance_um = 60.0
    lens = ThinLens(focal_length_um=40.0, aperture_diameter_um=16.0)
    rs = RSPropagator(use_sampling_planner=False, warn_on_regime_mismatch=False)
    imager = PSFImager.for_finite_distance(
        optical_layer=lens,
        propagator=rs,
        input_distance_um=object_distance_um,
        output_distance_um=image_distance_um,
    )

    field_ref = Field.plane_wave(grid=grid, spectrum=spectrum)
    psf = imager.build_psf(field_ref)
    expected = (
        RSPropagator(
            use_sampling_planner=False,
            warn_on_regime_mismatch=False,
            distance_um=image_distance_um,
        )
        .forward(lens.forward(_point_source_field(grid, spectrum, distance_um=object_distance_um)))
        .to_spatial()
        .intensity()
    )
    source = _point_source_field(grid, spectrum, distance_um=object_distance_um)
    expected_data = jnp.maximum(expected, 0.0) / source.power()[:, None, None]
    np.testing.assert_allclose(np.asarray(psf.data), np.asarray(expected_data), atol=1e-6)


def test_far_field_constructor_sets_plane_wave_calibration():
    lens = ThinLens(focal_length_um=70.0, aperture_diameter_um=16.0)
    rs = RSPropagator(use_sampling_planner=False, warn_on_regime_mismatch=False)
    imager = PSFImager.for_far_field(
        optical_layer=lens,
        propagator=rs,
        output_distance_um=70.0,
    )

    assert imager.calibration_source == "plane_wave_focus"
    assert imager.input_distance_um is None
    assert imager.output_distance_um == pytest.approx(70.0)


def test_finite_distance_constructor_sets_point_source_calibration():
    lens = ThinLens(focal_length_um=40.0, aperture_diameter_um=16.0)
    rs = RSPropagator(use_sampling_planner=False, warn_on_regime_mismatch=False)
    imager = PSFImager.for_finite_distance(
        optical_layer=lens,
        propagator=rs,
        input_distance_um=120.0,
        output_distance_um=60.0,
    )

    assert imager.calibration_source == "point_source"
    assert imager.input_distance_um == pytest.approx(120.0)
    assert imager.output_distance_um == pytest.approx(60.0)


def test_psf_imager_rejects_output_distance_mismatch_for_fixed_plan():
    grid, spectrum = _test_grid_and_spectrum()
    lens = ThinLens(focal_length_um=40.0, aperture_diameter_um=16.0)
    planned = plan_propagation(
        mode="rs",
        grid=grid,
        spectrum=spectrum,
        distance_um=60.0,
        use_sampling_planner=False,
        warn_on_regime_mismatch=False,
    )
    imager = PSFImager(
        optical_layer=lens,
        propagator=planned,
        output_distance_um=61.0,
        calibration_source="impulse",
    )

    with pytest.raises(ValueError, match="must match the fixed propagator"):
        imager.build_psf(Field.plane_wave(grid=grid, spectrum=spectrum))


def test_psf_imager_psf_and_otf_modes_are_consistent():
    grid, spectrum = _test_grid_and_spectrum()
    lens = ThinLens(focal_length_um=65.0, aperture_diameter_um=15.0)
    rs = RSPropagator(use_sampling_planner=False, warn_on_regime_mismatch=False)

    field = Field.plane_wave(grid=grid, spectrum=spectrum).apply_phase(0.3)
    intensity = field.to_intensity()
    psf_mode = PSFImager(
        optical_layer=lens,
        propagator=rs,
        output_distance_um=65.0,
        calibration_source="impulse",
        mode="psf",
    )
    otf_mode = PSFImager(
        optical_layer=lens,
        propagator=rs,
        output_distance_um=65.0,
        calibration_source="impulse",
        mode="otf",
    )

    out_psf = psf_mode.forward(intensity).data
    out_otf = otf_mode.forward(intensity).data
    np.testing.assert_allclose(np.asarray(out_psf), np.asarray(out_otf), atol=3e-5, rtol=1e-5)


def test_psf_imager_supports_gradients_through_optical_layer():
    grid, spectrum = _test_grid_and_spectrum()
    rs = RSPropagator(use_sampling_planner=False, warn_on_regime_mismatch=False)
    field = Field.plane_wave(grid=grid, spectrum=spectrum)
    intensity = field.to_intensity()
    x, y = grid.spatial_grid()
    target = jnp.exp(-((x**2 + y**2) / (2.0 * 3.5**2)))

    def loss_fn(scale: jnp.ndarray) -> jnp.ndarray:
        layer = PhaseMask(phase_map_rad=scale * (x + y))
        imager = PSFImager(
            optical_layer=layer,
            propagator=rs,
            output_distance_um=40.0,
            calibration_source="impulse",
            mode="otf",
        )
        out = imager.forward(intensity).data
        return jnp.mean((out[0] - target) ** 2)

    grad = jax.grad(loss_fn)(jnp.asarray(0.02, dtype=jnp.float32))
    assert bool(jnp.isfinite(grad))


def test_psf_imager_linear_operator_matches_forward():
    grid, spectrum = _test_grid_and_spectrum()
    lens = ThinLens(focal_length_um=65.0, aperture_diameter_um=15.0)
    rs = RSPropagator(use_sampling_planner=False, warn_on_regime_mismatch=False)
    imager = PSFImager(
        optical_layer=lens,
        propagator=rs,
        output_distance_um=65.0,
        calibration_source="impulse",
        mode="otf",
    )

    data = jnp.arange(
        spectrum.size * grid.ny * grid.nx,
        dtype=jnp.float32,
    ).reshape((spectrum.size, grid.ny, grid.nx))
    intensity = Intensity(data=data, grid=grid, spectrum=spectrum)

    op_psf = imager.linear_operator(intensity, cache="psf", flatten=False)
    op_otf = imager.linear_operator(intensity, cache="otf", flatten=False)

    out_forward = imager.forward(intensity).data
    out_psf = op_psf.matvec(data)
    out_otf = op_otf.matvec(data)

    np.testing.assert_allclose(np.asarray(out_psf), np.asarray(out_forward), atol=3e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(out_otf), np.asarray(out_forward), atol=3e-5, rtol=1e-5)


def test_psf_imager_resampled_linear_operator_uses_detector_pixel_area(monkeypatch):
    optical_grid = Grid.from_extent(nx=4, ny=4, dx_um=1.0, dy_um=1.0)
    detector_grid = Grid.from_extent(nx=4, ny=4, dx_um=2.0, dy_um=2.0)
    spectrum = Spectrum.from_scalar(0.532)
    template = Intensity(
        data=jnp.ones((1, optical_grid.ny, optical_grid.nx), dtype=jnp.float32),
        grid=optical_grid,
        spectrum=spectrum,
    )
    psf_data = jnp.arange(1, 17, dtype=jnp.float32).reshape((1, 4, 4))
    psf = Intensity(data=psf_data, grid=optical_grid, spectrum=spectrum)

    def build_known_psf(_imager, _field):
        return psf

    monkeypatch.setattr(PSFImager, "build_psf", build_known_psf)
    imager = PSFImager(
        optical_layer=PhaseMask(phase_map_rad=jnp.zeros(optical_grid.shape)),
        propagator=RSPropagator(
            use_sampling_planner=False,
            warn_on_regime_mismatch=False,
        ),
        output_distance_um=1.0,
    )

    actual = imager.linear_operator(template, conv_grid=detector_grid)
    # The convolution kernel averages the PSF over displacement windows centred on
    # whole detector-pixel shifts (zero included), not over the detector pixels
    # themselves: for this even detector grid the two differ by half a pixel. The
    # windows are measured from the calibration impulse, which sits at index n // 2,
    # i.e. +0.5 um per axis on this even optical grid.
    assert imager.calibration_origin_um(optical_grid) == (0.5, 0.5)
    resampled_psf = Intensity(
        data=_bin_psf_to_convolution_kernel(
            psf.data, optical_grid, detector_grid, origin_um=(0.5, 0.5)
        ),
        grid=detector_grid,
        spectrum=spectrum,
    )
    expected = PSFImager.linear_operator_from_psf(resampled_psf, cache="psf")
    image = jnp.arange(16, dtype=jnp.float32).reshape((1, 4, 4))

    np.testing.assert_allclose(
        np.asarray(actual.matvec(image)),
        np.asarray(expected.matvec(image)),
        atol=1e-6,
    )


def test_psf_imager_linear_operator_adjoint_and_flatten():
    grid, spectrum = _test_grid_and_spectrum()
    lens = ThinLens(focal_length_um=65.0, aperture_diameter_um=15.0)
    rs = RSPropagator(use_sampling_planner=False, warn_on_regime_mismatch=False)
    imager = PSFImager(
        optical_layer=lens,
        propagator=rs,
        output_distance_um=65.0,
        calibration_source="impulse",
        mode="otf",
    )
    template = Field.plane_wave(grid=grid, spectrum=spectrum).to_intensity()

    op = imager.linear_operator(template, cache="otf", flatten=False)
    x = jnp.linspace(
        0.0,
        1.0,
        spectrum.size * grid.ny * grid.nx,
        dtype=jnp.float32,
    ).reshape((spectrum.size, grid.ny, grid.nx))
    y = jnp.linspace(
        1.0,
        2.0,
        spectrum.size * grid.ny * grid.nx,
        dtype=jnp.float32,
    ).reshape((spectrum.size, grid.ny, grid.nx))

    lhs = jnp.vdot(op.matvec(x), y)
    rhs = jnp.vdot(x, op.rmatvec(y))
    np.testing.assert_allclose(np.asarray(lhs), np.asarray(rhs), atol=3e-5, rtol=1e-5)

    op_flat = imager.linear_operator(template, cache="otf", flatten=True)
    x_flat = x.reshape(-1)
    y_flat = y.reshape(-1)
    out_flat = op_flat.matvec(x_flat)
    adj_flat = op_flat.rmatvec(y_flat)

    assert op_flat.in_shape == (spectrum.size * grid.ny * grid.nx,)
    assert op_flat.out_shape == (spectrum.size * grid.ny * grid.nx,)
    np.testing.assert_allclose(
        np.asarray(out_flat.reshape((spectrum.size, grid.ny, grid.nx))),
        np.asarray(op.matvec(x)),
        atol=3e-5,
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(adj_flat.reshape((spectrum.size, grid.ny, grid.nx))),
        np.asarray(op.rmatvec(y)),
        atol=3e-5,
        rtol=1e-5,
    )


def test_psf_only_linear_operator_supports_broadcast_psf_and_exact_adjoint():
    psf = jnp.arange(15, dtype=jnp.float32).reshape((1, 3, 5)) / 15.0
    op_psf = PSFImager.linear_operator_from_psf(
        psf,
        num_wavelengths=2,
        cache="psf",
        flatten=False,
        pixel_area_um2=1.0,
    )
    op_otf = PSFImager.linear_operator_from_psf(
        psf,
        num_wavelengths=2,
        cache="otf",
        flatten=False,
        pixel_area_um2=1.0,
    )
    x = jnp.arange(30, dtype=jnp.float32).reshape((2, 3, 5))
    y = jnp.flip(x, axis=(-2, -1)) + 0.25

    np.testing.assert_allclose(
        np.asarray(op_psf.matvec(x)),
        np.asarray(op_otf.matvec(x)),
        atol=2e-6,
        rtol=1e-5,
    )
    for op in (op_psf, op_otf):
        lhs = jnp.vdot(op.matvec(x), y)
        rhs = jnp.vdot(x, op.rmatvec(y))
        np.testing.assert_allclose(np.asarray(lhs), np.asarray(rhs), atol=2e-5, rtol=1e-5)


def test_psf_imager_linear_operator_requires_unbatched_template():
    grid, spectrum = _test_grid_and_spectrum()
    lens = ThinLens(focal_length_um=65.0, aperture_diameter_um=15.0)
    rs = RSPropagator(use_sampling_planner=False, warn_on_regime_mismatch=False)
    imager = PSFImager(
        optical_layer=lens,
        propagator=rs,
        output_distance_um=65.0,
        calibration_source="impulse",
        mode="otf",
    )

    base = Field.plane_wave(grid=grid, spectrum=spectrum).to_intensity()
    batched = Intensity(
        data=base.data[None, ...],
        grid=base.grid,
        spectrum=base.spectrum,
    )
    with pytest.raises(ValueError, match="unbatched template intensity"):
        imager.linear_operator(batched)


def test_psf_imager_auto_mode_matches_otf_on_large_grid():
    grid = Grid.from_extent(nx=96, ny=96, dx_um=1.0, dy_um=1.0)
    spectrum = Spectrum.from_scalar(0.532)
    lens = ThinLens(focal_length_um=70.0, aperture_diameter_um=16.0)
    rs = RSPropagator(use_sampling_planner=False, warn_on_regime_mismatch=False)
    field = Field.plane_wave(grid=grid, spectrum=spectrum).apply_phase(0.15)
    intensity = field.to_intensity()

    auto_mode = PSFImager(
        optical_layer=lens,
        propagator=rs,
        output_distance_um=70.0,
        calibration_source="impulse",
        mode="auto",
    )
    otf_mode = PSFImager(
        optical_layer=lens,
        propagator=rs,
        output_distance_um=70.0,
        calibration_source="impulse",
        mode="otf",
    )

    out_auto = auto_mode.forward(intensity).data
    out_otf = otf_mode.forward(intensity).data
    np.testing.assert_allclose(np.asarray(out_auto), np.asarray(out_otf), atol=3e-5, rtol=1e-5)


def test_psf_imager_psf_integral_retains_physical_throughput():
    grid = Grid.from_extent(nx=31, ny=31, dx_um=1.0, dy_um=1.0)
    spectrum = Spectrum.from_array(jnp.array([0.450, 0.633], dtype=jnp.float32))
    mask = PhaseMask(phase_map_rad=jnp.zeros(grid.shape, dtype=jnp.float32))
    asm = ASMPropagator(
        distance_um=0.1,
        use_sampling_planner=False,
        warn_on_regime_mismatch=False,
    )
    field = Field.plane_wave(grid=grid, spectrum=spectrum)
    imager = PSFImager(
        optical_layer=mask,
        propagator=asm,
        output_distance_um=0.1,
        calibration_source="impulse",
    )

    psf = imager.build_psf(field)
    np.testing.assert_allclose(
        np.asarray(psf.power()),
        np.asarray(psf.data.sum(axis=(-2, -1))),
        atol=1e-5,
    )
    assert np.all(np.asarray(psf.power()) <= 1.0 + 1e-5)
