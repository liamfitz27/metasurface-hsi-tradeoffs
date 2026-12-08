import jax.numpy as jnp
import numpy as np

from fouriax.optics import AmplitudeMask, ASMPropagator, DetectorArray, Field, Grid, Spectrum


def test_multispectral_physical_power_capture_decreases_with_distance():
    """A same-size detector captures less multispectral power as the beam spreads."""
    grid = Grid.from_extent(nx=128, ny=128, dx_um=0.5, dy_um=0.5)
    aperture_grid = Grid.from_extent(nx=16, ny=16, dx_um=0.5, dy_um=0.5)
    spectrum = Spectrum.from_array(jnp.array([0.450, 0.532, 0.633], dtype=jnp.float32))
    x, y = grid.spatial_grid()
    aperture_half_width_x = 0.5 * aperture_grid.nx * aperture_grid.dx_um
    aperture_half_width_y = 0.5 * aperture_grid.ny * aperture_grid.dy_um
    amplitude = (
        (jnp.abs(x) <= aperture_half_width_x)
        & (jnp.abs(y) <= aperture_half_width_y)
    ).astype(jnp.float32)
    field = AmplitudeMask(amplitude_map=1.0).forward(
        Field.plane_wave(grid=grid, spectrum=spectrum, amplitude=amplitude)
    )

    bandwidths_um = jnp.array([0.010, 0.020, 0.030], dtype=jnp.float32)
    input_energy_by_wavelength = np.asarray(field.power(), dtype=np.float64)
    detector = DetectorArray(
        detector_grid=aperture_grid,
        spectral_bandwidths_um=bandwidths_um,
        sum_wavelengths=False,
    )
    distances_um = (0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0)
    output_energy_by_wavelength = []
    for distance_um in distances_um:
        propagated = ASMPropagator(
            distance_um=distance_um,
            use_sampling_planner=False,
            warn_on_regime_mismatch=False,
        ).forward(field)
        output_energy_by_wavelength.append(
            np.asarray(jnp.sum(detector.read(propagated), axis=(-2, -1)), dtype=np.float64)
        )

    output_energy_by_wavelength = np.asarray(output_energy_by_wavelength)
    input_energy = np.sum(input_energy_by_wavelength * np.asarray(bandwidths_um))
    fractions_by_wavelength = output_energy_by_wavelength / (
        input_energy_by_wavelength * np.asarray(bandwidths_um)
    )[None, :]
    fractions = np.sum(output_energy_by_wavelength, axis=1) / input_energy

    np.testing.assert_allclose(input_energy_by_wavelength, 64.0, atol=2e-6)
    np.testing.assert_allclose(fractions_by_wavelength[0], 1.0, atol=5e-5)
    np.testing.assert_allclose(fractions[0], 1.0, atol=5e-5)
    assert np.all(fractions_by_wavelength < 1.0)
    assert np.all(fractions < 1.0)
    assert np.all(np.diff(fractions_by_wavelength, axis=0) < -1e-5)
    assert np.all(np.diff(fractions) < -1e-5)


def test_lossless_asm_preserves_integrated_multispectral_power():
    grid = Grid.from_extent(nx=64, ny=64, dx_um=0.5, dy_um=0.5)
    spectrum = Spectrum.from_array(jnp.array([0.450, 0.532, 0.633], dtype=jnp.float32))
    field = AmplitudeMask(amplitude_map=1.0).forward(
        Field.plane_wave(grid=grid, spectrum=spectrum)
    )
    input_power = np.asarray(field.power())

    for distance_um in (0.1, 1.0, 10.0, 40.0):
        propagated = ASMPropagator(
            distance_um=distance_um,
            use_sampling_planner=False,
            warn_on_regime_mismatch=False,
        ).forward(field)
        np.testing.assert_allclose(
            np.asarray(propagated.power()),
            input_power,
            atol=2e-4,
            rtol=1e-6,
        )
