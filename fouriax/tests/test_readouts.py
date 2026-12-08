import jax
import jax.numpy as jnp
import numpy as np

from fouriax.optics import (
    Field,
    Grid,
    Spectrum,
    field_readout,
    integrate_intensity,
    intensity_readout,
)


def _plane_wave_field(*, amplitude: float = 1.0) -> Field:
    grid = Grid.from_extent(nx=8, ny=6, dx_um=1.0, dy_um=1.0)
    spectrum = Spectrum.from_scalar(0.532)
    return Field.plane_wave(grid=grid, spectrum=spectrum, amplitude=amplitude)


def test_field_readout_defaults_to_input_domain_without_transform():
    field = _plane_wave_field(amplitude=2.0)
    field_k = field.to_kspace()

    measured = field_readout(field_k)
    np.testing.assert_allclose(np.asarray(measured), np.asarray(field_k.data), atol=1e-6)


def test_field_readout_can_convert_domain():
    field = _plane_wave_field(amplitude=2.0)
    field_k = field.to_kspace()

    measured = field_readout(field_k, output_domain="spatial")
    np.testing.assert_allclose(np.asarray(measured), np.asarray(field.data), atol=1e-5)


def test_intensity_readout_defaults_to_input_domain_without_transform():
    field = _plane_wave_field(amplitude=2.0)
    field_k = field.to_kspace()

    measured = intensity_readout(field_k)
    expected = np.abs(np.asarray(field_k.data)) ** 2
    np.testing.assert_allclose(np.asarray(measured), expected, atol=1e-6)


def test_intensity_readout_can_convert_to_spatial_domain():
    field = _plane_wave_field(amplitude=2.0)
    field_k = field.to_kspace()

    measured = intensity_readout(field_k, output_domain="spatial")
    expected = np.abs(np.asarray(field.data)) ** 2
    np.testing.assert_allclose(np.asarray(measured), expected, atol=1e-5)


def test_intensity_readout_preserves_gradients():
    grid = Grid.from_extent(nx=8, ny=8, dx_um=1.0, dy_um=1.0)
    spectrum = Spectrum.from_scalar(0.532)

    def loss_fn(amplitude: jnp.ndarray) -> jnp.ndarray:
        field = Field.plane_wave(grid=grid, spectrum=spectrum, amplitude=amplitude)
        intensity = intensity_readout(field, output_domain="kspace", sum_wavelengths=True)
        return jnp.mean(intensity)

    grad = jax.grad(loss_fn)(jnp.asarray(1.5, dtype=jnp.float32))
    assert jnp.isfinite(grad)
    assert float(jnp.abs(grad)) > 0.0


def test_integrate_intensity_region_mask():
    field = _plane_wave_field(amplitude=2.0)
    region_mask = jnp.zeros(field.grid.shape, dtype=jnp.float32).at[:2, :2].set(1.0)

    measured = integrate_intensity(field, region_mask=region_mask)
    np.testing.assert_allclose(np.asarray(measured), 16.0, atol=1e-6)
