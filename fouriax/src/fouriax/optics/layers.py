from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp

from fouriax.optics.field import Field, _expand_map, _require_domain, _with_field_metadata
from fouriax.optics.imaging import PSFImager
from fouriax.optics.interfaces import OpticalLayer
from fouriax.optics.polarization import JonesMatrixLayer, KJonesMatrixLayer


@dataclass(frozen=True)
class OpticalModule(OpticalLayer):
    """Sequential container for optical layers."""

    layers: tuple[OpticalLayer, ...]

    def forward(self, field: Field) -> Field:
        output = field
        for stage in self.layers:
            output = stage.forward(output)
        return output

    def trace(self, field: Field, include_input: bool = True) -> list[Field]:
        """Return field states at explicit layer boundaries."""
        output = field
        states: list[Field] = [output] if include_input else []
        for stage in self.layers:
            output = stage.forward(output)
            states.append(output)
        return states

@dataclass(frozen=True)
class PhaseMask(OpticalLayer):
    """Spatial-domain phase-only modulation layer."""

    phase_map_rad: jnp.ndarray | float

    def forward(self, field: Field) -> Field:
        _require_domain(field, expected="spatial", layer_name="PhaseMask")
        self.validate_for(field)
        phase = _expand_map(
            self.phase_map_rad,
            field,
            dtype=jnp.float32,
            name="phase_map_rad",
        )
        return field.apply_phase(phase)

@dataclass(frozen=True)
class AmplitudeMask(OpticalLayer):
    """Spatial-domain amplitude modulation layer."""

    amplitude_map: jnp.ndarray | float

    def forward(self, field: Field) -> Field:
        _require_domain(field, expected="spatial", layer_name="AmplitudeMask")
        self.validate_for(field)
        amplitude = _expand_map(
            self.amplitude_map,
            field,
            dtype=field.data.real.dtype,
            name="amplitude_map",
        )
        return field.apply_amplitude(amplitude)

@dataclass(frozen=True)
class ComplexMask(OpticalLayer):
    """Spatial-domain complex-valued modulation layer."""

    amplitude_map: jnp.ndarray | float = 1.0
    phase_map_rad: jnp.ndarray | float = 0.0

    def forward(self, field: Field) -> Field:
        _require_domain(field, expected="spatial", layer_name="ComplexMask")
        self.validate_for(field)
        amplitude = _expand_map(
            self.amplitude_map,
            field,
            dtype=field.data.real.dtype,
            name="amplitude_map",
        )
        phase = _expand_map(
            self.phase_map_rad,
            field,
            dtype=jnp.float32,
            name="phase_map_rad",
        )
        return field.apply_amplitude(amplitude).apply_phase(phase)

@dataclass(frozen=True)
class KSpacePhaseMask(OpticalLayer):
    """k-space phase-only modulation layer."""

    phase_map_rad: jnp.ndarray | float

    def forward(self, field: Field) -> Field:
        _require_domain(field, expected="kspace", layer_name="KSpacePhaseMask")
        self.validate_for(field)
        phase = _expand_map(
            self.phase_map_rad,
            field,
            dtype=jnp.float32,
            name="phase_map_rad",
        )
        data = field.data * jnp.exp(1j * phase)
        return _with_field_metadata(data, field)

@dataclass(frozen=True)
class KSpaceAmplitudeMask(OpticalLayer):
    """k-space amplitude modulation layer."""

    amplitude_map: jnp.ndarray | float

    def forward(self, field: Field) -> Field:
        _require_domain(field, expected="kspace", layer_name="KSpaceAmplitudeMask")
        self.validate_for(field)
        amplitude = _expand_map(
            self.amplitude_map,
            field,
            dtype=field.data.real.dtype,
            name="amplitude_map",
        )
        data = field.data * amplitude
        return _with_field_metadata(data, field)

@dataclass(frozen=True)
class KSpaceComplexMask(OpticalLayer):
    """k-space complex-valued modulation layer."""

    amplitude_map: jnp.ndarray | float = 1.0
    phase_map_rad: jnp.ndarray | float = 0.0

    def forward(self, field: Field) -> Field:
        _require_domain(field, expected="kspace", layer_name="KSpaceComplexMask")
        self.validate_for(field)
        amplitude = _expand_map(
            self.amplitude_map,
            field,
            dtype=field.data.real.dtype,
            name="amplitude_map",
        )
        phase = _expand_map(
            self.phase_map_rad,
            field,
            dtype=jnp.float32,
            name="phase_map_rad",
        )
        data = field.data * amplitude * jnp.exp(1j * phase)
        return _with_field_metadata(data, field)

@dataclass(frozen=True)
class ThinLens(OpticalLayer):
    """Ideal thin lens applying a hyperbolic optical-path phase delay."""

    focal_length_um: float
    aperture_diameter_um: float | None = None

    def forward(self, field: Field) -> Field:
        _require_domain(field, expected="spatial", layer_name="ThinLens")
        self.validate_for(field)
        if self.focal_length_um <= 0:
            raise ValueError("focal_length_um must be strictly positive")

        x, y = field.grid.spatial_grid()
        r2 = x * x + y * y
        f_um = jnp.asarray(self.focal_length_um, dtype=r2.dtype)
        path_delta_um = jnp.sqrt(r2 + f_um * f_um) - f_um
        phase_stack = []
        for wavelength_um in field.spectrum.wavelengths_um:
            k_um_inv = (2.0 * jnp.pi) / jnp.asarray(wavelength_um, dtype=r2.dtype)
            phi = -k_um_inv * path_delta_um
            phase_stack.append(phi)
        phase = jnp.stack(phase_stack, axis=0)

        transformed = field.apply_phase(phase)

        if self.aperture_diameter_um is not None:
            if self.aperture_diameter_um <= 0:
                raise ValueError("aperture_diameter_um must be strictly positive")
            radius = self.aperture_diameter_um / 2.0
            aperture = (r2 <= radius * radius).astype(transformed.data.real.dtype)
            transformed = transformed.apply_amplitude(aperture[None, :, :])

        return transformed

@dataclass(frozen=True)
class FourierTransform(OpticalLayer):
    """Explicit spatial → k-space domain transform layer."""

    def forward(self, field: Field) -> Field:
        _require_domain(field, expected="spatial", layer_name="FourierTransform")
        self.validate_for(field)
        return field.to_kspace()


@dataclass(frozen=True)
class InverseFourierTransform(OpticalLayer):
    """Explicit k-space → spatial domain transform layer."""

    def forward(self, field: Field) -> Field:
        _require_domain(field, expected="kspace", layer_name="InverseFourierTransform")
        self.validate_for(field)
        return field.to_spatial()


__all__ = [
    "OpticalModule",
    "PhaseMask",
    "AmplitudeMask",
    "ComplexMask",
    "JonesMatrixLayer",
    "KSpacePhaseMask",
    "KSpaceAmplitudeMask",
    "KSpaceComplexMask",
    "KJonesMatrixLayer",
    "ThinLens",
    "PSFImager",
    "FourierTransform",
    "InverseFourierTransform",
]
