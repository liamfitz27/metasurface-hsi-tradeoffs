"""Deterministic field and intensity readouts.

Readouts are deliberately separate from optical layers.  They may be applied
to the final field, or to states returned by :meth:`OpticalModule.trace`.
"""

from __future__ import annotations

from typing import Literal

import jax.numpy as jnp

from fouriax.optics.field import Field, Intensity


def _field_in_domain(
    field: Field,
    output_domain: Literal["spatial", "kspace"] | None,
) -> Field:
    if output_domain is None:
        return field
    if output_domain == "spatial":
        return field.to_spatial()
    if output_domain == "kspace":
        return field.to_kspace()
    raise ValueError("output_domain must be one of: spatial, kspace, or None")


def field_readout(
    field: Field,
    *,
    representation: Literal["complex", "real_imag", "amplitude_phase"] = "complex",
    output_domain: Literal["spatial", "kspace"] | None = None,
) -> jnp.ndarray:
    """Return a deterministic representation of a field."""
    field = _field_in_domain(field, output_domain)
    field.validate()
    if representation == "complex":
        return field.data
    if representation == "real_imag":
        return jnp.stack([field.data.real, field.data.imag], axis=-1)
    if representation == "amplitude_phase":
        return jnp.stack([jnp.abs(field.data), jnp.angle(field.data)], axis=-1)
    raise ValueError(
        "representation must be one of: complex, real_imag, amplitude_phase"
    )


def intensity_readout(
    field: Field,
    *,
    sum_wavelengths: bool = False,
    detector_masks: jnp.ndarray | None = None,
    channel_resolved: bool = False,
    output_domain: Literal["spatial", "kspace"] | None = None,
) -> jnp.ndarray:
    """Return a deterministic intensity readout from a field.

    ``detector_masks`` may have shape ``(num_detectors, ny, nx)`` and applies
    weighted spatial integration independently for each detector mask.
    """
    field = _field_in_domain(field, output_domain)
    field.validate()
    channel_resolved = channel_resolved and field.is_jones
    intensity = field.component_intensity() if channel_resolved else field.intensity()

    if detector_masks is not None:
        masks = jnp.asarray(detector_masks, dtype=jnp.float32)
        if masks.ndim != 3:
            raise ValueError("detector_masks must have shape (num_detectors, ny, nx)")
        if masks.shape[1:] != (field.grid.ny, field.grid.nx):
            raise ValueError(
                f"detector_masks spatial shape mismatch: got {masks.shape[1:]}, "
                f"expected {(field.grid.ny, field.grid.nx)}"
            )
        if channel_resolved:
            per_wavelength = jnp.einsum("...wcxy,dxy->...wcd", intensity, masks)
        else:
            per_wavelength = jnp.einsum("...wxy,dxy->...wd", intensity, masks)
        return (
            jnp.sum(per_wavelength, axis=-3 if channel_resolved else -2)
            if sum_wavelengths
            else per_wavelength
        )

    if sum_wavelengths:
        return jnp.sum(intensity, axis=-4 if channel_resolved else -3)
    return intensity


def integrate_intensity(
    field: Field | Intensity,
    *,
    region_mask: jnp.ndarray | None = None,
    sum_wavelengths: bool = True,
    channel_resolved: bool = False,
) -> jnp.ndarray:
    """Integrate intensity over an optional spatial region.

    Field inputs are converted to the spatial domain explicitly before their
    intensity is integrated.  The default result sums wavelengths and merges
    polarization channels.
    """
    field.validate()
    grid = field.grid
    if region_mask is None:
        mask = jnp.ones(grid.shape, dtype=jnp.float32)
    else:
        mask = jnp.asarray(region_mask, dtype=jnp.float32)
        if mask.shape != (grid.ny, grid.nx):
            raise ValueError(
                "region_mask must have shape "
                f"{(grid.ny, grid.nx)}, got {mask.shape}"
            )

    if isinstance(field, Field):
        field_spatial = field.to_spatial()
        if channel_resolved and field_spatial.is_jones:
            measured = jnp.einsum(
                "...wcxy,xy->...wc",
                field_spatial.component_intensity(),
                mask,
            )
            measured = measured * grid.pixel_area_um2
            return jnp.sum(measured, axis=-2) if sum_wavelengths else measured
        intensity = field_spatial.to_intensity()
    else:
        intensity = field

    measured = jnp.einsum("...wxy,xy->...w", intensity.data, mask)
    measured = measured * grid.pixel_area_um2
    return jnp.sum(measured, axis=-1) if sum_wavelengths else measured
