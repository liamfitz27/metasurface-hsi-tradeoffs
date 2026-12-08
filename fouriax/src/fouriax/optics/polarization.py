from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp

from fouriax.optics.field import (
    Field,
    _expand_jones_matrix_map,
    _require_domain,
    _with_field_metadata,
)
from fouriax.optics.interfaces import OpticalLayer


@dataclass(frozen=True)
class JonesMatrixLayer(OpticalLayer):
    """Spatial-domain Jones matrix modulation layer."""

    jones_matrix: jnp.ndarray

    def forward(self, field: Field) -> Field:
        _require_domain(field, expected="spatial", layer_name="JonesMatrixLayer")
        self.validate_for(field)
        matrix = _expand_jones_matrix_map(self.jones_matrix, field, name="jones_matrix")
        ex = field.data[..., 0, :, :]
        ey = field.data[..., 1, :, :]
        if matrix.ndim == 2:
            out_ex = matrix[0, 0] * ex + matrix[0, 1] * ey
            out_ey = matrix[1, 0] * ex + matrix[1, 1] * ey
        else:
            out_ex = matrix[..., 0, 0, :, :] * ex + matrix[..., 0, 1, :, :] * ey
            out_ey = matrix[..., 1, 0, :, :] * ex + matrix[..., 1, 1, :, :] * ey
        out = jnp.stack([out_ex, out_ey], axis=-3)
        return _with_field_metadata(out, field)

    def validate_for(self, field: Field) -> None:
        super().validate_for(field)
        if not field.is_jones:
            raise ValueError("JonesMatrixLayer requires polarization_mode='jones'")

@dataclass(frozen=True)
class KJonesMatrixLayer(OpticalLayer):
    """k-space Jones matrix modulation layer."""

    jones_matrix: jnp.ndarray

    def forward(self, field: Field) -> Field:
        _require_domain(field, expected="kspace", layer_name="KJonesMatrixLayer")
        self.validate_for(field)
        matrix = _expand_jones_matrix_map(self.jones_matrix, field, name="jones_matrix")
        ex = field.data[..., 0, :, :]
        ey = field.data[..., 1, :, :]
        if matrix.ndim == 2:
            out_ex = matrix[0, 0] * ex + matrix[0, 1] * ey
            out_ey = matrix[1, 0] * ex + matrix[1, 1] * ey
        else:
            out_ex = matrix[..., 0, 0, :, :] * ex + matrix[..., 0, 1, :, :] * ey
            out_ey = matrix[..., 1, 0, :, :] * ex + matrix[..., 1, 1, :, :] * ey
        out = jnp.stack([out_ex, out_ey], axis=-3)
        return _with_field_metadata(out, field)

    def validate_for(self, field: Field) -> None:
        super().validate_for(field)
        if not field.is_jones:
            raise ValueError("KJonesMatrixLayer requires polarization_mode='jones'")

__all__ = ["JonesMatrixLayer", "KJonesMatrixLayer"]
