from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class Grid:
    """Regular 2D sampling lattice with pixel spacing in micrometers."""

    nx: int
    ny: int
    dx_um: float
    dy_um: float

    @classmethod
    def from_extent(cls, nx: int, ny: int, dx_um: float, dy_um: float) -> "Grid":
        grid = cls(nx=nx, ny=ny, dx_um=dx_um, dy_um=dy_um)
        grid.validate()
        return grid

    @property
    def shape(self) -> tuple[int, int]:
        return (self.ny, self.nx)

    @property
    def pixel_area_um2(self) -> float:
        """Area represented by one spatial sample in square micrometers."""
        return self.dx_um * self.dy_um

    def frequency_grid(self) -> tuple[jnp.ndarray, jnp.ndarray]:
        self.validate()
        fx_1d = jnp.fft.fftfreq(self.nx, d=self.dx_um)
        fy_1d = jnp.fft.fftfreq(self.ny, d=self.dy_um)
        fx, fy = jnp.meshgrid(fx_1d, fy_1d, indexing="xy")
        return fx, fy

    def spatial_grid(self) -> tuple[jnp.ndarray, jnp.ndarray]:
        self.validate()
        x_1d = (jnp.arange(self.nx) - (self.nx - 1) / 2.0) * self.dx_um
        y_1d = (jnp.arange(self.ny) - (self.ny - 1) / 2.0) * self.dy_um
        x, y = jnp.meshgrid(x_1d, y_1d, indexing="xy")
        return x, y

    def kspace_pixel_size_cyc_per_um(self) -> tuple[float, float]:
        self.validate()
        return (1.0 / (self.nx * self.dx_um), 1.0 / (self.ny * self.dy_um))

    def validate(self) -> None:
        if self.nx <= 0 or self.ny <= 0:
            raise ValueError("grid sizes nx and ny must be positive integers")
        if self.dx_um <= 0 or self.dy_um <= 0:
            raise ValueError("grid spacings dx_um and dy_um must be positive")


@dataclass(frozen=True)
class Spectrum:
    """Immutable collection of wavelengths in micrometers."""

    wavelengths_um: jnp.ndarray

    @classmethod
    def from_scalar(cls, wavelength_um: float) -> "Spectrum":
        spectrum = cls(wavelengths_um=jnp.asarray([wavelength_um], dtype=jnp.float32))
        spectrum.validate()
        return spectrum

    @classmethod
    def from_array(cls, wavelengths_um: jnp.ndarray) -> "Spectrum":
        spectrum = cls(wavelengths_um=jnp.asarray(wavelengths_um, dtype=jnp.float32))
        spectrum.validate()
        return spectrum

    @property
    def size(self) -> int:
        return int(self.wavelengths_um.shape[0])

    def validate(self) -> None:
        if self.wavelengths_um.ndim != 1:
            raise ValueError("spectrum wavelengths_um must be a 1D array")
        if self.wavelengths_um.size == 0:
            raise ValueError("spectrum must contain at least one wavelength")
        if isinstance(self.wavelengths_um, jax.core.Tracer):
            return
        if np.any(np.asarray(self.wavelengths_um) <= 0):
            raise ValueError("all wavelengths_um must be strictly positive")


__all__ = ["Grid", "Spectrum"]
