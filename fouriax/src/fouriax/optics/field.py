from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, cast

import jax.numpy as jnp

from fouriax.optics.grid import Grid, Spectrum


@dataclass(frozen=True)
class Intensity:
    """Real-valued spatial intensity over a 2D grid for one or more wavelengths."""

    data: jnp.ndarray
    grid: Grid
    spectrum: Spectrum

    @classmethod
    def zeros(
        cls,
        grid: Grid,
        spectrum: Spectrum,
        dtype=jnp.float32,
    ) -> "Intensity":
        intensity = cls(
            data=jnp.zeros((spectrum.size, grid.ny, grid.nx), dtype=dtype),
            grid=grid,
            spectrum=spectrum,
        )
        intensity.validate()
        return intensity

    @property
    def batch_shape(self) -> tuple[int, ...]:
        return self.data.shape[:-3]

    @property
    def has_batch(self) -> bool:
        return bool(self.batch_shape)

    def power(self) -> jnp.ndarray:
        """Return spatially integrated power per wavelength."""
        return jnp.sum(self.data, axis=(-2, -1)) * self.grid.pixel_area_um2

    def sum_wavelengths(self) -> jnp.ndarray:
        return jnp.sum(self.data, axis=-3)

    def validate(self) -> None:
        self.grid.validate()
        self.spectrum.validate()
        if self.data.ndim < 3:
            raise ValueError(
                "intensity data must have shape (*batch, num_wavelengths, ny, nx)"
            )
        expected_shape = (self.spectrum.size, self.grid.ny, self.grid.nx)
        if self.data.shape[-3:] != expected_shape:
            raise ValueError(
                "intensity data shape mismatch: got "
                f"{self.data.shape}, expected trailing shape {expected_shape}"
            )
        if jnp.issubdtype(self.data.dtype, jnp.complexfloating):
            raise ValueError("intensity data must be real-valued")


@dataclass(frozen=True)
class Field:
    """Complex optical field over a 2D grid for one or more wavelengths."""

    data: jnp.ndarray
    grid: Grid
    spectrum: Spectrum
    polarization_mode: Literal["scalar", "jones"] = "scalar"
    domain: Literal["spatial", "kspace"] = "spatial"
    kx_pixel_size_cyc_per_um: float | None = None
    ky_pixel_size_cyc_per_um: float | None = None

    def __post_init__(self) -> None:
        if self.polarization_mode not in ("scalar", "jones"):
            raise ValueError("polarization_mode must be one of: scalar, jones")
        if self.domain not in ("spatial", "kspace"):
            raise ValueError("domain must be one of: spatial, kspace")

        default_kx, default_ky = self.grid.kspace_pixel_size_cyc_per_um()
        kx = (
            default_kx
            if self.kx_pixel_size_cyc_per_um is None
            else self.kx_pixel_size_cyc_per_um
        )
        ky = (
            default_ky
            if self.ky_pixel_size_cyc_per_um is None
            else self.ky_pixel_size_cyc_per_um
        )

        if kx <= 0 or ky <= 0:
            raise ValueError("kx/ky pixel sizes must be strictly positive")

        object.__setattr__(self, "kx_pixel_size_cyc_per_um", float(kx))
        object.__setattr__(self, "ky_pixel_size_cyc_per_um", float(ky))

    @classmethod
    def zeros(
        cls,
        grid: Grid,
        spectrum: Spectrum,
        dtype=jnp.complex64,
    ) -> "Field":
        data = jnp.zeros((spectrum.size, grid.ny, grid.nx), dtype=dtype)
        field = cls(data=data, grid=grid, spectrum=spectrum)
        field.validate()
        return field

    @classmethod
    def plane_wave(
        cls,
        grid: Grid,
        spectrum: Spectrum,
        amplitude: float | jnp.ndarray = 1.0,
        phase: float | jnp.ndarray = 0.0,
        dtype=jnp.complex64,
    ) -> "Field":
        amp = jnp.asarray(amplitude, dtype=jnp.float32)
        phs = jnp.asarray(phase, dtype=jnp.float32)
        base = jnp.ones((spectrum.size, grid.ny, grid.nx), dtype=dtype)
        data = base * amp * jnp.exp(1j * phs)
        field = cls(data=data, grid=grid, spectrum=spectrum)
        field.validate()
        return field

    @classmethod
    def plane_wave_jones(
        cls,
        grid: Grid,
        spectrum: Spectrum,
        ex: complex | jnp.ndarray = 1.0 + 0.0j,
        ey: complex | jnp.ndarray = 0.0 + 0.0j,
        dtype=jnp.complex64,
    ) -> "Field":
        ex_arr = jnp.asarray(ex, dtype=dtype)
        ey_arr = jnp.asarray(ey, dtype=dtype)
        base = jnp.ones((spectrum.size, grid.ny, grid.nx), dtype=dtype)
        ex_data = base * ex_arr
        ey_data = base * ey_arr
        data = jnp.stack([ex_data, ey_data], axis=1)
        field = cls(
            data=data,
            grid=grid,
            spectrum=spectrum,
            polarization_mode="jones",
        )
        field.validate()
        return field

    @property
    def is_jones(self) -> bool:
        return self.polarization_mode == "jones"

    @property
    def batch_shape(self) -> tuple[int, ...]:
        return self.data.shape[:-4] if self.is_jones else self.data.shape[:-3]

    @property
    def has_batch(self) -> bool:
        return bool(self.batch_shape)

    @property
    def num_polarization_channels(self) -> int:
        return 2 if self.is_jones else 1

    def component_intensity(self) -> jnp.ndarray:
        if self.is_jones:
            return jnp.abs(self.data) ** 2
        return (jnp.abs(self.data) ** 2)[..., None, :, :]

    def intensity(self) -> jnp.ndarray:
        return jnp.sum(self.component_intensity(), axis=-3)

    def to_intensity(self) -> Intensity:
        field_spatial = self.to_spatial()
        intensity = Intensity(
            data=field_spatial.intensity().astype(field_spatial.data.real.dtype),
            grid=field_spatial.grid,
            spectrum=field_spatial.spectrum,
        )
        intensity.validate()
        return intensity

    def phase(self) -> jnp.ndarray:
        return jnp.angle(self.data)

    def power(self) -> jnp.ndarray:
        """Return integrated optical power per wavelength.

        Spatial-domain fields are integrated over the sampled pixel area.  A
        k-space field stores the unnormalised FFT of that spatial field, so
        Parseval's identity is applied with the reciprocal-grid pixel area.
        This keeps ``field.to_kspace().power()`` equal to
        ``field.to_spatial().power()`` without changing the FFT convention.
        """
        summed_intensity = jnp.sum(self.intensity(), axis=(-2, -1))
        if self.domain == "spatial":
            return summed_intensity * self.grid.pixel_area_um2

        dkx, dky = self.kspace_pixel_size_cyc_per_um
        reciprocal_pixel_area = jnp.asarray(dkx * dky, dtype=summed_intensity.dtype)
        spatial_pixel_area = jnp.asarray(self.grid.pixel_area_um2, dtype=summed_intensity.dtype)
        return summed_intensity * spatial_pixel_area**2 * reciprocal_pixel_area

    def normalize_power(self, target: float = 1.0, eps: float = 1e-12) -> "Field":
        current = self.power()
        if not bool(jnp.all(current > eps)):
            raise ValueError("cannot normalize field with near-zero power")
        scale = jnp.sqrt(jnp.asarray(target, dtype=current.dtype) / current)
        if self.is_jones:
            scale = scale[..., None, None, None]
        else:
            scale = scale[..., None, None]
        return Field(
            data=self.data * scale,
            grid=self.grid,
            spectrum=self.spectrum,
            polarization_mode=self.polarization_mode,
            domain=self.domain,
            kx_pixel_size_cyc_per_um=self.kx_pixel_size_cyc_per_um,
            ky_pixel_size_cyc_per_um=self.ky_pixel_size_cyc_per_um,
        )

    def apply_phase(self, phase_map: jnp.ndarray | float) -> "Field":
        phs = jnp.asarray(phase_map, dtype=jnp.float32)
        if self.is_jones and phs.ndim in (2, 3):
            phs = phs[:, None, :, :] if phs.ndim == 3 else phs[None, None, :, :]
        return Field(
            data=self.data * jnp.exp(1j * phs),
            grid=self.grid,
            spectrum=self.spectrum,
            polarization_mode=self.polarization_mode,
            domain=self.domain,
            kx_pixel_size_cyc_per_um=self.kx_pixel_size_cyc_per_um,
            ky_pixel_size_cyc_per_um=self.ky_pixel_size_cyc_per_um,
        )

    def apply_amplitude(self, mask: jnp.ndarray | float) -> "Field":
        amp = jnp.asarray(mask, dtype=self.data.real.dtype)
        if self.is_jones and amp.ndim in (2, 3):
            amp = amp[:, None, :, :] if amp.ndim == 3 else amp[None, None, :, :]
        return Field(
            data=self.data * amp,
            grid=self.grid,
            spectrum=self.spectrum,
            polarization_mode=self.polarization_mode,
            domain=self.domain,
            kx_pixel_size_cyc_per_um=self.kx_pixel_size_cyc_per_um,
            ky_pixel_size_cyc_per_um=self.ky_pixel_size_cyc_per_um,
        )

    def to_kspace(self) -> "Field":
        if self.domain == "kspace":
            return self
        data = jnp.fft.fftn(self.data, axes=(-2, -1))
        kx, ky = self.grid.kspace_pixel_size_cyc_per_um()
        return Field(
            data=data,
            grid=self.grid,
            spectrum=self.spectrum,
            polarization_mode=self.polarization_mode,
            domain="kspace",
            kx_pixel_size_cyc_per_um=kx,
            ky_pixel_size_cyc_per_um=ky,
        )

    def to_spatial(self) -> "Field":
        if self.domain == "spatial":
            return self
        data = jnp.fft.ifftn(self.data, axes=(-2, -1))
        kx, ky = self.grid.kspace_pixel_size_cyc_per_um()
        return Field(
            data=data,
            grid=self.grid,
            spectrum=self.spectrum,
            polarization_mode=self.polarization_mode,
            domain="spatial",
            kx_pixel_size_cyc_per_um=kx,
            ky_pixel_size_cyc_per_um=ky,
        )

    @property
    def spatial_pixel_size_um(self) -> tuple[float, float]:
        return (self.grid.dx_um, self.grid.dy_um)

    @property
    def kspace_pixel_size_cyc_per_um(self) -> tuple[float, float]:
        if self.kx_pixel_size_cyc_per_um is None or self.ky_pixel_size_cyc_per_um is None:
            raise ValueError("k-space pixel size metadata is not initialized")
        return (
            float(cast(float, self.kx_pixel_size_cyc_per_um)),
            float(cast(float, self.ky_pixel_size_cyc_per_um)),
        )

    def validate(self) -> None:
        self.grid.validate()
        self.spectrum.validate()
        expected_shape: tuple[int, ...]
        if self.polarization_mode == "scalar":
            if self.data.ndim < 3:
                raise ValueError(
                    "scalar field data must have shape (*batch, num_wavelengths, ny, nx)"
                )
            expected_shape = (self.spectrum.size, self.grid.ny, self.grid.nx)
        else:
            if self.data.ndim < 4:
                raise ValueError(
                    "jones field data must have shape (*batch, num_wavelengths, 2, ny, nx)"
                )
            expected_shape = (self.spectrum.size, 2, self.grid.ny, self.grid.nx)
        if self.data.shape[-len(expected_shape) :] != expected_shape:
            raise ValueError(
                "field data shape mismatch: got "
                f"{self.data.shape}, expected trailing shape {expected_shape}"
            )

def _expand_map(
    value: jnp.ndarray | float,
    field: Field,
    *,
    dtype: jnp.dtype,
    name: str,
) -> jnp.ndarray:
    arr = jnp.asarray(value, dtype=dtype)
    if field.is_jones:
        if arr.ndim == 0:
            return arr
        if arr.ndim == 2:
            if arr.shape != (field.grid.ny, field.grid.nx):
                raise ValueError(
                    f"{name} shape mismatch: got {arr.shape}, expected "
                    f"{(field.grid.ny, field.grid.nx)}"
                )
            return arr[None, None, :, :]
        if arr.ndim == 3:
            if arr.shape[1:] != (field.grid.ny, field.grid.nx):
                raise ValueError(
                    f"{name} shape mismatch: got {arr.shape[1:]}, "
                    f"expected {(field.grid.ny, field.grid.nx)}"
                )
            if arr.shape[0] not in (1, 2, field.spectrum.size):
                raise ValueError(
                    f"{name} leading-axis mismatch: got {arr.shape[0]}, expected 1, 2, "
                    f"or {field.spectrum.size}"
                )
            if arr.shape[0] == 2:
                return arr[None, :, :, :]
            return arr[:, None, :, :]
        if arr.ndim == 4:
            if arr.shape[2:] != (field.grid.ny, field.grid.nx):
                raise ValueError(
                    f"{name} shape mismatch: got {arr.shape[2:]}, "
                    f"expected {(field.grid.ny, field.grid.nx)}"
                )
            if arr.shape[0] not in (1, field.spectrum.size):
                raise ValueError(
                    f"{name} wavelength axis mismatch: got {arr.shape[0]}, expected 1 or "
                    f"{field.spectrum.size}"
                )
            if arr.shape[1] not in (1, 2):
                raise ValueError(
                    f"{name} polarization axis mismatch: got {arr.shape[1]}, expected 1 or 2"
                )
            return arr
        raise ValueError(
            f"{name} must be scalar, (ny, nx), (k, ny, nx), or (wavelength, pol, ny, nx)"
        )

    if arr.ndim == 0:
        return arr
    if arr.ndim == 2:
        if arr.shape != (field.grid.ny, field.grid.nx):
            raise ValueError(
                f"{name} shape mismatch: got {arr.shape}, expected {(field.grid.ny, field.grid.nx)}"
            )
        return arr[None, :, :]
    if arr.ndim == 3:
        if arr.shape[1:] != (field.grid.ny, field.grid.nx):
            raise ValueError(
                f"{name} shape mismatch: got {arr.shape[1:]}, "
                f"expected {(field.grid.ny, field.grid.nx)}"
            )
        if arr.shape[0] not in (1, field.spectrum.size):
            raise ValueError(
                f"{name} wavelength axis mismatch: got {arr.shape[0]}, expected 1 or "
                f"{field.spectrum.size}"
            )
        return arr
    raise ValueError(f"{name} must be scalar, (ny, nx), or (num_wavelengths, ny, nx)")


def _expand_jones_matrix_map(
    jones_matrix: jnp.ndarray,
    field: Field,
    *,
    name: str,
) -> jnp.ndarray:
    arr = jnp.asarray(jones_matrix, dtype=field.data.dtype)
    if not field.is_jones:
        raise ValueError(f"{name} requires polarization_mode='jones'")
    if arr.ndim == 2:
        if arr.shape != (2, 2):
            raise ValueError(f"{name} shape mismatch: got {arr.shape}, expected (2, 2)")
        return arr
    if arr.ndim == 4:
        if arr.shape[:2] != (2, 2) or arr.shape[2:] != (field.grid.ny, field.grid.nx):
            raise ValueError(
                f"{name} shape mismatch: got {arr.shape}, expected (2, 2, ny, nx)"
            )
        return arr[None, :, :, :, :]
    if arr.ndim == 5:
        if arr.shape[0] not in (1, field.spectrum.size):
            raise ValueError(
                f"{name} wavelength axis mismatch: got {arr.shape[0]}, expected 1 or "
                f"{field.spectrum.size}"
            )
        if arr.shape[1:3] != (2, 2) or arr.shape[3:] != (field.grid.ny, field.grid.nx):
            raise ValueError(
                f"{name} shape mismatch: got {arr.shape}, expected (w, 2, 2, ny, nx)"
            )
        return arr
    raise ValueError(
        f"{name} must have shape (2, 2), (2, 2, ny, nx), or (wavelength, 2, 2, ny, nx)"
    )


def _require_domain(
    field: Field,
    *,
    expected: Literal["spatial", "kspace"],
    layer_name: str,
) -> None:
    if field.domain == expected:
        return
    if expected == "spatial":
        raise ValueError(
            f"{layer_name} requires spatial-domain input; "
            "insert InverseFourierTransform before this layer."
        )
    raise ValueError(
        f"{layer_name} requires kspace-domain input; "
        "insert FourierTransform before this layer."
    )


def _with_field_metadata(
    data: jnp.ndarray,
    field: Field,
    *,
    domain: Literal["spatial", "kspace"] | None = None,
) -> Field:
    return Field(
        data=data,
        grid=field.grid,
        spectrum=field.spectrum,
        polarization_mode=field.polarization_mode,
        domain=field.domain if domain is None else domain,
        kx_pixel_size_cyc_per_um=field.kx_pixel_size_cyc_per_um,
        ky_pixel_size_cyc_per_um=field.ky_pixel_size_cyc_per_um,
    )


__all__ = [
    "Intensity",
    "Field",
    "_expand_map",
    "_expand_jones_matrix_map",
    "_require_domain",
    "_with_field_metadata",
]
