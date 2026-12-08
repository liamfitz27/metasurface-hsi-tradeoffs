from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable, Literal, cast

import jax
import jax.numpy as jnp

from fouriax.fft import (
    fftconvolve,
    fftconvolve_same_adjoint,
    fftconvolve_same_adjoint_with_otf,
    fftconvolve_same_with_otf,
)
from fouriax.linop import LinearOperator
from fouriax.optics.field import Field, Intensity, _require_domain
from fouriax.optics.grid import Grid
from fouriax.optics.interfaces import OpticalLayer


def _kernel_window_offset_px(n: int, d: float, origin_um: float, src_n: int, src_d: float) -> float:
    """Offset, in source pixels, of kernel window ``i``'s centre from source pixel ``i``."""
    window_centre_0 = -((n - 1) // 2) * d + origin_um
    pixel_centre_0 = -(src_n - 1) / 2.0 * src_d
    return (window_centre_0 - pixel_centre_0) / src_d


def _bin_psf_to_convolution_kernel(
    psf: jax.Array,
    psf_grid: Grid,
    conv_grid: Grid,
    origin_um: tuple[float, float] = (0.0, 0.0),
) -> jax.Array:
    """Average a PSF over the displacement windows of a same-mode convolution kernel.

    Kernel sample ``i`` (per axis) is the shift ``(i - (n - 1) // 2) * d``, because
    the same-mode crop treats index ``(n - 1) // 2`` as zero shift. Sample ``i``
    therefore averages the PSF over displacements within half a pixel of that
    shift, measured from ``origin_um = (x, y)``, the position of the calibration
    source (the optical axis, ``(0, 0)``, for plane-wave and on-axis point sources).

    On the same grid with windows that coincide with whole PSF pixels (odd ``n``
    and an on-axis origin, or a source sitting on a pixel) the kernel is the PSF
    shifted by whole pixels, returned exactly. Otherwise the PSF is integrated
    over the windows by area overlap, one axis at a time.
    """
    from fouriax.optics.sensors import _area_bin

    origin_x, origin_y = float(origin_um[0]), float(origin_um[1])
    if psf_grid == conv_grid:
        sx = _kernel_window_offset_px(
            conv_grid.nx, conv_grid.dx_um, origin_x, psf_grid.nx, psf_grid.dx_um
        )
        sy = _kernel_window_offset_px(
            conv_grid.ny, conv_grid.dy_um, origin_y, psf_grid.ny, psf_grid.dy_um
        )
        kx, ky = round(sx), round(sy)
        if abs(sx - kx) < 1e-6 and abs(sy - ky) < 1e-6:
            shifted = jnp.roll(psf, shift=(-ky, -kx), axis=(-2, -1))
            ny, nx = psf.shape[-2:]
            rows = jnp.arange(ny) + ky
            cols = jnp.arange(nx) + kx
            valid = ((rows >= 0) & (rows < ny))[:, None] & ((cols >= 0) & (cols < nx))[None, :]
            return jnp.where(valid, shifted, jnp.zeros_like(shifted))

    def kernel_edges(n: int, d: float, origin: float) -> jax.Array:
        return (jnp.arange(n + 1, dtype=jnp.float32) - (n - 1) // 2 - 0.5) * d + origin

    binned = _area_bin(
        psf,
        psf_grid,
        kernel_edges(conv_grid.ny, conv_grid.dy_um, origin_y),
        kernel_edges(conv_grid.nx, conv_grid.dx_um, origin_x),
    )
    return binned / conv_grid.pixel_area_um2


def _expand_psf_for_intensity(psf: Intensity) -> jnp.ndarray:
    psf.validate()
    arr = jnp.asarray(psf.data)
    if arr.ndim == 2:
        if arr.shape != (psf.grid.ny, psf.grid.nx):
            raise ValueError(
                f"psf shape mismatch: got {arr.shape}, expected {(psf.grid.ny, psf.grid.nx)}"
            )
        return arr[None, :, :]
    if arr.ndim == 3:
        if arr.shape[1:] != (psf.grid.ny, psf.grid.nx):
            raise ValueError(
                "psf shape mismatch: got "
                f"{arr.shape[1:]}, expected {(psf.grid.ny, psf.grid.nx)}"
            )
        if arr.shape[0] not in (1, psf.spectrum.size):
            raise ValueError(
                f"psf wavelength axis mismatch: got {arr.shape[0]}, expected 1 or "
                f"{psf.spectrum.size}"
            )
        return arr
    raise ValueError("psf must have shape (ny, nx) or (num_wavelengths, ny, nx)")


def _resolve_convolution_mode(
    mode: Literal["psf", "otf", "auto"],
    *,
    ny: int,
    nx: int,
) -> Literal["psf", "otf"]:
    if mode not in ("psf", "otf", "auto"):
        raise ValueError("convolution mode must be one of: psf, otf, auto")
    if mode == "auto":
        return "otf" if (nx * ny) >= 4096 else "psf"
    return mode


def _kernel_stack(
    psf: jax.Array,
    *,
    num_wavelengths: int,
) -> jax.Array:
    return jnp.stack(
        [psf[0] if psf.shape[0] == 1 else psf[i] for i in range(num_wavelengths)],
        axis=0,
    )


def _make_convolution_apply(
    kernel_stack: jax.Array,
    *,
    mode: Literal["psf", "otf", "auto"],
    tensor_shape: tuple[int, int, int],
) -> Callable[..., jax.Array]:
    """Prepare one convolution implementation for forward and adjoint use."""
    num_wavelengths, ny, nx = tensor_shape
    resolved_mode = _resolve_convolution_mode(mode, ny=ny, nx=nx)

    if resolved_mode == "otf":
        full_shape = (2 * ny - 1, 2 * nx - 1)
        forward_cache = jax.vmap(
            lambda kernel: jnp.fft.fftn(kernel, s=full_shape, axes=(-2, -1))
        )(kernel_stack)
        adjoint_shape = (3 * ny - 2, 3 * nx - 2)
        adjoint_cache = jax.vmap(
            lambda kernel: jnp.fft.fftn(
                jnp.conj(kernel[::-1, ::-1]),
                s=adjoint_shape,
                axes=(-2, -1),
            )
        )(kernel_stack)
    else:
        forward_cache = kernel_stack
        adjoint_cache = kernel_stack

    def apply(x: jax.Array, *, adjoint: bool = False) -> jax.Array:
        batch_shape = x.shape[:-3]
        flat_batch = math.prod(batch_shape) if batch_shape else 1
        flat_x = x.reshape((flat_batch, num_wavelengths, ny, nx))
        cache = adjoint_cache if adjoint else forward_cache
        if resolved_mode == "otf":
            out = jax.vmap(
                lambda xi, otf: (
                    fftconvolve_same_adjoint_with_otf(
                        xi, otf, kernel_shape=(ny, nx)
                    )
                    if adjoint
                    else fftconvolve_same_with_otf(xi, otf, kernel_shape=(ny, nx))
                ),
                in_axes=(1, 0),
                out_axes=1,
            )(flat_x, cache)
        else:
            out = jax.vmap(
                lambda xi, kernel: (
                    fftconvolve_same_adjoint(xi, kernel, kernel_shape=(ny, nx))
                    if adjoint
                    else fftconvolve(xi, kernel, mode="same", axes=(-2, -1))
                ),
                in_axes=(1, 0),
                out_axes=1,
            )(flat_x, cache)
        return cast(jax.Array, out.reshape((*batch_shape, num_wavelengths, ny, nx)))

    return apply


def _centered_delta_field(field: Field) -> Field:
    data = jnp.zeros_like(field.data)
    cy = field.grid.ny // 2
    cx = field.grid.nx // 2
    data = data.at[..., cy, cx].set(1.0 + 0.0j)
    return Field(
        data=data,
        grid=field.grid,
        spectrum=field.spectrum,
        polarization_mode=field.polarization_mode,
        domain="spatial",
        kx_pixel_size_cyc_per_um=field.kx_pixel_size_cyc_per_um,
        ky_pixel_size_cyc_per_um=field.ky_pixel_size_cyc_per_um,
    )


def _point_source_field(
    field: Field,
    *,
    distance_um: float,
    source_x_um: float = 0.0,
    source_y_um: float = 0.0,
) -> Field:
    if distance_um <= 0:
        raise ValueError("distance_um must be strictly positive")

    x, y = field.grid.spatial_grid()
    r = jnp.sqrt((x - source_x_um) ** 2 + (y - source_y_um) ** 2 + distance_um**2)
    waves = []
    for wavelength_um in field.spectrum.wavelengths_um:
        k_um_inv = (2.0 * jnp.pi) / jnp.asarray(wavelength_um, dtype=field.data.real.dtype)
        waves.append(jnp.exp(1j * k_um_inv * r) / jnp.maximum(r, 1e-12))
    data = jnp.stack(waves, axis=0).astype(field.data.dtype)
    return Field(
        data=data,
        grid=field.grid,
        spectrum=field.spectrum,
        polarization_mode=field.polarization_mode,
        domain="spatial",
        kx_pixel_size_cyc_per_um=field.kx_pixel_size_cyc_per_um,
        ky_pixel_size_cyc_per_um=field.ky_pixel_size_cyc_per_um,
    )


@dataclass(frozen=True)
class PSFImager:
    """Shift-invariant imager based on physical-power PSFs."""

    optical_layer: OpticalLayer
    propagator: OpticalLayer
    input_distance_um: float | None = None
    output_distance_um: float | None = None
    calibration_source: Literal["impulse", "plane_wave_focus", "point_source"] = "impulse"
    mode: Literal["psf", "otf", "auto"] = "auto"

    def validate_for(self, intensity: Intensity) -> None:
        """Validate an intensity input for this imager."""
        intensity.validate()

    @classmethod
    def for_far_field(
        cls,
        *,
        optical_layer: OpticalLayer,
        propagator: OpticalLayer,
        output_distance_um: float,
        mode: Literal["psf", "otf", "auto"] = "auto",
    ) -> "PSFImager":
        return cls(
            optical_layer=optical_layer,
            propagator=propagator,
            output_distance_um=output_distance_um,
            calibration_source="plane_wave_focus",
            mode=mode,
        )

    @classmethod
    def for_finite_distance(
        cls,
        *,
        optical_layer: OpticalLayer,
        propagator: OpticalLayer,
        input_distance_um: float,
        output_distance_um: float,
        mode: Literal["psf", "otf", "auto"] = "auto",
    ) -> "PSFImager":
        return cls(
            optical_layer=optical_layer,
            propagator=propagator,
            input_distance_um=input_distance_um,
            output_distance_um=output_distance_um,
            calibration_source="point_source",
            mode=mode,
        )

    def build_psf(self, field: Field) -> Intensity:
        _require_domain(field, expected="spatial", layer_name="PSFImager")
        if field.is_jones:
            raise ValueError("PSFImager currently supports scalar fields only")
        spatial_field = field
        spatial_field.validate()
        if self.output_distance_um is None or self.output_distance_um <= 0:
            raise ValueError("output_distance_um must be strictly positive")
        if self.calibration_source not in ("impulse", "plane_wave_focus", "point_source"):
            raise ValueError(
                "calibration_source must be one of: impulse, plane_wave_focus, point_source"
            )

        calibration_field = Field.zeros(
            grid=spatial_field.grid,
            spectrum=spatial_field.spectrum,
            dtype=spatial_field.data.dtype,
        )
        if self.calibration_source == "impulse":
            source = _centered_delta_field(calibration_field)
        elif self.calibration_source == "plane_wave_focus":
            source = Field.plane_wave(
                grid=spatial_field.grid,
                spectrum=spatial_field.spectrum,
                dtype=spatial_field.data.dtype,
            )
        else:
            if self.input_distance_um is None:
                raise ValueError(
                    "input_distance_um must be set when calibration_source='point_source'"
                )
            source = _point_source_field(
                calibration_field,
                distance_um=self.input_distance_um,
            )

        coherent = self.optical_layer.forward(source)
        configured_distance = getattr(self.propagator, "distance_um", None)
        if configured_distance is not None:
            if float(configured_distance) != float(self.output_distance_um):
                raise ValueError(
                    "PSFImager output_distance_um must match the fixed "
                    "propagator distance_um"
                )
            propagator = self.propagator
        else:
            propagator = replace(self.propagator, distance_um=self.output_distance_um)  # type: ignore[type-var]
        response = propagator.forward(coherent)
        _require_domain(response, expected="spatial", layer_name="PSFImager")
        psf = response.to_intensity()

        source_power = source.power()
        normalized_data = psf.data / jnp.maximum(
            source_power[:, None, None],
            jnp.asarray(1e-12, dtype=psf.data.dtype),
        )
        psf = Intensity(
            data=normalized_data,
            grid=psf.grid,
            spectrum=psf.spectrum,
        )
        psf.validate()
        return psf

    def calibration_origin_um(self, grid: Grid) -> tuple[float, float]:
        """Position ``(x, y)`` of the calibration source on ``grid``, in micrometers.

        Convolution kernels measure displacements from this point. It is the
        optical axis for plane-wave and point sources, and the pixel holding the
        impulse (index ``n // 2``, half a pixel off axis on even grids) for
        ``calibration_source="impulse"``.
        """
        if self.calibration_source != "impulse":
            return (0.0, 0.0)
        return (
            (grid.nx // 2 - (grid.nx - 1) / 2.0) * grid.dx_um,
            (grid.ny // 2 - (grid.ny - 1) / 2.0) * grid.dy_um,
        )

    def convolution_kernel(self, psf: Intensity, conv_grid: Grid, source_grid: Grid) -> Intensity:
        """Bin a PSF from :meth:`build_psf` into the same-mode kernel on ``conv_grid``.

        ``source_grid`` is the grid the calibration source was built on (it fixes
        the impulse position). The PSF may live on a different grid, e.g. the
        propagation grid when the propagator uses ``output_grid="propagation"``.
        """
        return Intensity(
            data=_bin_psf_to_convolution_kernel(
                psf.data, psf.grid, conv_grid, origin_um=self.calibration_origin_um(source_grid)
            ).astype(psf.data.dtype),
            grid=conv_grid,
            spectrum=psf.spectrum,
        )

    def forward(self, intensity: Intensity) -> Intensity:
        self.validate_for(intensity)
        template = Field.zeros(
            grid=intensity.grid,
            spectrum=intensity.spectrum,
            dtype=jnp.result_type(intensity.data.dtype, 1j),
        )
        psf = _expand_psf_for_intensity(
            self.convolution_kernel(self.build_psf(template), intensity.grid, intensity.grid)
        )
        image = self._apply_conv(
            intensity.data,
            psf,
            mode=self.mode,
            adjoint=False,
            conv_grid=intensity.grid,
            pixel_area_um2=intensity.grid.pixel_area_um2,
        ).astype(intensity.data.dtype)
        image_out = Intensity(
            data=image,
            grid=intensity.grid,
            spectrum=intensity.spectrum,
        )
        image_out.validate()
        return image_out

    @staticmethod
    def _apply_conv(
        x: jax.Array,
        psf: jax.Array,
        *,
        mode: Literal["psf", "otf", "auto"] = "auto",
        adjoint: bool = False,
        conv_grid: Grid | None = None,
        pixel_area_um2: float | None = None,
    ) -> jax.Array:
        if x.ndim < 3:
            raise ValueError(
                "PSF convolution input must have shape (*batch, num_wavelengths, ny, nx)"
            )
        if psf.ndim != 3:
            raise ValueError("psf must have shape (1|num_wavelengths, ny, nx)")

        num_wavelengths, ny, nx = x.shape[-3:]
        if conv_grid is not None and (conv_grid.ny, conv_grid.nx) != (ny, nx):
            raise ValueError(
                "conv_grid shape mismatch: got "
                f"{(conv_grid.ny, conv_grid.nx)}, expected {(ny, nx)}"
            )
        if psf.shape[-2:] != (ny, nx):
            raise ValueError(
                f"psf spatial shape mismatch: got {psf.shape[-2:]}, expected {(ny, nx)}"
            )
        if psf.shape[0] not in (1, num_wavelengths):
            raise ValueError(
                f"psf wavelength axis mismatch: got {psf.shape[0]}, expected 1 or {num_wavelengths}"
            )
        apply = _make_convolution_apply(
            _kernel_stack(psf, num_wavelengths=num_wavelengths),
            mode=mode,
            tensor_shape=(num_wavelengths, ny, nx),
        )
        output = apply(x, adjoint=adjoint)
        if pixel_area_um2 is not None:
            output = output * pixel_area_um2
        return output

    def linear_operator(
        self,
        template: Intensity,
        *,
        cache: Literal["psf", "otf", "auto"] = "auto",
        flatten: bool = False,
        conv_grid: Grid | None = None,
    ) -> LinearOperator:
        self.validate_for(template)
        if template.data.ndim != 3:
            raise ValueError(
                "linear_operator currently requires an unbatched template intensity with shape "
                "(num_wavelengths, ny, nx)"
            )
        template_field = Field.zeros(
            grid=template.grid,
            spectrum=template.spectrum,
            dtype=jnp.result_type(template.data.dtype, 1j),
        )
        psf = self.build_psf(template_field)
        psf = self.convolution_kernel(
            psf, template.grid if conv_grid is None else conv_grid, template.grid
        )
        psf = Intensity(
            data=psf.data.astype(template.data.dtype), grid=psf.grid, spectrum=psf.spectrum
        )
        psf_array = _expand_psf_for_intensity(psf)
        return self.linear_operator_from_psf(
            psf_array,
            num_wavelengths=template.spectrum.size,
            cache=cache,
            flatten=flatten,
            pixel_area_um2=psf.grid.pixel_area_um2,
        )

    @staticmethod
    def linear_operator_from_psf(
        psf: Intensity | jax.Array,
        *,
        num_wavelengths: int | None = None,
        cache: Literal["psf", "otf", "auto"] = "auto",
        flatten: bool = False,
        pixel_area_um2: float | None = None,
    ) -> LinearOperator:
        """Build a matrix-free PSF convolution operator without an optical model.

        ``psf`` may be an :class:`Intensity` or an array with shape
        ``(ny, nx)`` or ``(1|num_wavelengths, ny, nx)``. A single-wavelength
        PSF can be broadcast across ``num_wavelengths``. The forward map uses
        the same full-linear-convolution-then-centered-crop convention as
        :meth:`forward`, and ``rmatvec`` is its exact Hermitian adjoint.
        """
        if isinstance(psf, Intensity):
            psf.validate()
            psf_array = _expand_psf_for_intensity(psf)
            inferred_num_wavelengths = psf.spectrum.size
            if pixel_area_um2 is None:
                pixel_area_um2 = psf.grid.pixel_area_um2
        else:
            psf_array = jnp.asarray(psf)
            if psf_array.ndim == 2:
                psf_array = psf_array[None, :, :]
            elif psf_array.ndim != 3:
                raise ValueError("psf must have shape (ny, nx) or (1|num_wavelengths, ny, nx)")
            inferred_num_wavelengths = psf_array.shape[0]
            if pixel_area_um2 is None:
                raise ValueError(
                    "pixel_area_um2 is required when psf is provided as an array"
                )

        if num_wavelengths is None:
            num_wavelengths = inferred_num_wavelengths
        if num_wavelengths < 1:
            raise ValueError("num_wavelengths must be strictly positive")
        if psf_array.shape[0] not in (1, num_wavelengths):
            raise ValueError(
                f"psf wavelength axis mismatch: got {psf_array.shape[0]}, expected 1 or "
                f"{num_wavelengths}"
            )

        ny, nx = psf_array.shape[-2:]
        tensor_shape: tuple[int, int, int] = (num_wavelengths, ny, nx)
        kernel_stack = _kernel_stack(psf_array, num_wavelengths=num_wavelengths)
        apply = _make_convolution_apply(
            kernel_stack,
            mode=cache,
            tensor_shape=tensor_shape,
        )

        in_shape: tuple[int, ...]
        out_shape: tuple[int, ...]
        if flatten:
            in_shape = (math.prod(tensor_shape),)
            out_shape = in_shape

            def matvec_fn(x: jax.Array) -> jax.Array:
                x_tensor = x.reshape(tensor_shape)
                out = apply(x_tensor)
                if pixel_area_um2 is not None:
                    out = out * pixel_area_um2
                return out.reshape(out_shape)

            def rmatvec_fn(y: jax.Array) -> jax.Array:
                y_tensor = y.reshape(tensor_shape)
                out = apply(y_tensor, adjoint=True)
                if pixel_area_um2 is not None:
                    out = out * pixel_area_um2
                return out.reshape(in_shape)
        else:
            in_shape = tensor_shape
            out_shape = tensor_shape

            def matvec_fn(x: jax.Array) -> jax.Array:
                out = apply(x)
                return out * pixel_area_um2 if pixel_area_um2 is not None else out

            def rmatvec_fn(y: jax.Array) -> jax.Array:
                out = apply(y, adjoint=True)
                return out * pixel_area_um2 if pixel_area_um2 is not None else out

        return LinearOperator(
            in_shape=in_shape,
            out_shape=out_shape,
            in_dtype=psf_array.dtype,
            out_dtype=psf_array.dtype,
            matvec_fn=matvec_fn,
            rmatvec_fn=rmatvec_fn,
        )

__all__ = ["PSFImager"]
