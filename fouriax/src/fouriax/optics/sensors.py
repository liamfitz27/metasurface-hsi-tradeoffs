from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp

from fouriax.linop import LinearOperator
from fouriax.optics.field import Field, Intensity
from fouriax.optics.grid import Grid
from fouriax.optics.layers import AmplitudeMask


def _pixel_edges(grid: Grid, *, axis: Literal["x", "y"]) -> jnp.ndarray:
    n = grid.nx if axis == "x" else grid.ny
    d = grid.dx_um if axis == "x" else grid.dy_um
    return (jnp.arange(n + 1, dtype=jnp.float32) - (n / 2.0)) * d


def _overlap_fraction_matrix(src_edges: jnp.ndarray, dst_edges: jnp.ndarray) -> jnp.ndarray:
    src_left = src_edges[:-1][None, :]
    src_right = src_edges[1:][None, :]
    dst_left = dst_edges[:-1][:, None]
    dst_right = dst_edges[1:][:, None]
    overlap = jnp.maximum(
        0.0,
        jnp.minimum(dst_right, src_right) - jnp.maximum(dst_left, src_left),
    )
    src_width = jnp.maximum(src_right - src_left, 1e-12)
    return overlap / src_width


def _area_bin(
    data: jnp.ndarray,
    src_grid: Grid,
    dst_edges_y: jnp.ndarray,
    dst_edges_x: jnp.ndarray,
) -> jnp.ndarray:
    """Integrate pixel values over target windows by area overlap.

    Returns ``sum_yx data[..., y, x] * A_y[a, y] * A_x[b, x]``, where ``A`` are the
    overlap lengths (um) between source pixels and the target windows given by
    their edges. The two axes are contracted one after the other, so memory is
    O(target x source) per axis rather than the 4-D overlap tensor.
    """
    overlap_x = _overlap_fraction_matrix(_pixel_edges(src_grid, axis="x"), dst_edges_x)
    overlap_y = _overlap_fraction_matrix(_pixel_edges(src_grid, axis="y"), dst_edges_y)
    overlap_x = overlap_x * src_grid.dx_um
    overlap_y = overlap_y * src_grid.dy_um
    return jnp.einsum("ay,...yx,bx->...ab", overlap_y, data, overlap_x)


def _validate_unit_gain(values: jnp.ndarray, *, name: str) -> None:
    if isinstance(values, jax.core.Tracer):
        return
    if not bool(jnp.all(jnp.isfinite(values))) or not bool(jnp.all(jnp.abs(values) <= 1.0)):
        raise ValueError(f"{name} must contain finite values with magnitude at most 1")


def _validate_nonnegative_qe(values: jnp.ndarray) -> None:
    if isinstance(values, jax.core.Tracer):
        return
    if not bool(jnp.all(values >= 0.0)):
        raise ValueError("qe_curve must contain nonnegative values")


@dataclass(frozen=True)
class DetectorArray:
    """Deterministic grid-based detector readout.

    Integrates field intensity onto a ``detector_grid`` using spatial overlap
    areas, returning detector-pixel power. Supports per-wavelength
    quantum-efficiency curves and an optional amplitude filter. Quantum
    efficiency is finite, nonnegative, and at most one; filter amplitudes must
    have magnitude at most one.

    Output shape is ``(*batch, [num_wavelengths,] [2,] det_ny, det_nx)``
    depending on ``sum_wavelengths`` and ``channel_resolved``.

    Args:
        detector_grid: Detector pixel grid (typically coarser than the
            field grid).
        qe_curve: Quantum efficiency — scalar, 1-D array of shape
            ``(num_wavelengths,)``, or ``None``. Values must be finite,
            nonnegative, and at most one.
        spectral_bandwidths_um: Optional wavelength-bin widths. Set this when
            input values are spectral densities; omit it when each channel is
            already band-integrated.
        filter_mask: Optional ``AmplitudeMask`` applied to the intensity
            before integration.
        sum_wavelengths: Sum over the wavelength axis.
        channel_resolved: Preserve per-polarisation channel intensities.
    """

    detector_grid: Grid
    qe_curve: jnp.ndarray | float | None = 1.0
    spectral_bandwidths_um: jnp.ndarray | float | None = None
    filter_mask: AmplitudeMask | None = None
    sum_wavelengths: bool = True
    channel_resolved: bool = False

    def read(self, field: Field | Intensity) -> jnp.ndarray:
        """Return the deterministic detector-array readout.

        Args:
            field: Input field or intensity. Field input is converted to spatial
                intensity before integration.

        Returns:
            Detector-pixel power with shape ``(*batch, det_ny, det_nx)``,
            ``(*batch, num_wavelengths, det_ny, det_nx)``,
            ``(*batch, 2, det_ny, det_nx)``, or
            ``(*batch, num_wavelengths, 2, det_ny, det_nx)`` depending on
            ``sum_wavelengths`` and ``channel_resolved``.
        """
        field.validate()
        if isinstance(field, Field):
            field_spatial = field.to_spatial()
            channel_resolved = self.channel_resolved and field_spatial.is_jones
            if channel_resolved:
                intensity = field_spatial.component_intensity()
            else:
                intensity = field_spatial.to_intensity().data
            grid = field_spatial.grid
            spectrum_size = field_spatial.spectrum.size
            dtype = field_spatial.data.real.dtype
        else:
            channel_resolved = False
            intensity = field.data
            grid = field.grid
            spectrum_size = field.spectrum.size
            dtype = field.data.dtype

        return self._apply_readout(
            intensity,
            field_grid=grid,
            spectrum_size=spectrum_size,
            dtype=dtype,
            channel_resolved=channel_resolved,
        )

    def _apply_readout(
        self,
        intensity: jnp.ndarray,
        *,
        field_grid: Grid,
        spectrum_size: int,
        dtype: jnp.dtype,
        channel_resolved: bool,
    ) -> jnp.ndarray:
        """Apply deterministic detector readout to intensity data."""
        intensity_det = self._integrate_intensity(intensity, field_grid)
        weight = self._detector_intensity_weight(
            spectrum_size=spectrum_size,
            dtype=dtype,
            detector_grid=self.detector_grid,
        )
        if channel_resolved:
            intensity_det = intensity_det * weight[:, None, :, :]
        else:
            intensity_det = intensity_det * weight

        spectral_weights = self._spectral_weights(spectrum_size=spectrum_size, dtype=dtype)
        if channel_resolved:
            intensity_det = intensity_det * spectral_weights[:, None, None, None]
            return (
                jnp.sum(intensity_det, axis=-4)
                if self.sum_wavelengths
                else intensity_det
            )
        intensity_det = intensity_det * spectral_weights[:, None, None]
        return jnp.sum(intensity_det, axis=-3) if self.sum_wavelengths else intensity_det

    def linear_operator(
        self,
        template: Intensity,
        *,
        flatten: bool = False,
    ) -> LinearOperator:
        """Return the deterministic intensity-readout operator for this detector.

        The operator corresponds to :meth:`read` on ``Intensity`` input.
        """
        template.validate()
        if template.data.ndim != 3:
            raise ValueError(
                "linear_operator currently requires an unbatched template intensity with shape "
                "(num_wavelengths, ny, nx)"
            )

        in_tensor_shape: tuple[int, int, int] = (
            template.spectrum.size,
            template.grid.ny,
            template.grid.nx,
        )
        out_tensor_shape: tuple[int, ...]
        if self.sum_wavelengths:
            out_tensor_shape = (self.detector_grid.ny, self.detector_grid.nx)
        else:
            out_tensor_shape = (
                template.spectrum.size,
                self.detector_grid.ny,
                self.detector_grid.nx,
            )

        def _forward_tensor(x: jax.Array) -> jax.Array:
            return self._apply_readout(
                x,
                field_grid=template.grid,
                spectrum_size=template.spectrum.size,
                dtype=template.data.dtype,
                channel_resolved=False,
            )

        in_shape: tuple[int, ...]
        out_shape: tuple[int, ...]
        if flatten:
            in_shape = (math.prod(in_tensor_shape),)
            out_shape = (math.prod(out_tensor_shape),)

            def matvec_fn(x: jax.Array) -> jax.Array:
                return _forward_tensor(x.reshape(in_tensor_shape)).reshape(out_shape)

            def rmatvec_fn(y: jax.Array) -> jax.Array:
                (out,) = jax.linear_transpose(
                    _forward_tensor,
                    jnp.zeros(in_tensor_shape, dtype=template.data.dtype),
                )(y.reshape(out_tensor_shape))
                return jnp.asarray(out, dtype=template.data.dtype).reshape(in_shape)
        else:
            in_shape = in_tensor_shape
            out_shape = out_tensor_shape

            def matvec_fn(x: jax.Array) -> jax.Array:
                return _forward_tensor(x)

            def rmatvec_fn(y: jax.Array) -> jax.Array:
                (out,) = jax.linear_transpose(
                    _forward_tensor,
                    jnp.zeros(in_tensor_shape, dtype=template.data.dtype),
                )(y)
                return jnp.asarray(out, dtype=template.data.dtype)

        return LinearOperator(
            in_shape=in_shape,
            out_shape=out_shape,
            in_dtype=template.data.dtype,
            out_dtype=template.data.dtype,
            matvec_fn=matvec_fn,
            rmatvec_fn=rmatvec_fn,
        )

    def _integrate_intensity(self, intensity: jnp.ndarray, field_grid: Grid) -> jnp.ndarray:
        return _area_bin(
            intensity,
            field_grid,
            _pixel_edges(self.detector_grid, axis="y"),
            _pixel_edges(self.detector_grid, axis="x"),
        )

    def _detector_intensity_weight(
        self,
        *,
        spectrum_size: int,
        dtype: jnp.dtype,
        detector_grid: Grid,
    ) -> jnp.ndarray:
        qe = self._qe_intensity_map(
            spectrum_size=spectrum_size,
            dtype=dtype,
            detector_grid=detector_grid,
        )
        if self.filter_mask is None:
            return qe

        self._validate_filter_mask(detector_grid)
        amp = jnp.asarray(self.filter_mask.amplitude_map, dtype=dtype)
        _validate_unit_gain(amp, name="filter_mask amplitude")
        if amp.ndim == 2:
            filt = (amp * amp)[None, :, :]
        else:
            if amp.shape[0] not in (1, spectrum_size):
                raise ValueError(
                    "filter_mask wavelength axis mismatch: "
                    f"got {amp.shape[0]}, expected 1 or {spectrum_size}"
                )
            filt = amp * amp
            if filt.shape[0] == 1:
                filt = jnp.broadcast_to(filt, qe.shape)
        return qe * filt

    def _spectral_weights(self, *, spectrum_size: int, dtype: jnp.dtype) -> jnp.ndarray:
        if self.spectral_bandwidths_um is None:
            return jnp.ones((spectrum_size,), dtype=dtype)
        bandwidths = jnp.asarray(self.spectral_bandwidths_um, dtype=dtype)
        if bandwidths.ndim == 0:
            bandwidths = jnp.broadcast_to(bandwidths, (spectrum_size,))
        elif bandwidths.ndim == 1 and bandwidths.shape[0] == 1:
            bandwidths = jnp.broadcast_to(bandwidths, (spectrum_size,))
        elif bandwidths.ndim != 1 or bandwidths.shape[0] != spectrum_size:
            raise ValueError(
                "spectral_bandwidths_um must be scalar or shape (num_wavelengths,)"
            )
        if not isinstance(bandwidths, jax.core.Tracer) and not bool(jnp.all(bandwidths > 0)):
            raise ValueError("spectral_bandwidths_um must contain strictly positive values")
        return bandwidths

    def _qe_intensity_map(
        self,
        *,
        spectrum_size: int,
        dtype: jnp.dtype,
        detector_grid: Grid,
    ) -> jnp.ndarray:
        num_wavelengths = spectrum_size
        ny, nx = detector_grid.ny, detector_grid.nx
        if self.qe_curve is None:
            qe_vec = jnp.ones((num_wavelengths,), dtype=dtype)
        else:
            qe = jnp.asarray(self.qe_curve, dtype=dtype)
            _validate_unit_gain(qe, name="qe_curve")
            _validate_nonnegative_qe(qe)
            if qe.ndim == 0:
                qe_vec = jnp.ones((num_wavelengths,), dtype=dtype) * qe
            else:
                if qe.ndim != 1:
                    raise ValueError("qe_curve must be scalar or shape (num_wavelengths,)")
                if qe.shape[0] not in (1, num_wavelengths):
                    raise ValueError(
                        "qe_curve length mismatch: "
                        f"got {qe.shape[0]}, expected 1 or {num_wavelengths}"
                    )
                qe_vec = (
                    qe
                    if qe.shape[0] == num_wavelengths
                    else jnp.ones((num_wavelengths,), dtype=dtype) * qe[0]
                )
        return qe_vec[:, None, None] * jnp.ones((num_wavelengths, ny, nx), dtype=dtype)

    def _validate_filter_mask(self, detector_grid: Grid) -> None:
        if self.filter_mask is None:
            return

        amp = jnp.asarray(self.filter_mask.amplitude_map)
        expected_shape = (detector_grid.ny, detector_grid.nx)
        if amp.ndim == 2 and amp.shape == expected_shape:
            return
        if amp.ndim == 3 and amp.shape[1:] == expected_shape:
            return
        raise ValueError(
            "filter_mask must be defined on detector_grid with shape "
            "(ny, nx) or (num_wavelengths|1, ny, nx)"
        )
