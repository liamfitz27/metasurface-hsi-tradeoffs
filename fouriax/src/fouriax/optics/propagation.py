from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from functools import lru_cache, partial
from typing import Literal, cast

import jax
import jax.numpy as jnp
from jax.numpy.fft import fftn
from jax.scipy import ndimage as jndimage

from fouriax.fft import fftconvolve_same_with_otf
from fouriax.optics.field import Field
from fouriax.optics.grid import Grid, Spectrum
from fouriax.optics.interfaces import OpticalLayer


def build_na_mask(
    grid: Grid,
    *,
    wavelength_um: float,
    na_limit: float,
    refractive_index: float = 1.0,
) -> jnp.ndarray:
    """Build a hard NA cutoff mask in spatial-frequency coordinates.

    The cutoff in cycles/um is ``min(na_limit, refractive_index) / wavelength_um``.
    """
    if wavelength_um <= 0:
        raise ValueError("wavelength_um must be strictly positive")
    if na_limit <= 0:
        raise ValueError("na_limit must be strictly positive")
    if refractive_index <= 0:
        raise ValueError("refractive_index must be strictly positive")

    fx, fy = grid.frequency_grid()
    f_r = jnp.sqrt(fx * fx + fy * fy)
    f_cut = min(float(na_limit), float(refractive_index)) / float(wavelength_um)
    return (f_r <= f_cut).astype(jnp.float32)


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


def _next_power_of_two(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


InputSampling = Literal["cell", "bilinear"]
OutputGrid = Literal["input", "propagation"]
_INPUT_SAMPLINGS = ("cell", "bilinear")
_OUTPUT_GRIDS = ("input", "propagation")


def _validate_sampling_options(
    input_sampling: str,
    output_grid: str,
    samples_per_cell: int | None,
) -> None:
    if input_sampling not in _INPUT_SAMPLINGS:
        raise ValueError("input_sampling must be one of: cell, bilinear")
    if output_grid not in _OUTPUT_GRIDS:
        raise ValueError("output_grid must be one of: input, propagation")
    if samples_per_cell is not None and (
        isinstance(samples_per_cell, bool)
        or int(samples_per_cell) != samples_per_cell
        or samples_per_cell < 1
    ):
        raise ValueError("samples_per_cell must be a positive integer")


def _next_fast_size_with_parity(n: int, parity: int) -> int:
    """Smallest FFT-friendly size >= n with the given parity.

    Even sizes are powers of two (the planner's historical choice); odd sizes
    are products of 3, 5 and 7, which FFT backends handle efficiently.
    """
    if parity == 0:
        return _next_power_of_two(max(n, 2))
    candidate = max(n, 1)
    while True:
        if candidate % 2 == 1:
            m = candidate
            for f in (3, 5, 7):
                while m % f == 0:
                    m //= f
            if m == 1:
                return candidate
        candidate += 1


def critical_distance_um(grid: Grid, spectrum: Spectrum) -> float:
    """Compute the critical propagation distance separating the ASM and RS regimes.

    The boundary is estimated as::

        z_crit = N_eff * dx_eff**2 / lambda_min

    where ``N_eff = min(nx, ny)``, ``dx_eff = max(dx_um, dy_um)``, and
    ``lambda_min`` is the shortest wavelength in *spectrum*.  Distances below
    ``z_crit`` favour ASM; distances at or above favour RS.

    Args:
        grid: Spatial sampling grid.
        spectrum: Wavelength set.

    Returns:
        Critical distance in micrometers.
    """
    grid.validate()
    spectrum.validate()
    n_eff = min(grid.nx, grid.ny)
    dx_eff = max(grid.dx_um, grid.dy_um)
    lambda_min_um = float(jnp.min(spectrum.wavelengths_um))
    return float(n_eff * (dx_eff**2) / lambda_min_um)


def select_propagator_method(
    grid: Grid,
    spectrum: Spectrum,
    distance_um: float,
    equality_tolerance: float = 1e-6,
) -> str:
    """Select the recommended propagation method for a given distance.

    Compares *distance_um* against the critical distance (see
    :func:`critical_distance_um`) and returns:

    - ``"asm"`` when ``distance_um < z_crit * (1 - equality_tolerance)``
    - ``"rs"`` otherwise

    Args:
        grid: Spatial sampling grid.
        spectrum: Wavelength set.
        distance_um: Propagation distance in micrometers (must be positive).
        equality_tolerance: Relative tolerance around the boundary.

    Returns:
        ``"asm"`` or ``"rs"``.
    """
    if distance_um <= 0:
        raise ValueError("distance_um must be strictly positive")
    if equality_tolerance < 0:
        raise ValueError("equality_tolerance must be >= 0")
    z_crit = critical_distance_um(grid=grid, spectrum=spectrum)
    if distance_um < z_crit * (1.0 - equality_tolerance):
        return "asm"
    return "rs"


def recommend_nyquist_grid(
    grid: Grid,
    spectrum: Spectrum,
    nyquist_factor: float = 2.0,
    min_padding_factor: float = 2.0,
    *,
    samples_per_cell: int | None = None,
    input_sampling: InputSampling = "cell",
) -> Grid:
    """Build a padded, Nyquist-safe propagation grid.

    The input grid is refined by an integer number of samples per input pixel
    ("cell") and zero-padded to at least ``min_padding_factor`` times its
    extent.

    With ``input_sampling="cell"`` (default) each input pixel is treated as a
    uniform cell. The automatic refinement is then the smallest **odd** integer
    that meets ``nyquist_factor``, so that a propagation-grid sample sits at
    every cell centre, and the padded size has the parity of the refined input
    (a power of two when even, a product of 3, 5 and 7 when odd), so that the
    refined cells sit exactly on the propagation grid. With
    ``input_sampling="bilinear"`` the refinement is the smallest integer that
    meets ``nyquist_factor`` and the size is rounded up to a power of two.

    Args:
        grid: Original spatial sampling grid.
        spectrum: Wavelength set used to determine Nyquist limits.
        nyquist_factor: Sampling density relative to the Nyquist limit.
            A value of 2.0 means two samples per shortest half-wavelength.
            Ignored when ``samples_per_cell`` is given.
        min_padding_factor: Minimum spatial-extent multiplier for
            zero-padding (must be >= 1.0).
        samples_per_cell: Explicit refinement (samples per input pixel along
            each axis). Odd values keep cell centres on the propagation grid.
            A warning is emitted if the result is coarser than the Nyquist
            limit of the shortest wavelength.
        input_sampling: How the propagator will move the input onto the
            grid; see :class:`ASMPropagator`.

    Returns:
        A new ``Grid`` suitable for numerically stable propagation.
    """
    grid.validate()
    spectrum.validate()
    _validate_sampling_options(input_sampling, "input", samples_per_cell)
    if nyquist_factor <= 0:
        raise ValueError("nyquist_factor must be strictly positive")
    if min_padding_factor < 1.0:
        raise ValueError("min_padding_factor must be >= 1.0")

    min_wavelength_um = float(jnp.min(spectrum.wavelengths_um))
    if samples_per_cell is not None:
        upsample_x = upsample_y = int(samples_per_cell)
        nyquist_dx = min_wavelength_um / 2.0
        if grid.dx_um / upsample_x > nyquist_dx or grid.dy_um / upsample_y > nyquist_dx:
            warnings.warn(
                f"samples_per_cell={samples_per_cell} gives a spacing coarser than the "
                f"Nyquist limit {nyquist_dx:.4g} um of the shortest wavelength",
                UserWarning,
                stacklevel=2,
            )
    else:
        nyquist_limited_dx = min_wavelength_um / (2.0 * nyquist_factor)
        upsample_x = max(1, int(math.ceil(grid.dx_um / nyquist_limited_dx)))
        upsample_y = max(1, int(math.ceil(grid.dy_um / nyquist_limited_dx)))
        if input_sampling == "cell":
            upsample_x += 1 - upsample_x % 2
            upsample_y += 1 - upsample_y % 2

    dx_um = grid.dx_um / upsample_x
    dy_um = grid.dy_um / upsample_y

    padded_nx = int(math.ceil(grid.nx * min_padding_factor)) * upsample_x
    padded_ny = int(math.ceil(grid.ny * min_padding_factor)) * upsample_y
    if input_sampling == "cell":
        nx = _next_fast_size_with_parity(padded_nx, (grid.nx * upsample_x) % 2)
        ny = _next_fast_size_with_parity(padded_ny, (grid.ny * upsample_y) % 2)
    else:
        nx = _next_power_of_two(padded_nx)
        ny = _next_power_of_two(padded_ny)
    return Grid.from_extent(nx=nx, ny=ny, dx_um=dx_um, dy_um=dy_um)


def _try_plan_transfer_stack(
    *,
    grid: Grid,
    spectrum: Spectrum,
    distance_um: float,
    refractive_index: float,
    include_evanescent: bool,
    na_limit: float | None = None,
) -> jnp.ndarray | None:
    try:
        return _transfer_stack_for(
            grid=grid,
            spectrum=spectrum,
            distance_um=distance_um,
            refractive_index=refractive_index,
            include_evanescent=include_evanescent,
            na_limit=na_limit,
        )
    except (TypeError, jax.errors.ConcretizationTypeError):
        return None


def _try_plan_rs_transfer_stack(
    *,
    grid: Grid,
    spectrum: Spectrum,
    distance_um: float,
    refractive_index: float,
) -> jnp.ndarray | None:
    try:
        return _rs_transfer_stack_for(
            grid=grid,
            spectrum=spectrum,
            distance_um=distance_um,
            refractive_index=refractive_index,
        )
    except (TypeError, jax.errors.ConcretizationTypeError):
        return None


def _planned_spatial_grid(
    *,
    grid: Grid,
    spectrum: Spectrum,
    use_sampling_planner: bool,
    nyquist_factor: float,
    min_padding_factor: float,
    precomputed_grid: Grid | None,
    samples_per_cell: int | None = None,
    input_sampling: InputSampling = "cell",
) -> Grid | None:
    if precomputed_grid is not None:
        return precomputed_grid
    if not use_sampling_planner:
        return None
    return recommend_nyquist_grid(
        grid=grid,
        spectrum=spectrum,
        nyquist_factor=nyquist_factor,
        min_padding_factor=min_padding_factor,
        samples_per_cell=samples_per_cell,
        input_sampling=input_sampling,
    )


def _warn_for_spatial_method(
    *,
    method: Literal["asm", "rs"],
    grid: Grid,
    spectrum: Spectrum,
    distance_um: float,
    equality_tolerance: float,
    enabled: bool,
    planning: bool = False,
) -> None:
    if not enabled:
        return
    recommended = select_propagator_method(
        grid=grid,
        spectrum=spectrum,
        distance_um=distance_um,
        equality_tolerance=equality_tolerance,
    )
    if recommended == method:
        return
    z_crit = critical_distance_um(grid=grid, spectrum=spectrum)
    action = "Planning will continue with" if planning else "Continuing with"
    warnings.warn(
        f"{method.upper()} selected outside recommended regime "
        f"(distance_um={distance_um:.3f}, z_crit_um={z_crit:.3f}, "
        f"recommended='{recommended}'). {action} "
        f"{method.upper()} as requested.",
        UserWarning,
        stacklevel=2,
    )


def _make_spatial_propagator(
    *,
    method: Literal["asm", "rs"],
    planned_input_grid: Grid,
    spectrum: Spectrum,
    distance_um: float,
    refractive_index: float,
    planned_grid: Grid | None,
    selection_grid: Grid,
    nyquist_factor: float,
    min_padding_factor: float,
    equality_tolerance: float,
    samples_per_cell: int | None,
    input_sampling: InputSampling,
    output_grid: OutputGrid,
) -> "ASMPropagator | RSPropagator":
    if method == "asm":
        transfer_stack = _try_plan_transfer_stack(
            grid=selection_grid,
            spectrum=spectrum,
            distance_um=distance_um,
            refractive_index=refractive_index,
            include_evanescent=True,
        )
        return ASMPropagator(
            distance_um=distance_um,
            use_sampling_planner=False,
            nyquist_factor=nyquist_factor,
            min_padding_factor=min_padding_factor,
            precomputed_grid=planned_grid,
            warn_on_regime_mismatch=False,
            equality_tolerance=equality_tolerance,
            refractive_index=refractive_index,
            precomputed_transfer_stack=transfer_stack,
            planned_input_grid=planned_input_grid,
            planned_wavelengths_um=_wavelength_key(spectrum),
            planned_distance_um=distance_um,
            samples_per_cell=samples_per_cell,
            input_sampling=input_sampling,
            output_grid=output_grid,
        )
    transfer_stack = _try_plan_rs_transfer_stack(
        grid=selection_grid,
        spectrum=spectrum,
        distance_um=distance_um,
        refractive_index=refractive_index,
    )
    return RSPropagator(
        distance_um=distance_um,
        use_sampling_planner=False,
        nyquist_factor=nyquist_factor,
        min_padding_factor=min_padding_factor,
        precomputed_grid=planned_grid,
        warn_on_regime_mismatch=False,
        equality_tolerance=equality_tolerance,
        refractive_index=refractive_index,
        precomputed_transfer_stack=transfer_stack,
        planned_input_grid=planned_input_grid,
        planned_wavelengths_um=_wavelength_key(spectrum),
        planned_distance_um=distance_um,
        samples_per_cell=samples_per_cell,
        input_sampling=input_sampling,
        output_grid=output_grid,
    )


def plan_propagation(
    *,
    mode: Literal["auto", "asm", "rs", "kspace"] = "auto",
    grid: Grid,
    spectrum: Spectrum,
    distance_um: float,
    input_domain: Literal["spatial", "kspace"] = "spatial",
    use_sampling_planner: bool = True,
    nyquist_factor: float = 2.0,
    min_padding_factor: float = 2.0,
    precomputed_grid: Grid | None = None,
    warn_on_regime_mismatch: bool = True,
    equality_tolerance: float = 1e-6,
    refractive_index: float = 1.0,
    na_limit: float | None = None,
    samples_per_cell: int | None = None,
    input_sampling: InputSampling = "cell",
    output_grid: OutputGrid = "input",
) -> "ASMPropagator | RSPropagator | KSpacePropagator":
    """Plan a propagation layer for a given field sampling regime.

    When **mode** is ``"auto"`` the function selects a propagator based on
    the critical-distance heuristic (ASM for short distances, RS for long
    distances). If *input_domain* is ``"kspace"`` the returned layer is
    always a :class:`KSpacePropagator`.

    Explicit modes ``"asm"``, ``"rs"``, or ``"kspace"`` force the
    corresponding propagator and emit a warning (if enabled) when the
    choice falls outside the recommended regime.

    The returned propagator is fixed to the supplied input grid, spectrum, and
    distance. Reuse it for that sampling regime; create a new plan when any of
    those values changes.

    ``samples_per_cell``, ``input_sampling`` and ``output_grid`` configure the
    spatial propagators (see :func:`recommend_nyquist_grid` and
    :class:`ASMPropagator`); they do not apply to k-space propagation.

    All length parameters are in micrometers.
    """
    if distance_um <= 0:
        raise ValueError("distance_um must be strictly positive")
    if mode not in ("auto", "asm", "rs", "kspace"):
        raise ValueError("mode must be one of: auto, asm, rs, kspace")
    _validate_sampling_options(input_sampling, output_grid, samples_per_cell)
    if na_limit is not None and mode != "kspace" and not (
        mode == "auto" and input_domain == "kspace"
    ):
        raise ValueError("na_limit is only supported for k-space propagation planning")

    if mode == "kspace" or (mode == "auto" and input_domain == "kspace"):
        transfer_stack = _try_plan_transfer_stack(
            grid=grid,
            spectrum=spectrum,
            distance_um=distance_um,
            refractive_index=refractive_index,
            include_evanescent=False,
            na_limit=na_limit,
        )
        return KSpacePropagator(
            distance_um=distance_um,
            refractive_index=refractive_index,
            na_limit=na_limit,
            precomputed_transfer_stack=transfer_stack,
            planned_input_grid=grid,
            planned_wavelengths_um=_wavelength_key(spectrum),
            planned_distance_um=distance_um,
        )

    planned_grid = (
        None
        if input_domain == "kspace"
        else _planned_spatial_grid(
            grid=grid,
            spectrum=spectrum,
            use_sampling_planner=use_sampling_planner,
            nyquist_factor=nyquist_factor,
            min_padding_factor=min_padding_factor,
            precomputed_grid=precomputed_grid,
            samples_per_cell=samples_per_cell,
            input_sampling=input_sampling,
        )
    )
    selection_grid = planned_grid or grid

    if mode == "asm":
        _warn_for_spatial_method(
            method="asm",
            grid=selection_grid,
            spectrum=spectrum,
            distance_um=distance_um,
            equality_tolerance=equality_tolerance,
            enabled=warn_on_regime_mismatch and input_domain != "kspace",
            planning=True,
        )
        return _make_spatial_propagator(
            method="asm",
            planned_input_grid=grid,
            spectrum=spectrum,
            distance_um=distance_um,
            refractive_index=refractive_index,
            planned_grid=planned_grid,
            selection_grid=selection_grid,
            nyquist_factor=nyquist_factor,
            min_padding_factor=min_padding_factor,
            equality_tolerance=equality_tolerance,
            samples_per_cell=samples_per_cell,
            input_sampling=input_sampling,
            output_grid=output_grid,
        )

    if mode == "rs":
        _warn_for_spatial_method(
            method="rs",
            grid=selection_grid,
            spectrum=spectrum,
            distance_um=distance_um,
            equality_tolerance=equality_tolerance,
            enabled=warn_on_regime_mismatch and input_domain != "kspace",
            planning=True,
        )
        return _make_spatial_propagator(
            method="rs",
            planned_input_grid=grid,
            spectrum=spectrum,
            distance_um=distance_um,
            refractive_index=refractive_index,
            planned_grid=planned_grid,
            selection_grid=selection_grid,
            nyquist_factor=nyquist_factor,
            min_padding_factor=min_padding_factor,
            equality_tolerance=equality_tolerance,
            samples_per_cell=samples_per_cell,
            input_sampling=input_sampling,
            output_grid=output_grid,
        )

    method = cast(
        Literal["asm", "rs"],
        select_propagator_method(
            grid=selection_grid,
            spectrum=spectrum,
            distance_um=distance_um,
            equality_tolerance=equality_tolerance,
        ),
    )
    return _make_spatial_propagator(
        method=method,
        planned_input_grid=grid,
        spectrum=spectrum,
        distance_um=distance_um,
        refractive_index=refractive_index,
        planned_grid=planned_grid,
        selection_grid=selection_grid,
        nyquist_factor=nyquist_factor,
        min_padding_factor=min_padding_factor,
        equality_tolerance=equality_tolerance,
        samples_per_cell=samples_per_cell,
        input_sampling=input_sampling,
        output_grid=output_grid,
    )


def _wavelength_key(spectrum: Spectrum) -> tuple[float, ...]:
    return tuple(float(wavelength_um) for wavelength_um in spectrum.wavelengths_um)


def _build_transfer_stack(
    *,
    grid: Grid,
    wavelengths_um: jnp.ndarray,
    distance_um: float,
    refractive_index: float,
    include_evanescent: bool,
    na_limit: float | None,
) -> jnp.ndarray:
    fx, fy = grid.frequency_grid()
    wavelengths_um = jnp.asarray(wavelengths_um, dtype=jnp.float32)
    z = jnp.asarray(distance_um, dtype=jnp.float32)
    n = jnp.asarray(refractive_index, dtype=jnp.float32)
    radial_frequency = jnp.sqrt(fx * fx + fy * fy) if na_limit is not None else None
    na_cutoff = (
        jnp.minimum(jnp.asarray(na_limit, dtype=jnp.float32), n)
        if na_limit is not None
        else None
    )

    def transfer_for_wavelength(wavelength_um: jnp.ndarray) -> jnp.ndarray:
        wl = jnp.asarray(wavelength_um, dtype=jnp.float32)
        k = 2.0 * jnp.pi * n / wl
        argument = 1.0 - (wl * fx / n) ** 2 - (wl * fy / n) ** 2
        if include_evanescent:
            kz = k * jnp.sqrt(argument.astype(jnp.complex64))
            transfer = jnp.exp(1j * kz * z).astype(jnp.complex64)
        else:
            propagating = argument >= 0.0
            kz_real = k * jnp.sqrt(jnp.maximum(argument, 0.0))
            transfer = jnp.exp(1j * kz_real * z).astype(jnp.complex64)
            transfer = jnp.where(propagating, transfer, 0.0 + 0.0j)

        if na_limit is None:
            return transfer

        assert radial_frequency is not None
        assert na_cutoff is not None
        f_cut = na_cutoff / wl
        na_mask = (radial_frequency <= f_cut).astype(jnp.float32)
        return transfer * na_mask.astype(jnp.complex64)

    return jax.vmap(transfer_for_wavelength)(wavelengths_um)


@lru_cache(maxsize=128)
def _cached_transfer_stack(
    *,
    nx: int,
    ny: int,
    dx_um: float,
    dy_um: float,
    wavelengths_key: tuple[float, ...],
    distance_um: float,
    refractive_index: float,
    include_evanescent: bool,
    na_limit: float | None,
    backend_name: str,
) -> jnp.ndarray:
    del backend_name

    grid = Grid.from_extent(nx=nx, ny=ny, dx_um=dx_um, dy_um=dy_um)
    return _build_transfer_stack(
        grid=grid,
        wavelengths_um=jnp.asarray(wavelengths_key, dtype=jnp.float32),
        distance_um=distance_um,
        refractive_index=refractive_index,
        include_evanescent=include_evanescent,
        na_limit=na_limit,
    )


def _transfer_stack_for(
    *,
    grid: Grid,
    spectrum: Spectrum,
    distance_um: float,
    refractive_index: float,
    include_evanescent: bool,
    na_limit: float | None,
) -> jnp.ndarray:
    try:
        wavelengths_key = _wavelength_key(spectrum)
        distance_key = float(distance_um)
        refractive_index_key = float(refractive_index)
        na_limit_key = None if na_limit is None else float(na_limit)
    except (TypeError, jax.errors.ConcretizationTypeError):
        return _build_transfer_stack(
            grid=grid,
            wavelengths_um=spectrum.wavelengths_um,
            distance_um=distance_um,
            refractive_index=refractive_index,
            include_evanescent=include_evanescent,
            na_limit=na_limit,
        )

    return _cached_transfer_stack(
        nx=grid.nx,
        ny=grid.ny,
        dx_um=float(grid.dx_um),
        dy_um=float(grid.dy_um),
        wavelengths_key=wavelengths_key,
        distance_um=distance_key,
        refractive_index=refractive_index_key,
        include_evanescent=bool(include_evanescent),
        na_limit=na_limit_key,
        backend_name=jax.default_backend(),
    )


def _convolution_kernel_coordinates(grid: Grid) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Displacement coordinates for a kernel used with a same-mode convolution.

    ``fftconvolve_same_with_otf`` treats kernel index ``(n - 1) // 2`` as zero shift,
    so the kernel must be sampled at whole-sample displacements
    ``(i - (n - 1) // 2) * dx``, including zero. ``grid.spatial_grid()`` is centred
    instead, which for even ``n`` has no sample at zero and shifts the output by half
    a sample.
    """
    x_1d = (jnp.arange(grid.nx) - (grid.nx - 1) // 2) * grid.dx_um
    y_1d = (jnp.arange(grid.ny) - (grid.ny - 1) // 2) * grid.dy_um
    x, y = jnp.meshgrid(x_1d, y_1d, indexing="xy")
    return x, y


def _rs_delta_response_for_grid(
    *,
    grid: Grid,
    wavelength_um: float | jnp.ndarray,
    distance_um: float,
    refractive_index: float,
    convolution_kernel: bool = False,
) -> jnp.ndarray:
    if distance_um <= 0:
        raise ValueError("distance_um must be strictly positive")
    if refractive_index <= 0:
        raise ValueError("refractive_index must be strictly positive")

    x, y = _convolution_kernel_coordinates(grid) if convolution_kernel else grid.spatial_grid()
    z = jnp.asarray(distance_um, dtype=jnp.float32)
    wl = jnp.asarray(wavelength_um, dtype=jnp.float32)
    n = jnp.asarray(refractive_index, dtype=jnp.float32)
    wl_medium = wl / n
    k = 2.0 * jnp.pi / wl_medium

    r = jnp.sqrt(x * x + y * y + z * z)
    # First Rayleigh-Sommerfeld kernel, -2 dG/dz with G = exp(i k r) / (4 pi r):
    #   h = z / (i lambda r^2) * (1 + i / (k r)) * exp(i k r).
    # The (1 + i / (k r)) factor is the near-field term; it tends to 1 for k r >> 1.
    near_field = 1.0 + 1j / (k * r)
    h = (z / (1j * wl_medium * (r * r))) * near_field * jnp.exp(1j * k * r)
    return h.astype(jnp.complex64)


def _build_rs_transfer_stack(
    *,
    grid: Grid,
    wavelengths_um: jnp.ndarray,
    distance_um: float,
    refractive_index: float,
) -> jnp.ndarray:
    full_shape = (2 * grid.ny - 1, 2 * grid.nx - 1)
    area_um2 = grid.dx_um * grid.dy_um
    wavelengths_um = jnp.asarray(wavelengths_um, dtype=jnp.float32)

    def transfer_for_wavelength(wavelength_um: jnp.ndarray) -> jnp.ndarray:
        kernel = _rs_delta_response_for_grid(
            grid=grid,
            wavelength_um=wavelength_um,
            distance_um=distance_um,
            refractive_index=refractive_index,
            convolution_kernel=True,
        )
        return fftn(kernel * area_um2, s=full_shape, axes=(-2, -1)).astype(jnp.complex64)

    return jax.vmap(transfer_for_wavelength)(wavelengths_um)


@lru_cache(maxsize=128)
def _cached_rs_transfer_stack(
    *,
    nx: int,
    ny: int,
    dx_um: float,
    dy_um: float,
    wavelengths_key: tuple[float, ...],
    distance_um: float,
    refractive_index: float,
    backend_name: str,
) -> jnp.ndarray:
    del backend_name

    grid = Grid.from_extent(nx=nx, ny=ny, dx_um=dx_um, dy_um=dy_um)
    return _build_rs_transfer_stack(
        grid=grid,
        wavelengths_um=jnp.asarray(wavelengths_key, dtype=jnp.float32),
        distance_um=distance_um,
        refractive_index=refractive_index,
    )


def _rs_transfer_stack_for(
    *,
    grid: Grid,
    spectrum: Spectrum,
    distance_um: float,
    refractive_index: float,
) -> jnp.ndarray:
    try:
        wavelengths_key = _wavelength_key(spectrum)
        distance_key = float(distance_um)
        refractive_index_key = float(refractive_index)
    except (TypeError, jax.errors.ConcretizationTypeError):
        return _build_rs_transfer_stack(
            grid=grid,
            wavelengths_um=spectrum.wavelengths_um,
            distance_um=distance_um,
            refractive_index=refractive_index,
        )

    return _cached_rs_transfer_stack(
        nx=grid.nx,
        ny=grid.ny,
        dx_um=float(grid.dx_um),
        dy_um=float(grid.dy_um),
        wavelengths_key=wavelengths_key,
        distance_um=distance_key,
        refractive_index=refractive_index_key,
        backend_name=jax.default_backend(),
    )


@partial(jax.jit, static_argnames=("is_jones",))
def _apply_transfer_stack_flat(
    flat_data: jnp.ndarray,
    transfer_stack: jnp.ndarray,
    *,
    is_jones: bool,
) -> jnp.ndarray:
    if is_jones:
        return flat_data * transfer_stack[None, :, None, :, :]
    return flat_data * transfer_stack[None, :, :, :]


@partial(jax.jit, static_argnames=("is_jones",))
def _asm_propagate_flat(
    flat_data: jnp.ndarray,
    transfer_stack: jnp.ndarray,
    *,
    is_jones: bool,
) -> jnp.ndarray:
    kspace_data = jnp.fft.fftn(flat_data, axes=(-2, -1))
    propagated_kspace = _apply_transfer_stack_flat(
        kspace_data,
        transfer_stack,
        is_jones=is_jones,
    )
    return jnp.fft.ifftn(propagated_kspace, axes=(-2, -1))


@partial(jax.jit, static_argnames=("is_jones", "kernel_shape"))
def _rs_propagate_flat(
    flat_data: jnp.ndarray,
    transfer_stack: jnp.ndarray,
    *,
    is_jones: bool,
    kernel_shape: tuple[int, int],
) -> jnp.ndarray:
    """Convolve each wavelength of `flat_data` with its OTF, one wavelength at a time.

    The wavelengths go through `lax.map` rather than a Python loop over slices: the
    gradient of a slice is a zero-padded copy of the whole stack, so the unrolled loop
    kept one full-stack copy per wavelength alive in the backward pass (94 copies,
    69 GiB, for a 94-band 1024² RS model); `lax.map` stacks the per-band gradients.
    Each band is checkpointed: the backward pass recomputes its padded FFT instead
    of storing one per band (5.5 → 2.6 GiB per training step in that model).
    """
    n_wavelengths = flat_data.shape[1]

    def propagate_one(args: tuple[jnp.ndarray, jnp.ndarray]) -> jnp.ndarray:
        wl_input, otf = args
        if is_jones:
            batch, channels, ny, nx = wl_input.shape
            jones_output: jnp.ndarray = fftconvolve_same_with_otf(
                wl_input.reshape((batch * channels, ny, nx)),
                otf,
                kernel_shape=kernel_shape,
                axes=(-2, -1),
            )
            return jones_output.reshape((batch, channels, ny, nx))
        wl_output: jnp.ndarray = fftconvolve_same_with_otf(
            wl_input,
            otf,
            kernel_shape=kernel_shape,
            axes=(-2, -1),
        )
        return wl_output

    outputs = jax.lax.map(
        jax.checkpoint(propagate_one),
        (jnp.moveaxis(flat_data, 1, 0), transfer_stack[:n_wavelengths]),
    )
    return jnp.moveaxis(outputs, 0, 1)


def _resample_2d_to_grid(
    data_2d: jnp.ndarray,
    src_grid: Grid,
    dst_grid: Grid,
) -> jnp.ndarray:
    """
    Resample a 2D complex field from src_grid coordinates to dst_grid coordinates.

    Uses bilinear interpolation on real/imag components independently.
    Out-of-bounds points are zero-filled.
    """
    x_dst, y_dst = dst_grid.spatial_grid()
    src_x = x_dst / src_grid.dx_um + (src_grid.nx - 1) / 2.0
    src_y = y_dst / src_grid.dy_um + (src_grid.ny - 1) / 2.0
    coords = [src_y, src_x]

    real = jndimage.map_coordinates(
        data_2d.real,
        coords,
        order=1,
        mode="constant",
        cval=0.0,
    )
    imag = jndimage.map_coordinates(
        data_2d.imag,
        coords,
        order=1,
        mode="constant",
        cval=0.0,
    )
    return jnp.asarray(real + 1j * imag, dtype=data_2d.dtype)


def _cell_refinement(src_grid: Grid, dst_grid: Grid) -> tuple[int, int, int, int] | None:
    """Return ``(ux, uy, pad_x, pad_y)`` when ``dst_grid`` holds ``src_grid``'s cells exactly.

    That is: the spacing ratio is an integer per axis and the refined input,
    centred on the destination grid, starts on a whole sample (the leftover
    sample count on each axis is even and non-negative). Otherwise ``None``.
    """
    ux = round(src_grid.dx_um / dst_grid.dx_um)
    uy = round(src_grid.dy_um / dst_grid.dy_um)
    if ux < 1 or uy < 1:
        return None
    if abs(ux * dst_grid.dx_um - src_grid.dx_um) > 1e-6 * src_grid.dx_um:
        return None
    if abs(uy * dst_grid.dy_um - src_grid.dy_um) > 1e-6 * src_grid.dy_um:
        return None
    rest_x = dst_grid.nx - src_grid.nx * ux
    rest_y = dst_grid.ny - src_grid.ny * uy
    if rest_x < 0 or rest_y < 0 or rest_x % 2 or rest_y % 2:
        return None
    return ux, uy, rest_x // 2, rest_y // 2


def _cell_upsample(data: jnp.ndarray, src_grid: Grid, dst_grid: Grid) -> jnp.ndarray:
    """Hold each input pixel constant over its cell on ``dst_grid`` and zero-pad."""
    refinement = _cell_refinement(src_grid, dst_grid)
    if refinement is None:
        raise ValueError(
            "input_sampling='cell' needs a propagation grid that refines the input grid "
            "by an integer factor per axis with the cells centred on whole samples; got "
            f"input grid {src_grid} and propagation grid {dst_grid}. Use the sampling "
            "planner (or recommend_nyquist_grid with input_sampling='cell'), or "
            "input_sampling='bilinear'."
        )
    ux, uy, pad_x, pad_y = refinement
    refined = jnp.repeat(jnp.repeat(data, uy, axis=-2), ux, axis=-1)
    pad_width = [(0, 0)] * (data.ndim - 2) + [(pad_y, pad_y), (pad_x, pad_x)]
    return jnp.pad(refined, pad_width)


def _bilinear_resample(data: jnp.ndarray, src_grid: Grid, dst_grid: Grid) -> jnp.ndarray:
    """Bilinear resampling of every 2D slice of ``data`` (leading axes batched)."""
    leading_shape = data.shape[:-2]
    flat = data.reshape((-1, src_grid.ny, src_grid.nx))
    resampled = jax.vmap(
        lambda slice_2d: _resample_2d_to_grid(slice_2d, src_grid=src_grid, dst_grid=dst_grid)
    )(flat)
    return resampled.reshape((*leading_shape, dst_grid.ny, dst_grid.nx))


def _same_grid(a: Grid, b: Grid) -> bool:
    return a.nx == b.nx and a.ny == b.ny and a.dx_um == b.dx_um and a.dy_um == b.dy_um


def _prepare_field_with_grid(
    field: Field,
    target_grid: Grid | None,
    input_sampling: InputSampling = "cell",
) -> Field:
    """
    Move the field onto the propagation grid (refinement and zero-padding).

    ``input_sampling="cell"`` holds each input pixel's value constant over its
    cell (exact, requires an aligned integer refinement); ``"bilinear"``
    interpolates real and imaginary parts between pixel centres.
    """
    if target_grid is None or _same_grid(target_grid, field.grid):
        return field
    if input_sampling == "cell":
        data = _cell_upsample(field.data, field.grid, target_grid)
    else:
        data = _bilinear_resample(field.data, field.grid, target_grid)
    return Field(
        data=data,
        grid=target_grid,
        spectrum=field.spectrum,
        polarization_mode=field.polarization_mode,
        domain=field.domain,
        kx_pixel_size_cyc_per_um=field.kx_pixel_size_cyc_per_um,
        ky_pixel_size_cyc_per_um=field.ky_pixel_size_cyc_per_um,
    )


def _crop_to_input_extent(field: Field, original_grid: Grid) -> Field:
    """Crop a propagation-grid field to the input grid's extent, at its own sampling.

    Keeps the largest centred block of samples that lies inside the input extent
    (exactly the refined input cells for an aligned integer refinement). Outside
    that extent the padded propagation is not exact: the RS kernel is truncated
    and the ASM convolution wraps around.
    """

    def keep(n_work: int, d_work: float, n_in: int, d_in: float) -> int:
        m = min(n_work, int(math.floor(n_in * d_in / d_work + 1e-6)))
        if (n_work - m) % 2:
            m -= 1
        return max(m, 1 if n_work % 2 else 2)

    mx = keep(field.grid.nx, field.grid.dx_um, original_grid.nx, original_grid.dx_um)
    my = keep(field.grid.ny, field.grid.dy_um, original_grid.ny, original_grid.dy_um)
    if (mx, my) == (field.grid.nx, field.grid.ny):
        return field
    x0 = (field.grid.nx - mx) // 2
    y0 = (field.grid.ny - my) // 2
    return Field(
        data=field.data[..., y0 : y0 + my, x0 : x0 + mx],
        grid=Grid.from_extent(nx=mx, ny=my, dx_um=field.grid.dx_um, dy_um=field.grid.dy_um),
        spectrum=field.spectrum,
        polarization_mode=field.polarization_mode,
        domain=field.domain,
        kx_pixel_size_cyc_per_um=field.kx_pixel_size_cyc_per_um,
        ky_pixel_size_cyc_per_um=field.ky_pixel_size_cyc_per_um,
    )


def _restore_to_original_grid(field: Field, original_grid: Grid) -> Field:
    """Sample the propagated field back onto the input grid (bilinear).

    When the propagation grid holds the input cells with an odd refinement, every
    input pixel centre is a propagation-grid sample and this is exact point
    sampling.
    """
    if _same_grid(field.grid, original_grid):
        return field
    return Field(
        data=_bilinear_resample(field.data, field.grid, original_grid),
        grid=original_grid,
        spectrum=field.spectrum,
        polarization_mode=field.polarization_mode,
        domain=field.domain,
        kx_pixel_size_cyc_per_um=field.kx_pixel_size_cyc_per_um,
        ky_pixel_size_cyc_per_um=field.ky_pixel_size_cyc_per_um,
    )


def _flatten_batch_axes(field: Field) -> tuple[jnp.ndarray, tuple[int, ...]]:
    batch_shape = field.batch_shape
    flat_batch = math.prod(batch_shape) if batch_shape else 1
    if field.is_jones:
        flat = field.data.reshape(
            (
                flat_batch,
                field.spectrum.size,
                field.num_polarization_channels,
                field.grid.ny,
                field.grid.nx,
            )
        )
    else:
        flat = field.data.reshape((flat_batch, field.spectrum.size, field.grid.ny, field.grid.nx))
    return flat, batch_shape


def _restore_batch_axes(
    field: Field,
    flat_data: jnp.ndarray,
    batch_shape: tuple[int, ...],
) -> jnp.ndarray:
    if field.is_jones:
        return flat_data.reshape(
            (
                *batch_shape,
                field.spectrum.size,
                field.num_polarization_channels,
                field.grid.ny,
                field.grid.nx,
            )
        )
    return flat_data.reshape((*batch_shape, field.spectrum.size, field.grid.ny, field.grid.nx))


def _validate_fixed_plan(
    field: Field,
    *,
    layer_name: str,
    planned_input_grid: Grid | None,
    planned_wavelengths_um: tuple[float, ...] | None,
    planned_distance_um: float | None,
    distance_um: float,
    transfer_stack: jnp.ndarray | None,
    planned_work_grid: Grid | None = None,
    work_grid: Grid | None = None,
    rs_transfer: bool = False,
) -> None:
    """Validate field metadata against a precomputed propagation plan."""
    if planned_input_grid is not None and field.grid != planned_input_grid:
        if planned_work_grid is None or field.grid != planned_work_grid:
            expected: Grid | str = planned_input_grid
            if planned_work_grid is not None and planned_work_grid != planned_input_grid:
                expected = f"{planned_input_grid} or work grid {planned_work_grid}"
            raise ValueError(
                f"{layer_name} propagation plan is bound to grid {expected}; "
                f"received grid {field.grid}"
            )
    if planned_wavelengths_um is not None:
        try:
            wavelengths = _wavelength_key(field.spectrum)
        except (TypeError, jax.errors.ConcretizationTypeError):
            wavelengths = None
        if wavelengths is not None and wavelengths != planned_wavelengths_um:
            raise ValueError(
                f"{layer_name} propagation plan is bound to wavelengths "
                f"{planned_wavelengths_um}; received {wavelengths}"
            )
    if planned_distance_um is not None and float(distance_um) != float(planned_distance_um):
        raise ValueError(
            f"{layer_name} propagation plan is fixed at distance_um="
            f"{planned_distance_um}; received {distance_um}"
        )
    if transfer_stack is None:
        return
    if transfer_stack.ndim != 3 or transfer_stack.shape[0] != field.spectrum.size:
        raise ValueError(
            f"{layer_name} precomputed transfer stack wavelength axis does not "
            f"match the input spectrum ({field.spectrum.size})"
        )
    if work_grid is None or rs_transfer:
        return
    expected_shape = (work_grid.ny, work_grid.nx)
    if tuple(transfer_stack.shape[-2:]) != expected_shape:
        raise ValueError(
            f"{layer_name} precomputed transfer stack shape does not match "
            f"the planned grid {expected_shape}"
        )


def _prepare_spatial_propagation(
    field: Field,
    *,
    method: Literal["asm", "rs"],
    distance_um: float,
    refractive_index: float,
    use_sampling_planner: bool,
    nyquist_factor: float,
    min_padding_factor: float,
    precomputed_grid: Grid | None,
    precomputed_transfer_stack: jnp.ndarray | None,
    planned_input_grid: Grid | None,
    planned_wavelengths_um: tuple[float, ...] | None,
    planned_distance_um: float | None,
    warn_on_regime_mismatch: bool,
    equality_tolerance: float,
    samples_per_cell: int | None = None,
    input_sampling: InputSampling = "cell",
) -> tuple[Field, Grid, jnp.ndarray]:
    """Prepare one spatial propagation call using the shared planner path."""
    _warn_for_spatial_method(
        method=method,
        grid=field.grid,
        spectrum=field.spectrum,
        distance_um=distance_um,
        equality_tolerance=equality_tolerance,
        enabled=warn_on_regime_mismatch,
    )
    target_grid = precomputed_grid
    if target_grid is None and use_sampling_planner:
        target_grid = recommend_nyquist_grid(
            grid=field.grid,
            spectrum=field.spectrum,
            nyquist_factor=nyquist_factor,
            min_padding_factor=min_padding_factor,
            samples_per_cell=samples_per_cell,
            input_sampling=input_sampling,
        )
    work_field = _prepare_field_with_grid(field, target_grid, input_sampling)
    transfer_stack = precomputed_transfer_stack
    _validate_fixed_plan(
        field,
        layer_name=f"{method.upper()}Propagator",
        planned_input_grid=planned_input_grid,
        planned_wavelengths_um=planned_wavelengths_um,
        planned_distance_um=planned_distance_um,
        distance_um=distance_um,
        transfer_stack=transfer_stack,
        planned_work_grid=precomputed_grid if planned_input_grid is not None else None,
        work_grid=work_field.grid,
        rs_transfer=method == "rs",
    )
    if transfer_stack is None:
        if method == "asm":
            transfer_stack = _transfer_stack_for(
                grid=work_field.grid,
                spectrum=work_field.spectrum,
                distance_um=distance_um,
                refractive_index=refractive_index,
                include_evanescent=True,
                na_limit=None,
            )
        else:
            transfer_stack = _rs_transfer_stack_for(
                grid=work_field.grid,
                spectrum=work_field.spectrum,
                distance_um=distance_um,
                refractive_index=refractive_index,
            )
    return work_field, field.grid, transfer_stack


def _finish_spatial_propagation(
    work_field: Field,
    data: jnp.ndarray,
    original_grid: Grid,
    output_grid: OutputGrid = "input",
) -> Field:
    propagated_field = Field(
        data=data,
        grid=work_field.grid,
        spectrum=work_field.spectrum,
        polarization_mode=work_field.polarization_mode,
        domain="spatial",
        kx_pixel_size_cyc_per_um=work_field.kx_pixel_size_cyc_per_um,
        ky_pixel_size_cyc_per_um=work_field.ky_pixel_size_cyc_per_um,
    )
    if output_grid == "propagation":
        return _crop_to_input_extent(propagated_field, original_grid)
    return _restore_to_original_grid(propagated_field, original_grid)


@dataclass(frozen=True)
class RSPropagator(OpticalLayer):
    """Rayleigh–Sommerfeld propagator via convolution with the RS impulse response.

    Requires **spatial-domain** input.  Supports both scalar and Jones fields.
    When ``use_sampling_planner`` is ``True`` (default) the field is moved onto
    a refined, padded Nyquist-safe grid before propagation (see
    ``input_sampling``) and, by default, sampled back onto the input grid
    afterwards (see ``output_grid``).

    All length quantities are in micrometers.

    Args:
        distance_um: Propagation distance in micrometers.
        use_sampling_planner: Whether to apply automatic Nyquist resampling.
        nyquist_factor: Oversampling relative to the Nyquist limit.
        min_padding_factor: Minimum padding multiplier for the propagation
            grid.
        precomputed_grid: Optional pre-built propagation grid, bypassing
            the automatic planner.
        warn_on_regime_mismatch: Emit a warning when the propagation
            distance falls outside the recommended RS regime.
        equality_tolerance: Tolerance for the regime boundary.
        refractive_index: Refractive index of the propagation medium.
        precomputed_transfer_stack: Optional precomputed RS convolution OTF
            stack on the planned work grid.
        samples_per_cell: Explicit refinement of the input grid (samples per
            input pixel and axis) for the sampling planner, instead of the
            ``nyquist_factor`` rule; see :func:`recommend_nyquist_grid`.
        input_sampling: How the input field is moved onto the propagation
            grid. ``"cell"`` (default) holds each input pixel's value constant
            over its cell, which is exact for masks made of uniform cells
            (pillars, pixels); it requires an integer, centred refinement,
            which the planner guarantees. ``"bilinear"`` interpolates between
            pixel centres, for inputs that are point samples of a smooth field
            or grids that do not refine the input by an integer factor.
        output_grid: ``"input"`` (default) samples the propagated field back
            onto the input grid (exact point samples at the pixel centres for
            an odd refinement). ``"propagation"`` returns the field at the
            propagation-grid sampling, cropped to the input extent (the padding
            is not exact: RS kernels are truncated, ASM wraps around), so
            detectors and PSF binning integrate it at the fine sampling. To
            observe light outside the input extent, zero-pad the input field.
            Layers defined on the input grid cannot follow this output directly.
    """

    distance_um: float | None = None
    use_sampling_planner: bool = True
    nyquist_factor: float = 2.0
    min_padding_factor: float = 2.0
    precomputed_grid: Grid | None = None
    warn_on_regime_mismatch: bool = True
    equality_tolerance: float = 1e-6
    refractive_index: float = 1.0
    precomputed_transfer_stack: jnp.ndarray | None = None
    planned_input_grid: Grid | None = None
    planned_wavelengths_um: tuple[float, ...] | None = None
    planned_distance_um: float | None = None
    samples_per_cell: int | None = None
    input_sampling: InputSampling = "cell"
    output_grid: OutputGrid = "input"

    def delta_response(
        self,
        field: Field,
        wavelength_um: float,
        distance_um: float,
    ) -> jnp.ndarray:
        """Return the Rayleigh-Sommerfeld impulse response on ``field.grid``.

        Args:
            field: Spatial-domain field whose grid defines the sampling lattice.
            wavelength_um: Wavelength to propagate in micrometers.
            distance_um: Propagation distance in micrometers.

        Returns:
            Complex array with shape ``(ny, nx)`` sampled on ``field.grid``.

        Raises:
            ValueError: If ``distance_um`` is not strictly positive.
        """
        if distance_um <= 0:
            raise ValueError("distance_um must be strictly positive")
        return _rs_delta_response_for_grid(
            grid=field.grid,
            wavelength_um=wavelength_um,
            distance_um=distance_um,
            refractive_index=self.refractive_index,
        )

    def forward(self, field: Field) -> Field:
        """Propagate a spatial-domain field with the RS convolution model.

        Args:
            field: Spatial-domain input field with scalar or Jones data layout.

        Returns:
            Spatial-domain field on the input grid, or on the propagation grid
            when ``output_grid="propagation"``.

        Raises:
            ValueError: If the input domain is wrong or propagation parameters
                are invalid.
        """
        distance_um = self.distance_um
        _require_domain(field, expected="spatial", layer_name="RSPropagator")
        self.validate_for(field)
        if distance_um is None:
            raise ValueError("distance_um must be set for forward pass")
        if distance_um <= 0:
            raise ValueError("distance_um must be strictly positive")
        if self.refractive_index <= 0:
            raise ValueError("refractive_index must be strictly positive")
        _validate_sampling_options(self.input_sampling, self.output_grid, self.samples_per_cell)

        work_field, original_grid, transfer_stack = _prepare_spatial_propagation(
            field,
            method="rs",
            distance_um=distance_um,
            refractive_index=self.refractive_index,
            use_sampling_planner=self.use_sampling_planner,
            nyquist_factor=self.nyquist_factor,
            min_padding_factor=self.min_padding_factor,
            precomputed_grid=self.precomputed_grid,
            precomputed_transfer_stack=self.precomputed_transfer_stack,
            planned_input_grid=self.planned_input_grid,
            planned_wavelengths_um=self.planned_wavelengths_um,
            planned_distance_um=self.planned_distance_um,
            warn_on_regime_mismatch=self.warn_on_regime_mismatch,
            equality_tolerance=self.equality_tolerance,
            samples_per_cell=self.samples_per_cell,
            input_sampling=self.input_sampling,
        )
        flat_data, batch_shape = _flatten_batch_axes(work_field)
        propagated_flat = _rs_propagate_flat(
            flat_data,
            transfer_stack,
            is_jones=work_field.is_jones,
            kernel_shape=work_field.grid.shape,
        )
        data = _restore_batch_axes(work_field, propagated_flat, batch_shape)
        return _finish_spatial_propagation(work_field, data, original_grid, self.output_grid)


@dataclass(frozen=True)
class ASMPropagator(OpticalLayer):
    """Angular Spectrum Method (ASM) propagator.

    Requires **spatial-domain** input.  Internally transforms the field
    to k-space, applies the ASM transfer function via
    :class:`KSpacePropagator`, and transforms back.  Supports both
    scalar and Jones fields.

    When ``use_sampling_planner`` is ``True`` the field is automatically
    resampled / padded for numerical stability.

    All length quantities are in micrometers.

    Args:
        distance_um: Propagation distance in micrometers.
        use_sampling_planner: Whether to apply automatic Nyquist resampling.
        nyquist_factor: Oversampling relative to the Nyquist limit.
        min_padding_factor: Minimum padding multiplier.
        precomputed_grid: Optional pre-built propagation grid.
        warn_on_regime_mismatch: Emit a warning when the distance falls
            outside the recommended ASM regime.
        equality_tolerance: Tolerance for the regime boundary.
        refractive_index: Refractive index of the propagation medium.
        samples_per_cell: Explicit refinement of the input grid (samples per
            input pixel and axis) for the sampling planner, instead of the
            ``nyquist_factor`` rule; see :func:`recommend_nyquist_grid`.
        input_sampling: How the input field is moved onto the propagation
            grid. ``"cell"`` (default) holds each input pixel's value constant
            over its cell, which is exact for masks made of uniform cells
            (pillars, pixels); it requires an integer, centred refinement,
            which the planner guarantees. ``"bilinear"`` interpolates between
            pixel centres, for inputs that are point samples of a smooth field
            or grids that do not refine the input by an integer factor.
        output_grid: ``"input"`` (default) samples the propagated field back
            onto the input grid (exact point samples at the pixel centres for
            an odd refinement). ``"propagation"`` returns the field at the
            propagation-grid sampling, cropped to the input extent (the padding
            is not exact: RS kernels are truncated, ASM wraps around), so
            detectors and PSF binning integrate it at the fine sampling. To
            observe light outside the input extent, zero-pad the input field.
            Layers defined on the input grid cannot follow this output directly.
    """

    distance_um: float | None = None
    use_sampling_planner: bool = True
    nyquist_factor: float = 2.0
    min_padding_factor: float = 2.0
    precomputed_grid: Grid | None = None
    warn_on_regime_mismatch: bool = True
    equality_tolerance: float = 1e-6
    refractive_index: float = 1.0
    precomputed_transfer_stack: jnp.ndarray | None = None
    planned_input_grid: Grid | None = None
    planned_wavelengths_um: tuple[float, ...] | None = None
    planned_distance_um: float | None = None
    samples_per_cell: int | None = None
    input_sampling: InputSampling = "cell"
    output_grid: OutputGrid = "input"

    def transfer_function(
        self,
        field: Field,
        wavelength_um: float,
        distance_um: float,
    ) -> jnp.ndarray:
        """Build the ASM transfer function for one wavelength on ``field.grid``.

        Args:
            field: Spatial-domain field whose sampling grid defines the
                frequency lattice.
            wavelength_um: Wavelength to propagate in micrometers.
            distance_um: Propagation distance in micrometers.

        Returns:
            Complex array with shape ``(ny, nx)`` in reciprocal-space sampling
            order.

        Raises:
            ValueError: If the distance or refractive index is invalid.
        """
        if distance_um <= 0:
            raise ValueError("distance_um must be strictly positive")
        if self.refractive_index <= 0:
            raise ValueError("refractive_index must be strictly positive")

        fx, fy = field.grid.frequency_grid()
        wl = jnp.asarray(wavelength_um, dtype=jnp.float32)
        z = jnp.asarray(distance_um, dtype=jnp.float32)
        n = jnp.asarray(self.refractive_index, dtype=jnp.float32)
        k = 2.0 * jnp.pi * n / wl

        argument = 1.0 - (wl * fx / n) ** 2 - (wl * fy / n) ** 2
        kz = k * jnp.sqrt(argument.astype(jnp.complex64))
        return jnp.exp(1j * kz * z).astype(jnp.complex64)

    def forward(self, field: Field) -> Field:
        """Propagate a spatial-domain field with the Angular Spectrum Method.

        Args:
            field: Spatial-domain input field with scalar or Jones data layout.

        Returns:
            Spatial-domain field on the input grid, or on the propagation grid
            when ``output_grid="propagation"``.

        Raises:
            ValueError: If the input domain is wrong or propagation parameters
                are invalid.
        """
        distance_um = self.distance_um
        _require_domain(field, expected="spatial", layer_name="ASMPropagator")
        self.validate_for(field)
        if distance_um is None:
            raise ValueError("distance_um must be set for forward pass")
        if distance_um <= 0:
            raise ValueError("distance_um must be strictly positive")
        _validate_sampling_options(self.input_sampling, self.output_grid, self.samples_per_cell)

        work_field, original_grid, transfer_stack = _prepare_spatial_propagation(
            field,
            method="asm",
            distance_um=distance_um,
            refractive_index=self.refractive_index,
            use_sampling_planner=self.use_sampling_planner,
            nyquist_factor=self.nyquist_factor,
            min_padding_factor=self.min_padding_factor,
            precomputed_grid=self.precomputed_grid,
            precomputed_transfer_stack=self.precomputed_transfer_stack,
            planned_input_grid=self.planned_input_grid,
            planned_wavelengths_um=self.planned_wavelengths_um,
            planned_distance_um=self.planned_distance_um,
            warn_on_regime_mismatch=self.warn_on_regime_mismatch,
            equality_tolerance=self.equality_tolerance,
            samples_per_cell=self.samples_per_cell,
            input_sampling=self.input_sampling,
        )
        flat_data, batch_shape = _flatten_batch_axes(work_field)
        propagated_flat = _asm_propagate_flat(
            flat_data,
            transfer_stack,
            is_jones=work_field.is_jones,
        )
        data = _restore_batch_axes(work_field, propagated_flat, batch_shape)
        return _finish_spatial_propagation(work_field, data, original_grid, self.output_grid)


@dataclass(frozen=True)
class KSpacePropagator(OpticalLayer):
    """Diagonal k-space propagator using the angular-spectrum phase advance.

    Requires **k-space-domain** input.  Multiplies each frequency
    component by ``exp(j * kz * distance_um)`` where *kz* is derived
    from the dispersion relation.  Supports scalar and Jones fields.

    All length quantities are in micrometers.

    Args:
        distance_um: Propagation distance in micrometers.
        refractive_index: Refractive index of the medium.
        na_limit: Optional numerical aperture cutoff applied as a hard
            k-space mask.
        include_evanescent: If ``True``, evanescent modes are included
            (complex *kz*). If ``False`` (default), evanescent modes are
            zeroed out.
    """

    distance_um: float | None = None
    refractive_index: float = 1.0
    na_limit: float | None = None
    include_evanescent: bool = False
    precomputed_transfer_stack: jnp.ndarray | None = None
    planned_input_grid: Grid | None = None
    planned_wavelengths_um: tuple[float, ...] | None = None
    planned_distance_um: float | None = None

    def transfer_function(
        self,
        field: Field,
        wavelength_um: float,
        distance_um: float,
    ) -> jnp.ndarray:
        """Build the diagonal k-space transfer function for one wavelength.

        Args:
            field: K-space field whose grid defines the sampled frequency axes.
            wavelength_um: Wavelength to propagate in micrometers.
            distance_um: Propagation distance in micrometers.

        Returns:
            Complex array with shape ``(ny, nx)`` matching the sampled k-space
            grid.

        Raises:
            ValueError: If the distance, refractive index, or NA limit is
                invalid.
        """
        if distance_um <= 0:
            raise ValueError("distance_um must be strictly positive")
        if self.refractive_index <= 0:
            raise ValueError("refractive_index must be strictly positive")
        if self.na_limit is not None and self.na_limit <= 0:
            raise ValueError("na_limit must be strictly positive when provided")

        fx, fy = field.grid.frequency_grid()
        wl = jnp.asarray(wavelength_um, dtype=jnp.float32)
        z = jnp.asarray(distance_um, dtype=jnp.float32)
        n = jnp.asarray(self.refractive_index, dtype=jnp.float32)
        k = 2.0 * jnp.pi * n / wl
        argument = 1.0 - (wl * fx / n) ** 2 - (wl * fy / n) ** 2
        if self.include_evanescent:
            kz = k * jnp.sqrt(argument.astype(jnp.complex64))
            transfer = jnp.exp(1j * kz * z).astype(jnp.complex64)
        else:
            propagating = argument >= 0.0
            kz_real = k * jnp.sqrt(jnp.maximum(argument, 0.0))
            transfer = jnp.exp(1j * kz_real * z).astype(jnp.complex64)
            transfer = jnp.where(propagating, transfer, 0.0 + 0.0j)
        if self.na_limit is None:
            return transfer
        na_mask = build_na_mask(
            field.grid,
            wavelength_um=float(wavelength_um),
            na_limit=float(self.na_limit),
            refractive_index=float(self.refractive_index),
        )
        return transfer * na_mask.astype(jnp.complex64)

    def parameters(self) -> dict[str, jnp.ndarray]:
        """Return trainable parameters exposed by this layer."""
        if self.distance_um is not None:
            return {"distance_um": jnp.asarray(self.distance_um, dtype=jnp.float32)}
        return {}

    def forward(self, field: Field) -> Field:
        """Propagate a k-space field by diagonal transfer multiplication.

        Args:
            field: K-space input field with scalar or Jones data layout.

        Returns:
            K-space field with the same shape, batch axes, and sampling metadata
            as the input.

        Raises:
            ValueError: If the input domain is wrong or propagation parameters
                are invalid.
        """
        distance_um = self.distance_um
        _require_domain(field, expected="kspace", layer_name="KSpacePropagator")
        self.validate_for(field)
        if distance_um is None:
            raise ValueError("distance_um must be set for forward pass")
        if distance_um <= 0:
            raise ValueError("distance_um must be strictly positive")

        _validate_fixed_plan(
            field,
            layer_name="KSpacePropagator",
            planned_input_grid=self.planned_input_grid,
            planned_wavelengths_um=self.planned_wavelengths_um,
            planned_distance_um=self.planned_distance_um,
            distance_um=distance_um,
            transfer_stack=self.precomputed_transfer_stack,
            work_grid=field.grid,
        )

        flat_data, batch_shape = _flatten_batch_axes(field)
        transfer_stack = self.precomputed_transfer_stack
        if transfer_stack is None:
            transfer_stack = _transfer_stack_for(
                grid=field.grid,
                spectrum=field.spectrum,
                distance_um=distance_um,
                refractive_index=self.refractive_index,
                include_evanescent=self.include_evanescent,
                na_limit=self.na_limit,
            )
        propagated_flat = _apply_transfer_stack_flat(
            flat_data,
            transfer_stack,
            is_jones=field.is_jones,
        )
        data = _restore_batch_axes(field, propagated_flat, batch_shape)
        return Field(
            data=data,
            grid=field.grid,
            spectrum=field.spectrum,
            polarization_mode=field.polarization_mode,
            domain="kspace",
            kx_pixel_size_cyc_per_um=field.kx_pixel_size_cyc_per_um,
            ky_pixel_size_cyc_per_um=field.ky_pixel_size_cyc_per_um,
        )
