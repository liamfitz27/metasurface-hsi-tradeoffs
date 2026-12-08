"""Propagation-distance shape sweep for D-optimal metasurface sensing (Fig. 4, Table II).

- sweep over signal-shape cases with fixed total sparse dimension
- optimize one metasurface per `(case, z_distance)` pair
- build the sensing matrix explicitly and record its singular values
- summarize effective rank across propagation distance

The optimization objective is the mutual information of the linear-Gaussian
sensing model (D-optimality).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.scipy.fft as jsp_fft
import matplotlib.pyplot as plt
import numpy as np
import optax

import fouriax as fx
from types import SimpleNamespace
import subprocess

EXPERIMENTS_ROOT = Path(__file__).resolve().parent
EXPERIMENTS_DATA_DIR = EXPERIMENTS_ROOT / "data"
EXPERIMENTS_ARTIFACTS_DIR = EXPERIMENTS_ROOT / "artifacts"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep propagation distance and signal-shape cases for D-optimal sensing.",
    )
    parser.add_argument(
        "--parametrization",
        "--parameterization",
        dest="parameterization",
        choices=("meta_atom", "complex_full", "lorentzian"),
        default="meta_atom",
        help="Mask parametrization to optimize.",
    )
    parser.add_argument(
        "--meta-atom-npz",
        type=str,
        default=str(
            EXPERIMENTS_DATA_DIR / "meta_atoms" / "square_pillar_0p7um_cell_sweep_results.npz"
        ),
    )
    parser.add_argument(
        "--artifacts-dir",
        type=str,
        default=str(EXPERIMENTS_ARTIFACTS_DIR / "svd_shape_sweep"),
    )
    parser.add_argument(
        "--load-results",
        type=str,
        default="",
        help="Optional existing sweep .npz to load and plot instead of rerunning.",
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        default=["1", "16", "256"],
        help="Shape-ratio cases (chi) to sweep. Default: the paper's Fig. 4 cases.",
    )
    parser.add_argument(
        "--z-values-um",
        nargs="+",
        type=float,
        default=[50.0],
        help="Propagation distances in microns. Default: the paper's Fig. 4 distance.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=5e-2)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--meta-size-px", type=int, default=64)
    parser.add_argument("--sensor-size-px", type=int, default=16)
    parser.add_argument("--meta-dx-um", type=float, default=0.7)
    parser.add_argument("--sensor-dx-um", type=float, default=1.4)
    parser.add_argument(
        "--sensor-bin",
        type=int,
        default=1,
        help=(
            "Sum each BIN x BIN block of simulated sensor pixels into one detector pixel "
            "(M = (sensor-size-px / BIN)^2, compression ratio C = N / M). Optics and scene "
            "are simulated on the unbinned grid; the noise ratio applies per binned pixel."
        ),
    )
    parser.add_argument("--total-coeffs", type=int, default=256)
    parser.add_argument(
        "--band-center-um",
        type=float,
        default=1.35,
        help="Centre of each case's band (paper: 1.35 um).",
    )
    parser.add_argument(
        "--band-spacing-um",
        type=float,
        default=0.7 / 15,
        help="Spacing of a case's N_lambda bands (paper: 46.7 nm), so chi = 1, 16, 256 "
        "sample 1.00-1.70, 1.28-1.42 and 1.35 um.",
    )
    parser.add_argument(
        "--wavelength-min-um",
        type=float,
        default=None,
        help="With --wavelength-max-um: one band for every case instead of the fixed spacing.",
    )
    parser.add_argument("--wavelength-max-um", type=float, default=None)
    parser.add_argument(
        "--prior-variance",
        type=float,
        default=100.0,
        help="Prior variance of the scene coefficients. Default: Fig. 4 at C = 1; the "
        "C = 4 runs use 25 with --sensor-bin 2.",
    )
    parser.add_argument(
        "--total-input-power",
        type=float,
        default=1.0,
        help="Mean total incident power used to calibrate the optional physical SNR model.",
    )
    parser.add_argument(
        "--signal-contrast",
        type=float,
        default=None,
        help="Per-bin signal standard deviation divided by mean bin power.",
    )
    parser.add_argument(
        "--aggregate-noise-fraction",
        type=float,
        default=None,
        help=(
            "Standard deviation of summed independent detector noise divided by "
            "total incident power."
        ),
    )
    parser.add_argument(
        "--optimization-rank",
        type=int,
        default=0,
        help=(
            "Number of leading singular values retained by the mutual-information "
            "objective. Use 0 for the full available rank."
        ),
    )
    parser.add_argument(
        "--lorentzian-poles",
        type=int,
        default=1,
        help="Number of resonances per pixel for --parametrization lorentzian.",
    )
    parser.add_argument(
        "--lorentzian-q-min",
        type=float,
        default=2.0,
        help="Lower bound on each resonance's loaded Q = omega_j / (2 gamma_j).",
    )
    parser.add_argument(
        "--lorentzian-q-max",
        type=float,
        default=10.0,
        help=(
            "Upper bound on loaded Q. 10 keeps the lateral propagation length "
            "L_p = (v_g/c) Q lambda / pi within ~2 pitches (local regime); 30 is the "
            "nonlocal sensitivity check."
        ),
    )
    parser.add_argument(
        "--lorentzian-band-margin",
        type=float,
        default=0.1,
        help="Resonance frequencies may lie this fraction of the band width outside it.",
    )
    parser.add_argument(
        "--lorentzian-center-range-um",
        type=float,
        nargs=2,
        default=[1.0, 1.7],
        metavar=("LO", "HI"),
        help=(
            "Wavelength window (um) for resonance centres, before the margin; one fixed "
            "window for every case, so the model is the same for every chi. Default: the "
            "paper's 1.0-1.7 um, the widest band."
        ),
    )
    parser.add_argument(
        "--lorentzian-lossless",
        action="store_true",
        help="Fix gamma_nr = 0 (all-pass resonances, |t| = 1).",
    )
    parser.add_argument(
        "--propagation",
        choices=("asm", "rs"),
        default="rs",
        help=(
            "Propagation method passed to fx.plan_propagation (angular spectrum or "
            "Rayleigh-Sommerfeld). The automatic sampling planner chooses the grid in both "
            "cases; the planned grid is recorded in the run summary."
        ),
    )
    parser.add_argument(
        "--nyquist-factor",
        type=float,
        default=2.0,
        help="Sampling factor of fouriax's automatic propagation grid, used only with "
        "--samples-per-cell 0.",
    )
    parser.add_argument(
        "--samples-per-cell",
        type=int,
        default=7,
        help=(
            "Propagation samples per metasurface cell (spacing meta-dx / N), passed to "
            "fouriax's planner, which pads to >= 2x the extent (a power of two for even "
            "cells x N). 0: let the planner choose from --nyquist-factor."
        ),
    )
    parser.add_argument(
        "--mask-resample",
        choices=("bilinear", "cell"),
        default="cell",
        help=(
            "How fouriax moves the field after the metasurface onto the propagation grid "
            "(its input_sampling): bilinear (as in earlier runs) or cell (one value per "
            "0.7 um cell). The field comes back at the cell centres, exact for odd "
            "--samples-per-cell."
        ),
    )
    parser.add_argument(
        "--eval-from-npz",
        type=Path,
        default=None,
        help=(
            "Evaluate the trained design saved in this run npz (any parametrization) once, "
            "without optimizing. Used for sampling-convergence checks."
        ),
    )
    parser.add_argument(
        "--save-sensing-matrix",
        action="store_true",
        help="Store the sensing matrix (detector readings per basis scene) in the run npz.",
    )
    parser.add_argument(
        "--init",
        choices=("random", "lens", "flat"),
        default="lens",
        help=(
            "Start point. random: small noise around uniform transmission. lens: a "
            "symmetric lens focused on the sensor centre at the run's z, designed at the "
            "band-centre wavelength and used unchanged at every band (meta_atom: the "
            "library width closest to it at that wavelength). flat: the same construction "
            "with zero target phase, i.e. spatially uniform (centre-symmetric, no focusing)."
        ),
    )
    parser.add_argument(
        "--init-phase-noise-rad",
        type=float,
        default=0.0,
        help=(
            "With --init lens/flat: add seeded Gaussian noise of this standard deviation (rad), "
            "one value per metasurface cell and common to all bands, to the target phase "
            "before it is mapped into the model, so every model gets the same perturbed "
            "start for a given seed. 0 (default) keeps the start deterministic."
        ),
    )
    parser.add_argument("--rank-threshold-factor", type=float, default=1e-3)
    parser.add_argument("--cache", choices=("psf", "otf", "auto"), default="auto")
    parser.add_argument("--no-jit", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args()


ARGS = parse_args()

META_ATOM_NPZ = Path(ARGS.meta_atom_npz)
ARTIFACTS_ROOT = Path(ARGS.artifacts_dir)
LOAD_RESULTS_PATH = Path(ARGS.load_results) if ARGS.load_results else None
PARAMETERIZATION = str(ARGS.parameterization)
CASES = list(ARGS.cases)
Z_VALUES_UM = [float(z) for z in ARGS.z_values_um]
SEED = ARGS.seed
ITERATIONS = ARGS.iterations
LR = ARGS.lr
LOG_EVERY = ARGS.log_every
META_SIZE_PX = ARGS.meta_size_px
SENSOR_SIZE_PX = ARGS.sensor_size_px
META_DX_UM = ARGS.meta_dx_um
SENSOR_DX_UM = ARGS.sensor_dx_um
TOTAL_COEFFS = ARGS.total_coeffs
BAND_CENTER_UM = float(ARGS.band_center_um)
BAND_SPACING_UM = float(ARGS.band_spacing_um)
if (ARGS.wavelength_min_um is None) != (ARGS.wavelength_max_um is None):
    raise ValueError("pass --wavelength-min-um and --wavelength-max-um together")
# The band of the case being run; set_case_band() sets both for each case.
WAVELENGTH_MIN_UM = ARGS.wavelength_min_um
WAVELENGTH_MAX_UM = ARGS.wavelength_max_um
PRIOR_VARIANCE = ARGS.prior_variance
OPERATOR_NORMALIZATION = "l1_power_v1"
PSF_RESAMPLING_METHOD = "area_overlap_integral"
TOTAL_INPUT_POWER = float(ARGS.total_input_power)
SIGNAL_CONTRAST = ARGS.signal_contrast
AGGREGATE_NOISE_FRACTION = ARGS.aggregate_noise_fraction
if (SIGNAL_CONTRAST is None) != (AGGREGATE_NOISE_FRACTION is None):
    raise ValueError(
        "signal-contrast and aggregate-noise-fraction must be provided together"
    )
if SIGNAL_CONTRAST is not None:
    if TOTAL_INPUT_POWER <= 0.0:
        raise ValueError("total-input-power must be positive")
    if SIGNAL_CONTRAST <= 0.0:
        raise ValueError("signal-contrast must be positive")
    if AGGREGATE_NOISE_FRACTION is None or AGGREGATE_NOISE_FRACTION <= 0.0:
        raise ValueError("aggregate-noise-fraction must be positive")
    SIGMA_ALPHA = SIGNAL_CONTRAST * TOTAL_INPUT_POWER / TOTAL_COEFFS
    SIGMA_EPSILON = (
        AGGREGATE_NOISE_FRACTION
        * TOTAL_INPUT_POWER
        / np.sqrt(SENSOR_SIZE_PX * SENSOR_SIZE_PX)
    )
    PRIOR_VARIANCE = float((SIGMA_ALPHA / SIGMA_EPSILON) ** 2)
else:
    SIGMA_ALPHA = None
    SIGMA_EPSILON = None
SENSOR_BIN = int(ARGS.sensor_bin)
if SENSOR_BIN < 1 or SENSOR_SIZE_PX % SENSOR_BIN != 0:
    raise ValueError("sensor-bin must be a positive divisor of sensor-size-px")
DETECTOR_PX = SENSOR_SIZE_PX // SENSOR_BIN
MAX_RANK = min(DETECTOR_PX * DETECTOR_PX, TOTAL_COEFFS)
OPTIMIZATION_RANK = ARGS.optimization_rank or MAX_RANK
if not 1 <= OPTIMIZATION_RANK <= MAX_RANK:
    raise ValueError(
        "optimization rank must be between 1 and the available matrix rank "
        f"({MAX_RANK}), or 0 to request the full rank; got {OPTIMIZATION_RANK}"
    )
RANK_THRESHOLD_FACTOR = ARGS.rank_threshold_factor
PROPAGATION_MODE = str(ARGS.propagation)
NYQUIST_FACTOR = float(ARGS.nyquist_factor)
SAMPLES_PER_CELL = ARGS.samples_per_cell or None
if SAMPLES_PER_CELL is not None and SAMPLES_PER_CELL < 1:
    raise ValueError("samples-per-cell must be a positive integer, or 0 for the planner")
MASK_RESAMPLE = str(ARGS.mask_resample)
# fouriax >= 0.2 returns the field to the optical grid by bilinear point sampling
# at the cell centres (the earlier --field-restore option is gone).
FIELD_RESTORE = "bilinear"
EVAL_FROM_NPZ = ARGS.eval_from_npz
# fouriax >= 0.2 always uses the full first RS kernel with the (1 + i/(k r)) factor.
RS_KERNEL = "full (1 + i/(kr))"


def _fouriax_release() -> str:
    """Tag and commit of the vendored fouriax copy (its VENDORED.md), else the installed version."""
    import re

    vendored = Path(fx.__file__).resolve().parents[2] / "VENDORED.md"
    if vendored.exists():
        match = re.search(r"fouriax `([^`]+)` \(commit `([0-9a-f]{7})", vendored.read_text())
        if match:
            return f"{match.group(1)} ({match.group(2)})"
    from importlib.metadata import PackageNotFoundError, version

    try:
        return f"v{version('fouriax')}"
    except PackageNotFoundError:
        return "unknown"


FOURIAX_RELEASE = _fouriax_release()
try:
    CODE_COMMIT = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=Path(__file__).resolve().parent,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
except (OSError, subprocess.CalledProcessError):
    CODE_COMMIT = "unknown"
SAVE_SENSING_MATRIX = bool(ARGS.save_sensing_matrix)
INIT_MODE = str(ARGS.init)
INIT_PHASE_NOISE_RAD = float(ARGS.init_phase_noise_rad)
LORENTZIAN_POLES = int(ARGS.lorentzian_poles)
LORENTZIAN_Q_MIN = float(ARGS.lorentzian_q_min)
LORENTZIAN_Q_MAX = float(ARGS.lorentzian_q_max)
LORENTZIAN_BAND_MARGIN = float(ARGS.lorentzian_band_margin)
LORENTZIAN_CENTER_RANGE_UM = (
    float(ARGS.lorentzian_center_range_um[0]), float(ARGS.lorentzian_center_range_um[1])
)
LORENTZIAN_LOSSY = not ARGS.lorentzian_lossless
if LORENTZIAN_POLES < 1:
    raise ValueError("lorentzian-poles must be at least 1")
if not 0.0 < LORENTZIAN_Q_MIN < LORENTZIAN_Q_MAX:
    raise ValueError("need 0 < lorentzian-q-min < lorentzian-q-max")
CACHE_MODE = ARGS.cache
JIT = not ARGS.no_jit
PLOT = not ARGS.no_plot

CASE_COLORS = {
    "256": "r",
    "16": "g",
    "1": "b",
    "1/16": "m",
}


def load_square_pillar_library(npz_path: Path) -> fx.MetaAtomLibrary:
    with np.load(npz_path) as data:
        freqs_hz = np.asarray(data["freqs"], dtype=np.float64).reshape(-1)
        side_lengths_m = np.asarray(data["side_lengths"], dtype=np.float64).reshape(-1)
        trans = np.asarray(data["trans"], dtype=np.float64)
        phase = np.asarray(data["phase"], dtype=np.float64)

    wavelengths_um = (299_792_458.0 / freqs_hz) * 1e6
    side_lengths_um = side_lengths_m * 1e6
    wav_order = np.argsort(wavelengths_um)
    side_order = np.argsort(side_lengths_um)

    transmission_complex = np.minimum(trans[side_order, :][:, wav_order], 1.0).T * np.exp(
        1j * phase[side_order, :][:, wav_order].T
    )
    return fx.MetaAtomLibrary.from_complex(
        wavelengths_um=jnp.asarray(wavelengths_um[wav_order], dtype=jnp.float32),
        parameter_axes=(jnp.asarray(side_lengths_um[side_order], dtype=jnp.float32),),
        transmission_complex=jnp.asarray(transmission_complex),
    )


def parse_shape_ratio(case_name: str) -> float:
    mapping = {
        "Case A": 256.0,
        "Case B": 16.0,
        "Case C": 1.0,
        "Case D": 1.0 / 16.0,
        "256": 256.0,
        "16": 16.0,
        "1": 1.0,
        "1/16": 1.0 / 16.0,
    }
    if case_name in mapping:
        return mapping[case_name]
    try:
        if "/" in case_name:
            num, den = case_name.split("/", maxsplit=1)
            return float(num) / float(den)
        return float(case_name)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"unknown case or invalid ratio format: {case_name}") from exc


def case_num_wavelengths(case_name: str) -> int:
    nx_signal = int(np.round((TOTAL_COEFFS * parse_shape_ratio(case_name)) ** 0.25))
    return int(np.round(TOTAL_COEFFS / (nx_signal * nx_signal)))


def case_band(case_name: str) -> tuple[float, float]:
    """(min, max) wavelength of the case: N_lambda bands at the fixed spacing, centred."""
    if ARGS.wavelength_min_um is not None:
        return float(ARGS.wavelength_min_um), float(ARGS.wavelength_max_um)
    half = 0.5 * (case_num_wavelengths(case_name) - 1) * BAND_SPACING_UM
    # rounded so the paper's bands come out as exactly 1.0/1.7, 1.28/1.42 and 1.35
    return round(BAND_CENTER_UM - half, 9), round(BAND_CENTER_UM + half, 9)


def set_case_band(case_name: str) -> None:
    """Make the case's band the one every band-dependent function uses."""
    global WAVELENGTH_MIN_UM, WAVELENGTH_MAX_UM
    WAVELENGTH_MIN_UM, WAVELENGTH_MAX_UM = case_band(case_name)
    if PARAMETERIZATION == "lorentzian" and not (
        0.0 < LORENTZIAN_CENTER_RANGE_UM[0] <= WAVELENGTH_MIN_UM
        and WAVELENGTH_MAX_UM <= LORENTZIAN_CENTER_RANGE_UM[1]
    ):
        raise ValueError(
            "lorentzian-center-range-um must contain the signal band "
            f"[{WAVELENGTH_MIN_UM}, {WAVELENGTH_MAX_UM}] um; got {LORENTZIAN_CENTER_RANGE_UM}"
        )


def get_case_config(case_name: str, z_distance_um: float) -> dict[str, object]:
    shape_ratio = parse_shape_ratio(case_name)
    nx_signal = int(np.round((TOTAL_COEFFS * shape_ratio) ** 0.25))
    ny_signal = nx_signal
    nlam_signal = int(np.round(TOTAL_COEFFS / (nx_signal * ny_signal)))
    if nx_signal <= 0 or ny_signal <= 0 or nlam_signal <= 0:
        raise ValueError(f"invalid signal shape for case={case_name!r}")
    if nx_signal * ny_signal * nlam_signal != TOTAL_COEFFS:
        raise ValueError(
            f"case={case_name!r} produced {nx_signal}x{ny_signal}x{nlam_signal} "
            f"!= {TOTAL_COEFFS} total coefficients"
        )
    if SENSOR_SIZE_PX % nx_signal != 0 or SENSOR_SIZE_PX % ny_signal != 0:
        raise ValueError(
            "sensor-size-px must be divisible by the inferred signal grid; "
            f"got sensor={SENSOR_SIZE_PX}, signal=({ny_signal}, {nx_signal})"
        )

    wavelengths_um = np.linspace(
        WAVELENGTH_MIN_UM,
        WAVELENGTH_MAX_UM,
        nlam_signal,
        dtype=np.float32,
    )
    return {
        "case_name": case_name,
        "shape_ratio": shape_ratio,
        "distance_um": float(z_distance_um),
        "signal_shape": (nlam_signal, ny_signal, nx_signal),
        "wavelengths_um": wavelengths_um,
        "num_coeffs": TOTAL_COEFFS,
    }


def calculate_effective_rank(
    singular_values: np.ndarray,
    *,
    threshold_factor: float,
) -> int:
    if singular_values.size == 0:
        return 0
    cutoff = float(singular_values[0]) * threshold_factor
    return int(np.sum(singular_values > cutoff))


def dct_cube_from_coeffs(
    coeff_vec: jax.Array,
    *,
    signal_shape: tuple[int, int, int],
) -> jax.Array:
    coeff_cube = coeff_vec.reshape(signal_shape)
    return jsp_fft.idctn(coeff_cube, axes=(0, 1, 2), norm="ortho").astype(jnp.float32)


def upsample_scene_cube(
    scene_cube: jax.Array,
    *,
    sensor_size_px: int,
) -> jax.Array:
    """Distribute each coarse spatial-bin power uniformly over detector pixels."""
    num_wavelengths, ny_signal, nx_signal = scene_cube.shape
    if sensor_size_px % ny_signal != 0 or sensor_size_px % nx_signal != 0:
        raise ValueError(
            f"cannot upsample signal shape {(num_wavelengths, ny_signal, nx_signal)} "
            f"onto sensor grid {sensor_size_px}x{sensor_size_px}"
        )
    repeat_y = sensor_size_px // ny_signal
    repeat_x = sensor_size_px // nx_signal
    fine_scene = jnp.repeat(
        jnp.repeat(scene_cube, repeat_y, axis=1),
        repeat_x,
        axis=2,
    ).astype(jnp.float32)
    block_area = repeat_y * repeat_x
    return fine_scene / jnp.asarray(block_area, dtype=fine_scene.dtype)


def build_scene_stack(
    *,
    signal_shape: tuple[int, int, int],
    sensor_size_px: int,
) -> jax.Array:
    n_coeffs = int(np.prod(signal_shape))
    basis = jnp.eye(n_coeffs, dtype=jnp.float32)

    def coeff_to_scene(coeff_vec: jax.Array) -> jax.Array:
        lowres_scene = dct_cube_from_coeffs(coeff_vec, signal_shape=signal_shape)
        return upsample_scene_cube(
            lowres_scene,
            sensor_size_px=sensor_size_px,
        )

    scene_batch = jax.vmap(coeff_to_scene)(basis)
    return jnp.moveaxis(scene_batch, 0, -1)


def build_sensing_matrix(
    measurement_op: fx.LinearOperator,
    *,
    scene_stack: jax.Array,
    sensor_size_px: int,
) -> jax.Array:
    sensed_stack = measurement_op.matmat(scene_stack)
    # Each wavelength channel already represents integrated bin power; sum bins
    # with unit weights rather than applying an L2 spectral renormalization.
    image = jnp.sum(sensed_stack, axis=0).reshape((sensor_size_px, sensor_size_px, -1))
    if SENSOR_BIN > 1:  # detector pixels collect the summed power of BIN x BIN sub-pixels
        n = sensor_size_px // SENSOR_BIN
        image = image.reshape((n, SENSOR_BIN, n, SENSOR_BIN, -1)).sum(axis=(1, 3))
    return image.reshape((image.shape[0] * image.shape[1], -1))


def mutual_information_loss(
    sensing_matrix: jax.Array,
    *,
    prior_variance: float,
    optimization_rank: int,
) -> jax.Array:
    singular_values = jnp.linalg.svd(sensing_matrix, full_matrices=False, compute_uv=False)
    singular_values = singular_values[:optimization_rank]
    return -jnp.sum(jnp.log1p(prior_variance * jnp.square(singular_values)))


def make_run_stem(case_name: str, z_distance_um: float) -> str:
    safe_case = case_name.replace(" ", "_").replace("/", "_div_")
    return f"case_{safe_case}_z{z_distance_um:.1f}"


def bounded_complex_full_params(
    raw_params: dict[str, jax.Array],
) -> tuple[jax.Array, jax.Array]:
    amplitude_map = jax.nn.sigmoid(jnp.asarray(raw_params["raw_amplitude"], dtype=jnp.float32))
    phase_map_rad = jnp.asarray(raw_params["phase_map_rad"], dtype=jnp.float32)
    return amplitude_map, phase_map_rad


# --- Lorentzian resonator model -------------------------------------------
#
# Frequencies are expressed as wavenumbers nu = 1 / lambda (1/um), which are
# proportional to angular frequency, so Q = nu_j / (2 gamma_j) is unchanged.
#
# fouriax propagates with exp(+i k z), i.e. the exp(-i omega t) time
# convention. A causal response then has its poles in the lower half of the
# complex frequency plane. Each resonance is the Huygens-metasurface factor of
# Decker et al., Adv. Opt. Mater. 3, 813 (2015), Eq. (1), with coincident
# electric and magnetic resonances (omega_e0 = omega_m0, gamma_e = gamma_m):
#
#     r_j(nu) = 1 + 4 i gamma_r nu / (nu_j^2 - nu^2 - 2 i gamma nu),  gamma = gamma_r + gamma_nr
#
# Every term scales as nu^2, so it is unchanged in wavenumber units. Its poles
# nu = -i gamma +- sqrt(nu_j^2 - gamma^2) lie in the lower half plane; on
# resonance r_j = -(1 - 2 eta) with eta = gamma_nr / gamma; |r_j| <= 1, with
# |r_j| = 1 (all-pass, 2 pi phase winding) when gamma_nr = 0.


def lorentzian_band_wavenumbers() -> tuple[float, float]:
    """Return the allowed (min, max) resonance wavenumber in 1/um.

    The centre window (default: the signal band) widened by the band margin on each side.
    """
    lam_lo, lam_hi = LORENTZIAN_CENTER_RANGE_UM
    nu_lo = 1.0 / lam_hi
    nu_hi = 1.0 / lam_lo
    margin = LORENTZIAN_BAND_MARGIN * (nu_hi - nu_lo)
    return nu_lo - margin, nu_hi + margin


def bounded_lorentzian_params(
    raw_params: dict[str, jax.Array],
) -> dict[str, jax.Array]:
    """Map unconstrained parameters to physical resonance parameters.

    Returns the background phase (H, W), resonance wavenumbers nu_j (P, H, W),
    loaded quality factors Q_j (P, H, W, log-uniform between the bounds) and
    the non-radiative loss fraction eta_j = gamma_nr / gamma (P, H, W; zero
    when the model is lossless).
    """
    nu_min, nu_max = lorentzian_band_wavenumbers()
    center_nu = nu_min + (nu_max - nu_min) * jax.nn.sigmoid(raw_params["raw_center"])
    log_q_min = np.log(LORENTZIAN_Q_MIN)
    log_q_max = np.log(LORENTZIAN_Q_MAX)
    quality = jnp.exp(log_q_min + (log_q_max - log_q_min) * jax.nn.sigmoid(raw_params["raw_q"]))
    if "raw_loss" in raw_params:
        loss_fraction = jax.nn.sigmoid(raw_params["raw_loss"])
    else:
        loss_fraction = jnp.zeros_like(quality)
    return {
        "background_phase_rad": jnp.asarray(raw_params["background_phase_rad"], dtype=jnp.float32),
        "center_wavenumber_per_um": center_nu.astype(jnp.float32),
        "quality_factor": quality.astype(jnp.float32),
        "loss_fraction": loss_fraction.astype(jnp.float32),
    }


def lorentzian_transmission(
    params: dict[str, jax.Array],
    wavelengths_um: jax.Array,
) -> jax.Array:
    """Complex transmission t(lambda, y, x) of the bounded Lorentzian model."""
    nu = (1.0 / jnp.asarray(wavelengths_um, dtype=jnp.float32))[:, None, None, None]
    nu_j = params["center_wavenumber_per_um"][None]
    gamma = nu_j / (2.0 * params["quality_factor"][None])
    gamma_nr = params["loss_fraction"][None] * gamma
    gamma_r = gamma - gamma_nr
    factors = 1.0 + 4j * gamma_r * nu / (nu_j**2 - nu**2 - 2j * gamma * nu)
    resonant = jnp.prod(factors, axis=1)  # (lambda, H, W)
    background = jnp.exp(1j * params["background_phase_rad"])[None]
    return (background * resonant).astype(jnp.complex64)


def init_lorentzian_params(
    key: jax.Array,
    *,
    num_poles: int,
    size_px: int,
    lossy: bool,
) -> dict[str, jax.Array]:
    """Poles spread evenly across the band (not the margin), Q at the log-midpoint."""
    nu_min, nu_max = lorentzian_band_wavenumbers()
    band_lo, band_hi = 1.0 / WAVELENGTH_MAX_UM, 1.0 / WAVELENGTH_MIN_UM
    targets = band_lo + (np.arange(num_poles) + 0.5) / num_poles * (band_hi - band_lo)
    frac = (targets - nu_min) / (nu_max - nu_min)
    center_logit = np.log(frac / (1.0 - frac)).astype(np.float32)
    shape = (num_poles, size_px, size_px)
    k_bg, k_c, k_q, k_l = jax.random.split(key, 4)
    params = {
        "background_phase_rad": 0.05
        * jax.random.normal(k_bg, (size_px, size_px), dtype=jnp.float32),
        "raw_center": jnp.asarray(center_logit)[:, None, None]
        + 0.05 * jax.random.normal(k_c, shape, dtype=jnp.float32),
        "raw_q": 0.05 * jax.random.normal(k_q, shape, dtype=jnp.float32),
    }
    if lossy:
        # eta = sigmoid(-2) ~ 0.12: mostly radiative, well under-coupled.
        params["raw_loss"] = -2.0 + 0.05 * jax.random.normal(k_l, shape, dtype=jnp.float32)
    return params


@dataclass(frozen=True)
class ComplexTransmissionMask(fx.OpticalLayer):
    """Multiply a scalar spatial field by a per-wavelength complex map (lambda, H, W)."""

    transmission: jax.Array

    def forward(self, field: fx.Field) -> fx.Field:
        self.validate_for(field)
        if field.domain != "spatial":
            raise ValueError("ComplexTransmissionMask requires a spatial-domain field")
        expected = (field.spectrum.size, field.grid.ny, field.grid.nx)
        if tuple(self.transmission.shape) != expected:
            raise ValueError(
                f"transmission shape {tuple(self.transmission.shape)} != {expected}"
            )
        return fx.Field(
            data=field.data * self.transmission.astype(field.data.dtype),
            grid=field.grid,
            spectrum=field.spectrum,
            polarization_mode=field.polarization_mode,
            domain=field.domain,
            kx_pixel_size_cyc_per_um=field.kx_pixel_size_cyc_per_um,
            ky_pixel_size_cyc_per_um=field.ky_pixel_size_cyc_per_um,
        )


def lorentzian_pole_diagnostics(bounded: dict[str, np.ndarray]) -> dict[str, float]:
    """Fractions of poles pinned at bounds, out of band, or merged with another pole."""
    nu_min, nu_max = lorentzian_band_wavenumbers()
    band_lo, band_hi = 1.0 / WAVELENGTH_MAX_UM, 1.0 / WAVELENGTH_MIN_UM
    nu = np.asarray(bounded["center_wavenumber_per_um"], dtype=np.float64)
    q = np.asarray(bounded["quality_factor"], dtype=np.float64)
    span = nu_max - nu_min
    log_span = np.log(LORENTZIAN_Q_MAX / LORENTZIAN_Q_MIN)
    tol = 0.01
    diagnostics = {
        "frac_center_at_bound": float(
            np.mean((nu - nu_min < tol * span) | (nu_max - nu < tol * span))
        ),
        "frac_center_out_of_band": float(np.mean((nu < band_lo) | (nu > band_hi))),
        "frac_q_at_min": float(np.mean(np.log(q / LORENTZIAN_Q_MIN) < tol * log_span)),
        "frac_q_at_max": float(np.mean(np.log(LORENTZIAN_Q_MAX / q) < tol * log_span)),
        "median_q": float(np.median(q)),
        "median_loss_fraction": float(np.median(bounded["loss_fraction"])),
    }
    if nu.shape[0] > 1:
        # Merged: two poles of one pixel closer than the wider of their half-widths.
        gamma = nu / (2.0 * q)
        merged = np.zeros(nu.shape[1:], dtype=bool)
        for a in range(nu.shape[0]):
            for b in range(a + 1, nu.shape[0]):
                merged |= np.abs(nu[a] - nu[b]) < np.maximum(gamma[a], gamma[b])
        diagnostics["frac_pixels_with_merged_poles"] = float(np.mean(merged))
    return diagnostics


def lens_phase_rad(
    x_um: jax.Array, y_um: jax.Array, *, focal_um: float, wavelength_um: float
) -> jax.Array:
    """Converging lens phase focused on the axis at distance focal_um (fouriax exp(+ikz))."""
    r2 = jnp.square(x_um) + jnp.square(y_um)
    return -(2.0 * jnp.pi / wavelength_um) * (jnp.sqrt(r2 + focal_um**2) - focal_um)


def closest_library_widths(
    library: fx.MetaAtomLibrary,
    target_phase_rad: jax.Array,
    *,
    wavelength_um: float,
    num_candidates: int = 1101,
) -> jax.Array:
    """Per pixel, the library side length whose transmission at wavelength_um is closest
    (in the complex plane) to exp(i * target_phase)."""
    side_axis = library.parameter_axes[0]
    candidates = jnp.linspace(side_axis[0], side_axis[-1], num_candidates)
    t = library.interpolate_complex(candidates[:, None], jnp.asarray([wavelength_um]))[:, 0]
    target = jnp.exp(1j * target_phase_rad)
    distance = jnp.abs(target[..., None] - t)
    return candidates[jnp.argmin(distance, axis=-1)]


def width_to_raw(widths: jax.Array, low: float, high: float) -> jax.Array:
    """Inverse of MetaAtomInterpolationLayer's sigmoid bound (clipped off the bounds)."""
    frac = jnp.clip((widths - low) / (high - low), 1e-3, 1.0 - 1e-3)
    return jnp.log(frac / (1.0 - frac)).astype(jnp.float32)


def run_optimization_and_svd(
    *,
    case_name: str,
    z_distance_um: float,
    library: fx.MetaAtomLibrary | None,
    save_dir: Path | None,
) -> dict[str, object]:
    config = get_case_config(case_name, z_distance_um)
    signal_shape = config["signal_shape"]
    if not isinstance(signal_shape, tuple):
        raise TypeError("signal_shape must be a tuple")
    wavelengths_um = jnp.asarray(config["wavelengths_um"], dtype=jnp.float32)
    if PARAMETERIZATION == "meta_atom":
        if library is None:
            raise ValueError("meta_atom parametrization requires a meta-atom library")
        if (
            float(jnp.min(wavelengths_um)) < float(jnp.min(library.wavelengths_um))
            or float(jnp.max(wavelengths_um)) > float(jnp.max(library.wavelengths_um))
        ):
            raise ValueError(
                "requested wavelengths fall outside the square-pillar library range: "
                f"requested=({float(jnp.min(wavelengths_um)):.3f}, "
                f"{float(jnp.max(wavelengths_um)):.3f}) um, "
                f"library=({float(jnp.min(library.wavelengths_um)):.3f}, "
                f"{float(jnp.max(library.wavelengths_um)):.3f}) um"
            )

    spectrum = fx.Spectrum.from_array(wavelengths_um)
    optical_grid = fx.Grid.from_extent(
        nx=META_SIZE_PX,
        ny=META_SIZE_PX,
        dx_um=META_DX_UM,
        dy_um=META_DX_UM,
    )
    sensor_grid = fx.Grid.from_extent(
        nx=SENSOR_SIZE_PX,
        ny=SENSOR_SIZE_PX,
        dx_um=SENSOR_DX_UM,
        dy_um=SENSOR_DX_UM,
    )
    # With --samples-per-cell the planner fixes the refinement and pads by 2 to a
    # fast size of matching parity (a power of two for even META_SIZE_PX * spc).
    propagator = fx.plan_propagation(
        mode=PROPAGATION_MODE,
        grid=optical_grid,
        spectrum=spectrum,
        distance_um=float(z_distance_um),
        nyquist_factor=NYQUIST_FACTOR,
        samples_per_cell=SAMPLES_PER_CELL,
        input_sampling=MASK_RESAMPLE,
    )
    conv_template = fx.Intensity.zeros(grid=optical_grid, spectrum=spectrum)
    psf_field_template = fx.Field.plane_wave(grid=optical_grid, spectrum=spectrum)
    scene_stack = build_scene_stack(
        signal_shape=signal_shape,
        sensor_size_px=SENSOR_SIZE_PX,
    )

    if PARAMETERIZATION == "meta_atom":
        assert library is not None
        side_axis = library.parameter_axes[0]
        min_bounds = jnp.array([side_axis[0]], dtype=jnp.float32)
        max_bounds = jnp.array([side_axis[-1]], dtype=jnp.float32)

        def build_optical_layer(raw_params: jax.Array) -> fx.MetaAtomInterpolationLayer:
            return fx.MetaAtomInterpolationLayer(
                library=library,
                raw_geometry_params=raw_params,
                min_geometry_params=min_bounds,
                max_geometry_params=max_bounds,
            )

        init_key = jax.random.PRNGKey(SEED)
        init_params: jax.Array | dict[str, jax.Array] = 0.05 * jax.random.normal(
            init_key,
            (META_SIZE_PX, META_SIZE_PX),
            dtype=jnp.float32,
        )
    elif PARAMETERIZATION == "lorentzian":

        def build_optical_layer(raw_params: dict[str, jax.Array]) -> ComplexTransmissionMask:
            bounded = bounded_lorentzian_params(raw_params)
            return ComplexTransmissionMask(
                transmission=lorentzian_transmission(bounded, wavelengths_um),
            )

        init_params = init_lorentzian_params(
            jax.random.PRNGKey(SEED),
            num_poles=LORENTZIAN_POLES,
            size_px=META_SIZE_PX,
            lossy=LORENTZIAN_LOSSY,
        )
    else:
        num_wavelengths = int(signal_shape[0])
        amp_key, phase_key = jax.random.split(jax.random.PRNGKey(SEED))

        def build_optical_layer(raw_params: dict[str, jax.Array]) -> fx.ComplexMask:
            amplitude_map, phase_map_rad = bounded_complex_full_params(raw_params)
            return fx.ComplexMask(
                amplitude_map=amplitude_map,
                phase_map_rad=phase_map_rad,
            )

        init_params = {
            "raw_amplitude": 0.05
            * jax.random.normal(
                amp_key,
                (num_wavelengths, META_SIZE_PX, META_SIZE_PX),
                dtype=jnp.float32,
            ),
            "phase_map_rad": 0.05
            * jax.random.normal(
                phase_key,
                (num_wavelengths, META_SIZE_PX, META_SIZE_PX),
                dtype=jnp.float32,
            ),
        }

    if INIT_MODE in ("lens", "flat"):
        lens_wavelength_um = 0.5 * (WAVELENGTH_MIN_UM + WAVELENGTH_MAX_UM)
        x_um, y_um = optical_grid.spatial_grid()
        if INIT_MODE == "lens":
            phase = lens_phase_rad(
                x_um, y_um, focal_um=float(z_distance_um), wavelength_um=lens_wavelength_um
            ).astype(jnp.float32)
        else:
            phase = jnp.zeros_like(x_um, dtype=jnp.float32)
        if INIT_PHASE_NOISE_RAD > 0.0:
            # Same perturbation for every model at a given seed (key independent of the
            # model-specific random initializations above).
            noise_key = jax.random.fold_in(jax.random.PRNGKey(SEED), 7919)
            phase = phase + INIT_PHASE_NOISE_RAD * jax.random.normal(
                noise_key, phase.shape, dtype=jnp.float32
            )
        if PARAMETERIZATION == "meta_atom":
            assert library is not None
            widths = closest_library_widths(library, phase, wavelength_um=lens_wavelength_um)
            init_params = width_to_raw(
                widths, float(library.parameter_axes[0][0]), float(library.parameter_axes[0][-1])
            )
        elif PARAMETERIZATION == "lorentzian":
            init_params = dict(init_params)
            init_params["background_phase_rad"] = phase
        else:
            init_params = {
                # sigmoid(3) = 0.95: near full transmission but still trainable.
                "raw_amplitude": jnp.full_like(init_params["raw_amplitude"], 3.0),
                "phase_map_rad": jnp.broadcast_to(phase, init_params["phase_map_rad"].shape),
            }
        if INIT_MODE == "lens":
            print(f"init=lens at {lens_wavelength_um:.4f} um, focus on axis at z={z_distance_um:g} um")
        else:
            print(f"init=flat (uniform phase 0 at {lens_wavelength_um:.4f} um)")

    def build_incoherent_imager(
        raw_params: jax.Array | dict[str, jax.Array],
    ) -> fx.PSFImager:
        return fx.PSFImager.for_far_field(
            optical_layer=build_optical_layer(raw_params),
            propagator=propagator,
            output_distance_um=float(z_distance_um),
            mode="psf",
        )

    def sensing_matrix_from_params(raw_params: jax.Array | dict[str, jax.Array]) -> jax.Array:
        # conv_grid requests area-overlap integration of the optical-grid PSF
        # onto detector pixels; the resulting convolution uses detector area.
        measurement_op = build_incoherent_imager(raw_params).linear_operator(
            conv_template,
            cache=CACHE_MODE,
            flatten=False,
            conv_grid=sensor_grid,
        )
        return build_sensing_matrix(
            measurement_op,
            scene_stack=scene_stack,
            sensor_size_px=SENSOR_SIZE_PX,
        )

    def loss_fn(raw_params: jax.Array | dict[str, jax.Array]) -> jax.Array:
        a_matrix = sensing_matrix_from_params(raw_params)
        return mutual_information_loss(
            a_matrix,
            prior_variance=PRIOR_VARIANCE,
            optimization_rank=OPTIMIZATION_RANK,
        )

    optimizer = optax.adam(LR)

    print(f"--- case={case_name} z_um={z_distance_um:.1f} ---")
    print(f"parametrization={PARAMETERIZATION}")
    if PARAMETERIZATION == "lorentzian":
        print(
            f"lorentzian: poles={LORENTZIAN_POLES} Q=[{LORENTZIAN_Q_MIN:g}, "
            f"{LORENTZIAN_Q_MAX:g}] lossy={LORENTZIAN_LOSSY} "
            f"band_margin={LORENTZIAN_BAND_MARGIN:g}"
        )
    print(f"optimization_rank={OPTIMIZATION_RANK}")
    print(
        "signal_shape="
        f"{signal_shape[2]}x{signal_shape[1]}x{signal_shape[0]} "
        f"(nx, ny, nlam)"
    )
    print(f"wavelengths_um={np.asarray(wavelengths_um)}")

    def on_step(step: int, loss: float) -> None:
        if step % LOG_EVERY == 0 or step == ITERATIONS - 1:
            print(f"step={step:03d} loss={loss:.6f}")

    transmitted_power = None
    if EVAL_FROM_NPZ is not None:
        with np.load(EVAL_FROM_NPZ) as data:
            if PARAMETERIZATION == "meta_atom":
                init_params = jnp.asarray(data["optimized_params"], dtype=jnp.float32)
            elif PARAMETERIZATION == "lorentzian":
                init_params = {
                    key: jnp.asarray(data[f"optimized_{key}"], dtype=jnp.float32)
                    for key in init_params
                }
            else:
                amplitude = np.clip(np.asarray(data["optimized_amplitude_map"], np.float64), 1e-6, 1 - 1e-6)
                init_params = {
                    "raw_amplitude": jnp.asarray(np.log(amplitude / (1 - amplitude)), jnp.float32),
                    "phase_map_rad": jnp.asarray(data["optimized_phase_map_rad"], jnp.float32),
                }
        # Transmitted power relative to the incident plane wave over the aperture, on
        # the optical grid (cell mask). Cell sampling keeps it exactly on the
        # propagation grid (fouriax 0.2 tests); bilinear sampling loses some.
        after_mask = build_optical_layer(init_params).forward(psf_field_template)
        incident = jnp.sum(jnp.abs(psf_field_template.data) ** 2, axis=(-2, -1)) * META_DX_UM**2
        cell_power = jnp.sum(jnp.abs(after_mask.data) ** 2, axis=(-2, -1)) * META_DX_UM**2
        transmitted_power = {
            "cell_mask": np.asarray(cell_power / incident, dtype=np.float32),
        }
        loss = float(jax.jit(loss_fn)(init_params))
        print(f"eval-only: loss={loss:.6f} from {EVAL_FROM_NPZ}")
        result = SimpleNamespace(
            best_params=init_params,
            best_step=0,
            best_loss=loss,
            final_loss=loss,
            loss_history=[loss],
        )
    else:
        result = fx.optim.optimize(
            init_params=init_params,
            loss_fn=loss_fn,
            optimizer=optimizer,
            steps=ITERATIONS,
            jit=JIT,
            on_step=on_step,
        )

    optimized_params = result.best_params
    optimized_imager = build_incoherent_imager(optimized_params)
    optimized_measurement_op = optimized_imager.linear_operator(
        conv_template,
        cache=CACHE_MODE,
        flatten=False,
        conv_grid=sensor_grid,
    )
    sensing_matrix = build_sensing_matrix(
        optimized_measurement_op,
        scene_stack=scene_stack,
        sensor_size_px=SENSOR_SIZE_PX,
    )
    singular_values = np.asarray(
        jnp.linalg.svd(sensing_matrix, full_matrices=False, compute_uv=False),
        dtype=np.float32,
    )
    sigma_max = float(singular_values[0]) if singular_values.size else 0.0
    effective_rank = calculate_effective_rank(
        singular_values,
        threshold_factor=RANK_THRESHOLD_FACTOR,
    )

    optimized_field_psf = np.asarray(
        optimized_imager.build_psf(psf_field_template).data.astype(jnp.float32)
    )
    # Mean over band pairs of the cosine overlap of the field PSFs (Table II).
    if optimized_field_psf.shape[0] > 1:
        unit = optimized_field_psf.reshape(optimized_field_psf.shape[0], -1).astype(np.float64)
        unit /= np.linalg.norm(unit, axis=1, keepdims=True)
        mean_band_psf_overlap = float(
            (unit @ unit.T)[np.triu_indices(unit.shape[0], 1)].mean()
        )
    else:
        mean_band_psf_overlap = None
    d_opt_score = float(
        fx.analysis.d_optimality(
            sensing_matrix.T @ sensing_matrix,
            prior_covariance=PRIOR_VARIANCE,
        )
    )

    planned = getattr(propagator, "precomputed_grid", None)
    run_record = {
        "case_name": case_name,
        "distance_um": float(z_distance_um),
        "propagation": PROPAGATION_MODE,
        "propagation_grid": (
            None
            if planned is None
            else {"nx": int(planned.nx), "ny": int(planned.ny), "dx_um": float(planned.dx_um)}
        ),
        "nyquist_factor": None if SAMPLES_PER_CELL is not None else NYQUIST_FACTOR,
        "samples_per_cell": (
            None if planned is None else float(META_DX_UM / planned.dx_um)
        ),
        "z_crit_um": (
            None
            if planned is None
            else float(fx.optics.critical_distance_um(grid=planned, spectrum=spectrum))
        ),
        "signal_shape": list(signal_shape),
        "wavelengths_um": np.asarray(wavelengths_um, dtype=np.float32).tolist(),
        "parameterization": PARAMETERIZATION,
        "optimization_rank": int(OPTIMIZATION_RANK),
        "best_step": int(result.best_step),
        "best_loss": float(result.best_loss),
        "final_loss": float(result.final_loss),
        "d_opt_score": d_opt_score,
        "mean_band_psf_overlap": mean_band_psf_overlap,
        "effective_rank": int(effective_rank),
        "sigma_max": sigma_max,
        "singular_values": singular_values,
        "optimized_field_psf": optimized_field_psf,
        "loss_history": np.asarray(result.loss_history, dtype=np.float32),
    }

    save_payload: dict[str, np.ndarray] = {
        "case_name": np.asarray(case_name),
        "distance_um": np.asarray(float(z_distance_um), dtype=np.float32),
        "signal_shape": np.asarray(signal_shape, dtype=np.int32),
        "wavelengths_um": np.asarray(wavelengths_um, dtype=np.float32),
        "parameterization": np.asarray(PARAMETERIZATION),
        "optimization_rank": np.asarray(OPTIMIZATION_RANK, dtype=np.int32),
        "operator_normalization": np.asarray(OPERATOR_NORMALIZATION),
        "psf_resampling_method": np.asarray(PSF_RESAMPLING_METHOD),
        "prior_variance": np.asarray(PRIOR_VARIANCE, dtype=np.float32),
        "sigma_alpha": np.asarray(
            np.nan if SIGMA_ALPHA is None else SIGMA_ALPHA, dtype=np.float32
        ),
        "sigma_epsilon": np.asarray(
            np.nan if SIGMA_EPSILON is None else SIGMA_EPSILON, dtype=np.float32
        ),
        "singular_values": singular_values,
        "effective_rank": np.asarray(effective_rank, dtype=np.int32),
        "sigma_max": np.asarray(sigma_max, dtype=np.float32),
        "optimized_field_psf": optimized_field_psf,
        "loss_history": np.asarray(result.loss_history, dtype=np.float32),
    }

    if PARAMETERIZATION == "meta_atom":
        bounded_side_map = np.asarray(
            build_optical_layer(optimized_params).bounded_geometry_params()[0],
            dtype=np.float32,
        )
        run_record["optimized_params"] = np.asarray(optimized_params, dtype=np.float32)
        run_record["optimized_side_map_um"] = bounded_side_map
        save_payload["optimized_params"] = np.asarray(optimized_params, dtype=np.float32)
        save_payload["optimized_side_map_um"] = bounded_side_map
    elif PARAMETERIZATION == "lorentzian":
        bounded = {
            k: np.asarray(v, dtype=np.float32)
            for k, v in bounded_lorentzian_params(optimized_params).items()
        }
        transmission = np.asarray(
            lorentzian_transmission(bounded_lorentzian_params(optimized_params), wavelengths_um)
        )
        max_abs_t = float(np.max(np.abs(transmission)))
        diagnostics = lorentzian_pole_diagnostics(bounded)
        diagnostics["max_abs_transmission"] = max_abs_t
        print(f"lorentzian diagnostics: {diagnostics}")
        if max_abs_t > 1.0 + 1e-5:
            raise RuntimeError(f"Lorentzian model not passive: max|t| = {max_abs_t}")
        run_record["lorentzian_diagnostics"] = diagnostics
        for key, value in bounded.items():
            run_record[key] = value
            save_payload[key] = value
        for key, value in optimized_params.items():
            save_payload[f"optimized_{key}"] = np.asarray(value, dtype=np.float32)
        save_payload["lorentzian_poles"] = np.asarray(LORENTZIAN_POLES, dtype=np.int32)
        save_payload["lorentzian_q_bounds"] = np.asarray(
            [LORENTZIAN_Q_MIN, LORENTZIAN_Q_MAX], dtype=np.float32
        )
        save_payload["lorentzian_center_bounds_per_um"] = np.asarray(
            lorentzian_band_wavenumbers(), dtype=np.float32
        )
        save_payload["lorentzian_lossy"] = np.asarray(LORENTZIAN_LOSSY)
        save_payload["lorentzian_form"] = np.asarray("decker")
    else:
        amplitude_map, phase_map_rad = bounded_complex_full_params(optimized_params)
        optimized_amplitude_map = np.asarray(amplitude_map, dtype=np.float32)
        optimized_phase_map_rad = np.asarray(phase_map_rad, dtype=np.float32)
        run_record["optimized_amplitude_map"] = optimized_amplitude_map
        run_record["optimized_phase_map_rad"] = optimized_phase_map_rad
        save_payload["optimized_amplitude_map"] = optimized_amplitude_map
        save_payload["optimized_phase_map_rad"] = optimized_phase_map_rad

    save_payload["propagation"] = np.asarray(PROPAGATION_MODE)
    save_payload["nyquist_factor"] = np.asarray(
        np.nan if SAMPLES_PER_CELL is not None else NYQUIST_FACTOR
    )
    if planned is not None:
        save_payload["samples_per_cell"] = np.asarray(float(META_DX_UM / planned.dx_um))
    save_payload["rs_kernel"] = np.asarray(RS_KERNEL)
    save_payload["seed"] = np.asarray(SEED)
    save_payload["init"] = np.asarray(INIT_MODE)
    save_payload["init_phase_noise_rad"] = np.asarray(INIT_PHASE_NOISE_RAD)
    save_payload["code_commit"] = np.asarray(CODE_COMMIT)
    save_payload["mask_resample"] = np.asarray(MASK_RESAMPLE)
    save_payload["field_restore"] = np.asarray(FIELD_RESTORE)
    if transmitted_power is not None:
        save_payload["transmitted_power_cell_mask"] = transmitted_power["cell_mask"]
    if SAVE_SENSING_MATRIX:
        save_payload["sensing_matrix"] = np.asarray(sensing_matrix, dtype=np.float32)
    if planned is not None:
        save_payload["propagation_grid_shape"] = np.asarray([planned.ny, planned.nx])
        save_payload["propagation_grid_dx_um"] = np.asarray(float(planned.dx_um))
    if save_dir is not None:
        run_path = save_dir / f"{make_run_stem(case_name, z_distance_um)}.npz"
        np.savez_compressed(run_path, **save_payload)
        print(f"saved run: {run_path}")

    return run_record


def plot_svd_evolution_all(
    *,
    z_values_um: list[float],
    cases: list[str],
    all_svd_data: np.ndarray,
    save_dir: Path,
) -> Path:
    n_plots = len(z_values_um)
    rows, cols = 5, 2
    fig, axes = plt.subplots(rows, cols, figsize=(10, 18), sharex=True, sharey=True)
    axes_flat = axes.flatten()

    for j, z_val in enumerate(z_values_um):
        ax = axes_flat[j]
        for i, case_name in enumerate(cases):
            singular_values = all_svd_data[i, j, :]
            color = CASE_COLORS.get(case_name, None)
            ax.plot(np.log10(singular_values + 1e-20), label=case_name, color=color, linewidth=1.5)
        ax.axhline(0.0, color="k", linestyle="--", linewidth=0.8, alpha=0.6)
        z_label = f"{z_val:.0f} um" if z_val < 1000 else f"{z_val / 1000:.1f} mm"
        ax.set_title(f"Z = {z_label}", fontsize=10)
        ax.grid(True, alpha=0.3)
        if j >= n_plots - cols:
            ax.set_xlabel("Index")
        if j % cols == 0:
            ax.set_ylabel("Log10(singular value)")

    for k in range(n_plots, len(axes_flat)):
        axes_flat[k].axis("off")

    if axes_flat.size > 0:
        axes_flat[0].legend(fontsize=8)

    plt.suptitle("Evolution of Information Capacity with Propagation Distance", fontsize=14)
    plt.tight_layout()
    plot_path = save_dir / "svd_evolution_all.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def plot_rank_heatmap(
    *,
    z_values_um: list[float],
    cases: list[str],
    rank_heatmap: np.ndarray,
    save_dir: Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(9, 3.5))
    image = ax.imshow(rank_heatmap, aspect="auto", cmap="viridis")
    ax.set_yticks(np.arange(len(cases)))
    ax.set_yticklabels(cases)
    ax.set_xticks(np.arange(len(z_values_um)))
    ax.set_xticklabels(
        [f"{z:.0f}" if z < 1000 else f"{z / 1000:.1f}mm" for z in z_values_um],
        rotation=45,
        ha="right",
    )
    ax.set_xlabel("Propagation Distance")
    ax.set_ylabel("Case")
    ax.set_title("Effective Rank Heatmap")
    plt.colorbar(image, ax=ax, label="Effective Rank")
    fig.tight_layout()
    plot_path = save_dir / "effective_rank_heatmap.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def build_save_dir(root: Path) -> tuple[Path, str]:
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"shape_sweep_mutual_information_{PARAMETERIZATION}"
    if PARAMETERIZATION == "lorentzian":
        tag += f"_p{LORENTZIAN_POLES}_q{LORENTZIAN_Q_MAX:g}"
        tag += "" if LORENTZIAN_LOSSY else "_lossless"
    tag += f"_seed{SEED}"
    root.mkdir(parents=True, exist_ok=True)
    # Parallel tasks can start in the same second: never share a folder.
    for attempt in range(1000):
        suffix = "" if attempt == 0 else f"_{attempt}"
        save_dir = root / f"{tag}_{timestamp}{suffix}"
        try:
            save_dir.mkdir()
            return save_dir, timestamp
        except FileExistsError:
            continue
    raise RuntimeError(f"could not create a unique save dir under {root}")


def save_sweep_outputs(
    *,
    save_dir: Path,
    timestamp: str,
    z_values_um: list[float],
    cases: list[str],
    all_svd_data: np.ndarray,
    rank_heatmap: np.ndarray,
    run_records: list[dict[str, object]],
    plot_paths: list[Path],
) -> None:
    results_npz = save_dir / f"shape_sweep_mutual_information_{timestamp}.npz"
    np.savez_compressed(
        results_npz,
        z_values=np.asarray(z_values_um, dtype=np.float32),
        cases=np.asarray(cases),
        parameterization=np.asarray(PARAMETERIZATION),
        optimization_rank=np.asarray(OPTIMIZATION_RANK, dtype=np.int32),
        operator_normalization=np.asarray(OPERATOR_NORMALIZATION),
        psf_resampling_method=np.asarray(PSF_RESAMPLING_METHOD),
        singular_values=all_svd_data,
        rank_heatmap=rank_heatmap,
        threshold_factor=np.asarray(RANK_THRESHOLD_FACTOR, dtype=np.float32),
        prior_variance=np.asarray(PRIOR_VARIANCE, dtype=np.float32),
        iterations=np.asarray(ITERATIONS, dtype=np.int32),
        lr=np.asarray(LR, dtype=np.float32),
    )

    summary = {
        "objective": "mutual_information",
        "parameterization": PARAMETERIZATION,
        "operator_normalization": OPERATOR_NORMALIZATION,
        "spectral_weight_convention": "unit_weights_for_band_integrated_bin_powers",
        "psf_resampling_method": PSF_RESAMPLING_METHOD,
        "meta_atom_npz": str(META_ATOM_NPZ),
        "cases": cases,
        "z_values_um": z_values_um,
        "total_coeffs": int(TOTAL_COEFFS),
        "meta_size_px": int(META_SIZE_PX),
        "sensor_size_px": int(SENSOR_SIZE_PX),
        "meta_dx_um": float(META_DX_UM),
        "sensor_dx_um": float(SENSOR_DX_UM),
        "wavelength_band_um": {case: list(case_band(case)) for case in cases},
        "band_center_um": BAND_CENTER_UM,
        "band_spacing_um": BAND_SPACING_UM,
        "seed": int(SEED),
        "code_commit": CODE_COMMIT,
        "rs_kernel": RS_KERNEL,
        "fouriax": FOURIAX_RELEASE,
        "propagation": PROPAGATION_MODE,
        "init": INIT_MODE,
        "init_phase_noise_rad": INIT_PHASE_NOISE_RAD,
        "mask_resample": MASK_RESAMPLE,
        "field_restore": FIELD_RESTORE,
        "samples_per_cell_requested": SAMPLES_PER_CELL,
        "sensor_bin": SENSOR_BIN,
        "detector_px": DETECTOR_PX,
        "lorentzian": (
            {
                "poles": LORENTZIAN_POLES,
                "q_min": LORENTZIAN_Q_MIN,
                "q_max": LORENTZIAN_Q_MAX,
                "band_margin": LORENTZIAN_BAND_MARGIN,
                "center_range_um": list(LORENTZIAN_CENTER_RANGE_UM),
                "lossy": LORENTZIAN_LOSSY,
                "time_convention": "exp(-i omega t); poles in lower half plane",
                "form": "decker",
            }
            if PARAMETERIZATION == "lorentzian"
            else None
        ),
        "iterations": int(ITERATIONS),
        "lr": float(LR),
        "prior_variance": float(PRIOR_VARIANCE),
        "total_input_power": float(TOTAL_INPUT_POWER),
        "signal_contrast": (
            None if SIGNAL_CONTRAST is None else float(SIGNAL_CONTRAST)
        ),
        "aggregate_noise_fraction": (
            None
            if AGGREGATE_NOISE_FRACTION is None
            else float(AGGREGATE_NOISE_FRACTION)
        ),
        "sigma_alpha": None if SIGMA_ALPHA is None else float(SIGMA_ALPHA),
        "sigma_epsilon": None if SIGMA_EPSILON is None else float(SIGMA_EPSILON),
        "optimization_rank": int(OPTIMIZATION_RANK),
        "rank_threshold_factor": float(RANK_THRESHOLD_FACTOR),
        "plot_paths": [str(path) for path in plot_paths],
        "results_npz": str(results_npz),
        "runs": [
            {
                "case_name": str(record["case_name"]),
                "distance_um": float(record["distance_um"]),
                "signal_shape": list(record["signal_shape"]),
                "best_step": int(record["best_step"]),
                "best_loss": float(record["best_loss"]),
                "final_loss": float(record["final_loss"]),
                "d_opt_score": float(record["d_opt_score"]),
                "mean_band_psf_overlap": record["mean_band_psf_overlap"],
                "effective_rank": int(record["effective_rank"]),
                "sigma_max": float(record["sigma_max"]),
                "lorentzian_diagnostics": record.get("lorentzian_diagnostics"),
                "propagation": record.get("propagation"),
                "propagation_grid": record.get("propagation_grid"),
                "nyquist_factor": record.get("nyquist_factor"),
                "samples_per_cell": record.get("samples_per_cell"),
                "z_crit_um": record.get("z_crit_um"),
            }
            for record in run_records
        ],
    }
    summary_path = save_dir / "shape_sweep_mutual_information_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"saved summary: {summary_path}")
    print(f"saved sweep npz: {results_npz}")


def load_results(load_path: Path) -> tuple[list[float], list[str], np.ndarray, np.ndarray]:
    with np.load(load_path, allow_pickle=False) as data:
        if "operator_normalization" not in data:
            raise ValueError("loaded sweep is missing operator_normalization metadata")
        normalization = str(np.asarray(data["operator_normalization"]).item())
        if normalization != OPERATOR_NORMALIZATION:
            raise ValueError(
                f"loaded results use {normalization!r}; expected {OPERATOR_NORMALIZATION!r}"
            )
        if "psf_resampling_method" not in data:
            raise ValueError("loaded sweep is missing psf_resampling_method metadata")
        resampling_method = str(np.asarray(data["psf_resampling_method"]).item())
        if resampling_method != PSF_RESAMPLING_METHOD:
            raise ValueError(
                f"loaded results use PSF resampling {resampling_method!r}; "
                f"expected {PSF_RESAMPLING_METHOD!r}"
            )
        z_values_um = [float(z) for z in np.asarray(data["z_values"]).tolist()]
        cases = [str(case) for case in np.asarray(data["cases"]).tolist()]
        all_svd_data = np.asarray(data["singular_values"], dtype=np.float32)
        rank_heatmap = np.asarray(data["rank_heatmap"], dtype=np.float32)
    return z_values_um, cases, all_svd_data, rank_heatmap


def main() -> None:
    if LOAD_RESULTS_PATH is not None:
        if not LOAD_RESULTS_PATH.exists():
            raise FileNotFoundError(f"load-results path does not exist: {LOAD_RESULTS_PATH}")
        print(f"loading results from {LOAD_RESULTS_PATH}")
        z_values_um, cases, all_svd_data, rank_heatmap = load_results(LOAD_RESULTS_PATH)
        save_dir = LOAD_RESULTS_PATH.parent
        plot_paths: list[Path] = []
        if PLOT:
            plot_paths.append(
                plot_svd_evolution_all(
                    z_values_um=z_values_um,
                    cases=cases,
                    all_svd_data=all_svd_data,
                    save_dir=save_dir,
                )
            )
            plot_paths.append(
                plot_rank_heatmap(
                    z_values_um=z_values_um,
                    cases=cases,
                    rank_heatmap=rank_heatmap,
                    save_dir=save_dir,
                )
            )
            for path in plot_paths:
                print(f"saved plot: {path}")
        return

    library = load_square_pillar_library(META_ATOM_NPZ) if PARAMETERIZATION == "meta_atom" else None
    save_dir, timestamp = build_save_dir(ARTIFACTS_ROOT)
    print("Starting propagation sweep...")
    print(f"parametrization={PARAMETERIZATION}")
    print(f"operator_normalization={OPERATOR_NORMALIZATION}")
    print(f"prior_variance={PRIOR_VARIANCE:.8g}")
    if SIGMA_ALPHA is not None and SIGMA_EPSILON is not None:
        print(f"sigma_alpha={SIGMA_ALPHA:.8g}")
        print(f"sigma_epsilon={SIGMA_EPSILON:.8g}")
    print(f"cases={CASES}")
    print(f"z_values_um={np.round(np.asarray(Z_VALUES_UM, dtype=np.float32), 3)}")
    print(f"saving results to: {save_dir}")

    n_singular = MAX_RANK
    all_svd_data = np.zeros((len(CASES), len(Z_VALUES_UM), n_singular), dtype=np.float32)
    rank_heatmap = np.zeros((len(CASES), len(Z_VALUES_UM)), dtype=np.float32)
    run_records: list[dict[str, object]] = []

    for case_index, case_name in enumerate(CASES):
        set_case_band(case_name)
        print(f"\n=== processing case={case_name} band={WAVELENGTH_MIN_UM:.4f}-"
              f"{WAVELENGTH_MAX_UM:.4f} um ===")
        for z_index, z_distance_um in enumerate(Z_VALUES_UM):
            run_record = run_optimization_and_svd(
                case_name=case_name,
                z_distance_um=z_distance_um,
                library=library,
                save_dir=save_dir,
            )
            singular_values = np.asarray(run_record["singular_values"], dtype=np.float32)
            all_svd_data[case_index, z_index, :] = singular_values[:n_singular]
            rank_heatmap[case_index, z_index] = float(run_record["effective_rank"])
            run_records.append(run_record)

    plot_paths: list[Path] = []
    if PLOT:
        plot_paths.append(
            plot_svd_evolution_all(
                z_values_um=Z_VALUES_UM,
                cases=CASES,
                all_svd_data=all_svd_data,
                save_dir=save_dir,
            )
        )
        plot_paths.append(
            plot_rank_heatmap(
                z_values_um=Z_VALUES_UM,
                cases=CASES,
                rank_heatmap=rank_heatmap,
                save_dir=save_dir,
            )
        )
        for path in plot_paths:
            print(f"saved plot: {path}")

    save_sweep_outputs(
        save_dir=save_dir,
        timestamp=timestamp,
        z_values_um=Z_VALUES_UM,
        cases=CASES,
        all_svd_data=all_svd_data,
        rank_heatmap=rank_heatmap,
        run_records=run_records,
        plot_paths=plot_paths,
    )


if __name__ == "__main__":
    main()
