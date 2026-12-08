"""RGB incoherent-imager optimization (Fig. 3(a,b) proxy designs).

- optimize a square-pillar metasurface from a 3-wavelength sweep library
- build PSFs from a plane wave at infinity
- bin those PSFs onto the sensor grid (32 x 32 pixels in the paper)
- optimize the sensor-space sensing operator for the 32 x 32 x 3 datacube

Two objective functions are exposed through the CLI:

- `d_opt`: randomized-SVD approximation to a D-optimality / information-gain
  objective on the DCT sensing operator
- `average_coherence`: blockwise average coherence computed from the
  L2-normalized sensing columns
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.scipy.fft as jsp_fft
import numpy as np
import optax

import fouriax as fx

EXPERIMENTS_ROOT = Path(__file__).resolve().parent
EXPERIMENTS_DATA_DIR = EXPERIMENTS_ROOT / "data"
EXPERIMENTS_RESULTS_DIR = EXPERIMENTS_ROOT / "artifacts" / "rgb_incoherent_imager"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sensor-space multispectral metasurface optimization in fouriax.",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "gpu"),
        default="gpu",
        help="Preferred JAX execution backend. Falls back to CPU if unavailable.",
    )
    parser.add_argument(
        "--objective",
        choices=("average_coherence", "total_coherence", "d_opt"),
        default="average_coherence",
        help="Objective to optimize for the DCT-parameterized sensor operator.",
    )
    parser.add_argument(
        "--npz-path",
        type=str,
        default=str(
            EXPERIMENTS_DATA_DIR / "meta_atoms" / "square_pillar_0p7um_cell_sweep_results.npz"
        ),
    )
    parser.add_argument(
        "--artifacts-dir",
        type=str,
        default=str(EXPERIMENTS_RESULTS_DIR),
    )
    parser.add_argument("--speed-of-light", type=float, default=299_792_458.0)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="default: the seed of the paper's design for --objective (average_coherence 2, "
        "d_opt 4; best of seeds 1-5), else 0",
    )
    parser.add_argument("--sensor-size-px", type=int, default=32)
    parser.add_argument("--sensor-dx-um", type=float, default=3.5)
    parser.add_argument("--meta-dx-um", type=float, default=0.7)
    parser.add_argument("--wavelength-min-um", type=float, default=1.0)
    parser.add_argument("--wavelength-max-um", type=float, default=1.3)
    parser.add_argument("--num-wavelengths", type=int, default=3)
    parser.add_argument("--distance-um", type=float, default=200.0)
    parser.add_argument(
        "--propagation-mode",
        choices=("asm", "rs"),
        default="rs",
        help="Spatial propagation model used to build the wavelength-dependent PSFs.",
    )
    parser.add_argument(
        "--psf-kernel",
        choices=("detector", "centred"),
        default="centred",
        help="how the PSF becomes the convolution kernel: centred (paper) = windows on "
        "whole-pixel displacements incl. zero; detector = DetectorArray pixels (earlier "
        "runs; half a pixel off for even sensor sizes)",
    )
    parser.add_argument(
        "--mask-resample",
        choices=("bilinear", "cell"),
        default="cell",
        help="pillar mask onto the propagation grid: uniform cells (paper; each grid point "
        "takes its cell's value) or bilinear (earlier runs); fouriax's input_sampling",
    )
    parser.add_argument(
        "--samples-per-cell",
        type=int,
        default=None,
        help="propagation samples per mask cell (default: fouriax's planner, the "
        "smallest odd count at or above Nyquist for --mask-resample cell)",
    )
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--no-plot", action="store_true", help="Disable plotting")

    d_opt_group = parser.add_argument_group("D-optimality objective")
    d_opt_group.add_argument(
        "--prior-variance",
        type=float,
        default=1.0,
        help="Scalar Gaussian prior variance for the D-optimality objective.",
    )
    d_opt_group.add_argument(
        "--noise-std",
        type=float,
        default=0.02,
        help=(
            "Scalar Gaussian measurement-noise standard deviation. "
            "The D-optimality Fisher matrix is scaled by 1 / noise_std**2."
        ),
    )
    d_opt_group.add_argument(
        "--rsvd-k",
        type=int,
        default=256,
        help="Explicit randomized-SVD rank. If 0, use --rsvd-k-fraction.",
    )
    d_opt_group.add_argument(
        "--rsvd-k-fraction",
        type=float,
        default=0.1,
        help="Fraction of the full coefficient count retained when --rsvd-k=0.",
    )
    d_opt_group.add_argument(
        "--rsvd-oversample",
        type=int,
        default=10,
        help="Randomized-SVD oversampling parameter.",
    )
    d_opt_group.add_argument(
        "--rsvd-power-iters",
        type=int,
        default=0,
        help="Randomized-SVD power iterations.",
    )

    coherence_group = parser.add_argument_group("Average coherence objective")
    coherence_group.add_argument(
        "--num-blocks",
        type=int,
        default=16,
        help="Number of coefficient blocks used in the average-coherence objective.",
    )
    args = parser.parse_args()
    if args.seed is None:
        args.seed = PAPER_SEEDS.get(args.objective, 0)
    return args


# Seeds of the Fig. 3 designs (best of seeds 1-5 per objective).
PAPER_SEEDS = {"average_coherence": 2, "d_opt": 4}


def _make_read_psf(sensor_array, sensor_grid, mode):
    """(imager, PSF intensity on the field grid) -> sensor-pixel power kernel (ny, nx)."""
    sensor_pixel_area_um2 = sensor_grid.dx_um * sensor_grid.dy_um
    if mode == "centred":
        # Kernel sample i covers displacements within half a pixel of
        # (i - (n - 1) // 2) * d from the calibration source, zero included
        # (fouriax PSFImager.convolution_kernel).
        def read(imager, intensity):
            kernel = imager.convolution_kernel(intensity, sensor_grid, intensity.grid)
            return kernel.data * sensor_pixel_area_um2

        return read
    return lambda _imager, intensity: sensor_array.read(intensity)


ARGS = parse_args()

import subprocess as _sp  # noqa: E402

try:
    CODE_COMMIT = _sp.run(
        ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
except Exception:  # noqa: BLE001
    CODE_COMMIT = None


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
# fouriax >= 0.2 always uses the full first RS kernel with the (1 + i/(k r)) factor.
RS_KERNEL = "full (1 + i/(k r))"
# Same as rgb_e2e_cnn.py: "cell" gives every propagation sample its cell's value
# (fouriax input_sampling="cell"); the field is returned at the cell centres.
MASK_RESAMPLE = ARGS.mask_resample
SAMPLES_PER_CELL = ARGS.samples_per_cell

OBJECTIVE = "average_coherence" if ARGS.objective == "total_coherence" else ARGS.objective
NPZ_PATH = Path(ARGS.npz_path)
ARTIFACTS_DIR = Path(ARGS.artifacts_dir)
RUN_TAG = OBJECTIVE

DEVICE = ARGS.device
SPEED_OF_LIGHT_M_PER_S = ARGS.speed_of_light
SEED = ARGS.seed
SENSOR_SIZE_PX = ARGS.sensor_size_px
SENSOR_DX_UM = ARGS.sensor_dx_um
META_DX_UM = ARGS.meta_dx_um
WAVELENGTH_MIN_UM = ARGS.wavelength_min_um
WAVELENGTH_MAX_UM = ARGS.wavelength_max_um
NUM_WAVELENGTHS = ARGS.num_wavelengths
DISTANCE_UM = ARGS.distance_um
PROPAGATION_MODE = ARGS.propagation_mode
PRIOR_VARIANCE = ARGS.prior_variance
NOISE_STD = ARGS.noise_std
RSVD_K = ARGS.rsvd_k
RSVD_K_FRACTION = ARGS.rsvd_k_fraction
RSVD_OVERSAMPLE = ARGS.rsvd_oversample
RSVD_POWER_ITERS = ARGS.rsvd_power_iters
NUM_BLOCKS = ARGS.num_blocks
LR = ARGS.lr
STEPS = ARGS.steps
LOG_EVERY = ARGS.log_every
PLOT = not ARGS.no_plot


def select_jax_device(device_name: str) -> jax.Device:
    """Resolve the requested JAX backend, falling back to CPU when needed."""
    try:
        return jax.devices(device_name)[0]
    except (RuntimeError, IndexError):
        if device_name != "cpu":
            print(f"requested JAX backend {device_name!r} is not available, falling back to CPU")
        return jax.devices("cpu")[0]


def load_square_pillar_library(npz_path: Path) -> fx.MetaAtomLibrary:
    """Load the same square-pillar LUT used by the fouriax metasurface example."""
    with np.load(npz_path) as data:
        freqs_hz = np.asarray(data["freqs"], dtype=np.float64).reshape(-1)
        side_lengths_m = np.asarray(data["side_lengths"], dtype=np.float64).reshape(-1)
        trans = np.asarray(data["trans"], dtype=np.float64)
        phase = np.asarray(data["phase"], dtype=np.float64)

    wavelengths_um = (SPEED_OF_LIGHT_M_PER_S / freqs_hz) * 1e6
    side_lengths_um = side_lengths_m * 1e6

    wav_order = np.argsort(wavelengths_um)
    side_order = np.argsort(side_lengths_um)

    wavelengths_um = wavelengths_um[wav_order]
    side_lengths_um = side_lengths_um[side_order]
    trans = trans[side_order, :][:, wav_order]
    phase = phase[side_order, :][:, wav_order]

    # The measured table contains amplitude-transmission excursions above
    # unity. Clamp them before using the LUT in a passive optical model; the
    # current fouriax MetaAtomLibrary validator enforces this condition.
    transmission_complex = np.minimum(trans, 1.0).T * np.exp(1j * phase.T)
    return fx.MetaAtomLibrary.from_complex(
        wavelengths_um=jnp.asarray(wavelengths_um, dtype=jnp.float32),
        parameter_axes=(jnp.asarray(side_lengths_um, dtype=jnp.float32),),
        transmission_complex=jnp.asarray(transmission_complex),
    )


def reciprocal_wavelength_grid(
    wavelength_min_um: float,
    wavelength_max_um: float,
    num_wavelengths: int,
) -> jnp.ndarray:
    """Wavelengths evenly spaced in frequency (1 / lambda) between the bounds."""
    return 1.0 / jnp.linspace(
        1.0 / wavelength_max_um,
        1.0 / wavelength_min_um,
        num_wavelengths,
        dtype=jnp.float32,
    )


def make_demo_sensor_object(sensor_grid: fx.Grid, num_wavelengths: int) -> jnp.ndarray:
    """Build a simple `64x64x3` sensor-space datacube for qualitative evaluation."""
    if num_wavelengths != 3:
        raise ValueError("demo object currently expects 3 wavelengths")

    x_um, y_um = sensor_grid.spatial_grid()
    r = jnp.sqrt(x_um * x_um + y_um * y_um)

    red = (r <= 18.0).astype(jnp.float32)
    green = ((jnp.abs(x_um) <= 10.0) | (jnp.abs(y_um) <= 10.0)).astype(jnp.float32)
    blue = ((r >= 28.0) & (r <= 40.0)).astype(jnp.float32)

    red = 0.05 + 0.95 * red
    green = 0.05 + 0.95 * green * jnp.exp(-((r / 70.0) ** 2))
    blue = 0.05 + 0.95 * blue
    return jnp.stack([red, green, blue], axis=0)


def make_rgb_overlap_object(sensor_grid: fx.Grid, num_wavelengths: int) -> jnp.ndarray:
    """Build a `64x64x3` RGB overlap graphic on a black background."""
    if num_wavelengths != 3:
        raise ValueError("RGB overlap object currently expects 3 wavelengths")

    x_um, y_um = sensor_grid.spatial_grid()
    width_um = sensor_grid.nx * sensor_grid.dx_um
    height_um = sensor_grid.ny * sensor_grid.dy_um
    x_norm = x_um / max(width_um / 2.0, 1e-12)
    y_norm = y_um / max(height_um / 2.0, 1e-12)

    radius = 0.5
    red_center = (0.0, 0.42)
    green_center = (-0.42, -0.32)
    blue_center = (0.42, -0.32)

    red_mask = ((x_norm - red_center[0]) ** 2 + (y_norm - red_center[1]) ** 2) <= radius**2
    green_mask = (
        (x_norm - green_center[0]) ** 2 + (y_norm - green_center[1]) ** 2
    ) <= radius**2
    blue_mask = ((x_norm - blue_center[0]) ** 2 + (y_norm - blue_center[1]) ** 2) <= radius**2

    rgb = jnp.stack(
        [
            red_mask.astype(jnp.float32),
            green_mask.astype(jnp.float32),
            blue_mask.astype(jnp.float32),
        ],
        axis=0,
    )
    return jnp.clip(rgb, 0.0, 1.0)


def render_rgb_cube(cube: np.ndarray) -> np.ndarray:
    """Map a `(3, ny, nx)` intensity cube to a displayable RGB image."""
    cube = np.asarray(cube, dtype=np.float32)
    if cube.shape[0] != 3:
        raise ValueError(f"expected 3 channels, got shape {cube.shape}")
    cube = np.clip(cube, 0.0, None)
    cube = cube / max(float(np.max(cube)), 1e-12)
    return np.moveaxis(cube, 0, -1)


def build_save_dir(root: Path, *, run_tag: str) -> tuple[Path, str]:
    """Create a timestamped output directory for one experiment run."""
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = root / f"{run_tag}_{timestamp}"
    save_dir.mkdir(parents=True, exist_ok=True)
    return save_dir, timestamp


def dct_cube_from_coeffs(
    coeff_vec: jnp.ndarray,
    *,
    num_wavelengths: int,
    sensor_size_px: int,
) -> jnp.ndarray:
    """Map flattened DCT coefficients to a sensor-space datacube."""
    coeff_cube = coeff_vec.reshape((num_wavelengths, sensor_size_px, sensor_size_px))
    return jsp_fft.idctn(coeff_cube, axes=(-2, -1), norm="ortho").astype(jnp.float32)


def coeffs_from_dct_cube(scene_cube: jnp.ndarray) -> jnp.ndarray:
    """Adjoint DCT map from a sensor-space datacube back to flattened coefficients."""
    coeff_cube = jsp_fft.dctn(scene_cube, axes=(-2, -1), norm="ortho")
    return coeff_cube.reshape(-1).astype(jnp.float32)


def build_sensing_operator(
    sensor_conv: fx.LinearOperator,
    *,
    num_wavelengths: int,
    sensor_size_px: int,
) -> fx.LinearOperator:
    """Compose the DCT coefficient map with the cached sensor-space operator."""
    in_shape = (num_wavelengths * sensor_size_px * sensor_size_px,)
    out_shape = (sensor_size_px * sensor_size_px,)

    def matvec_fn(coeff_vec: jax.Array) -> jax.Array:
        scene_cube = dct_cube_from_coeffs(
            coeff_vec,
            num_wavelengths=num_wavelengths,
            sensor_size_px=sensor_size_px,
        )
        sensed = sensor_conv.matvec(scene_cube)
        return jnp.sum(sensed, axis=0).reshape(out_shape).astype(jnp.float32)

    def rmatvec_fn(sensor_vec: jax.Array) -> jax.Array:
        sensor_plane = sensor_vec.reshape((sensor_size_px, sensor_size_px))
        scene_adj = sensor_conv.rmatvec(
            jnp.broadcast_to(sensor_plane, sensor_conv.out_shape)
        )
        return coeffs_from_dct_cube(scene_adj)

    return fx.LinearOperator(
        in_shape=in_shape,
        out_shape=out_shape,
        in_dtype=jnp.float32,
        out_dtype=jnp.float32,
        matvec_fn=matvec_fn,
        rmatvec_fn=rmatvec_fn,
    )


def build_measurement_operator_from_sensor_psf(
    psf_sensor: jnp.ndarray,
    *,
    num_wavelengths: int,
    sensor_size_px: int,
) -> fx.LinearOperator:
    """Build a sensor-space convolution operator directly from sensor-grid PSFs."""
    if psf_sensor.shape[-2:] != (sensor_size_px, sensor_size_px):
        raise ValueError(
            "sensor PSF shape mismatch: got "
            f"{psf_sensor.shape[-2:]}, expected {(sensor_size_px, sensor_size_px)}"
        )
    # DetectorArray.read returns detector-pixel power.  The raw-array
    # linear_operator_from_psf API takes an intensity kernel and applies the
    # source-pixel area when it forms the output power.
    pixel_area_um2 = SENSOR_DX_UM * SENSOR_DX_UM
    return fx.PSFImager.linear_operator_from_psf(
        psf_sensor / pixel_area_um2,
        num_wavelengths=num_wavelengths,
        cache="otf",
        flatten=False,
        pixel_area_um2=pixel_area_um2,
    )


def randomized_svd_linear_operator(
    sensing_op: fx.LinearOperator,
    *,
    omega: jax.Array,
    k: int,
    q_iter: int = 0,
) -> jnp.ndarray:
    """Randomized SVD for a matrix-free sensing operator."""
    y = sensing_op.matmat(omega)
    for _ in range(q_iter):
        y = sensing_op.matmat(sensing_op.rmatmat(y))

    q, _ = jnp.linalg.qr(y)
    b = sensing_op.rmatmat(q).T
    _, singular_values, _ = jnp.linalg.svd(b, full_matrices=False)
    return singular_values[:k]


def coefficient_blocks(
    num_coeffs: int,
    *,
    num_blocks: int,
) -> tuple[jnp.ndarray, int]:
    """Partition flattened coefficient indices into equally sized padded blocks."""
    if num_blocks <= 0:
        raise ValueError("num_blocks must be positive")
    block_size = (num_coeffs + num_blocks - 1) // num_blocks
    atom_indices = jnp.arange(num_coeffs, dtype=jnp.int32)
    padded_len = block_size * num_blocks - num_coeffs
    padded_indices = jnp.pad(atom_indices, (0, padded_len), constant_values=-1)
    return padded_indices.reshape((num_blocks, block_size)), block_size


def one_hot_blocks(blocks: jnp.ndarray, *, num_coeffs: int) -> jnp.ndarray:
    """Return dense one-hot coefficient blocks with a leading block axis."""
    valid = blocks >= 0
    safe_indices = jnp.where(valid, blocks, 0)
    block_stack = jax.nn.one_hot(safe_indices, num_classes=num_coeffs, dtype=jnp.float32)
    block_stack = jnp.moveaxis(block_stack, -1, 1)
    return block_stack * valid[:, None, :].astype(jnp.float32)


def normalize_columns(columns: jnp.ndarray) -> jnp.ndarray:
    """Apply stable L2 column normalization."""
    denom = jnp.sqrt(jnp.sum(jnp.square(jnp.abs(columns)), axis=0, keepdims=True) + 1e-18)
    return columns / denom


def average_coherence_value(
    sensing_op: fx.LinearOperator,
    *,
    num_coeffs: int,
    num_blocks: int,
) -> jnp.ndarray:
    """Blockwise average coherence over all off-diagonal sensing-column pairs."""
    blocks, _ = coefficient_blocks(num_coeffs, num_blocks=num_blocks)

    def sense_single_block(block: jnp.ndarray) -> jnp.ndarray:
        coeff_block = one_hot_blocks(block[None, :], num_coeffs=num_coeffs)[0]
        sensed = sensing_op.matmat(coeff_block)
        return normalize_columns(sensed)

    # Reduce autodiff memory by recomputing block sensing in the backward pass.
    sense_single_block = jax.checkpoint(sense_single_block)

    coherence_sum = jnp.array(0.0, dtype=jnp.float32)
    for block_i in range(num_blocks):
        cols_i = sense_single_block(blocks[block_i])
        self_gram = jnp.abs(cols_i.T @ cols_i)
        coherence_sum = coherence_sum + jnp.sum(jnp.triu(self_gram, k=1))
        for block_j in range(block_i + 1, num_blocks):
            cols_j = sense_single_block(blocks[block_j])
            cross_gram = jnp.abs(cols_i.T @ cols_j)
            coherence_sum = coherence_sum + jnp.sum(cross_gram)

    if num_coeffs < 2:
        return jnp.array(0.0, dtype=jnp.float32)
    pair_count = num_coeffs * (num_coeffs - 1) / 2.0
    return coherence_sum / jnp.asarray(pair_count, dtype=jnp.float32)


def plot_phase_psf_design(
    aperture_func_opt,
    psf_field_opt,
    psf_sensor_opt,
    side_lengths_opt,
    wvl_coords,
    loss_history=None,
    results_dir=None,
):
    """Plot optimized phase and PSF intensities for both field and sensor grids."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.gridspec import GridSpec
    from matplotlib.ticker import FormatStrFormatter

    aperture_func_opt = np.asarray(aperture_func_opt)
    psf_field_opt = np.asarray(psf_field_opt)
    psf_sensor_opt = np.asarray(psf_sensor_opt)
    wvl_coords = np.asarray(wvl_coords)
    nwvl = psf_field_opt.shape[-1]

    fig = plt.figure(figsize=(15, 9), dpi=150, layout="constrained")
    gs_main = GridSpec(1, 2, figure=fig, width_ratios=[2, 3])
    gs_left = gs_main[0].subgridspec(2, 1, height_ratios=[2, 1])
    gs_right = gs_main[1].subgridspec(3, 3)

    if side_lengths_opt is not None:
        L = np.asarray(side_lengths_opt).shape[0] * META_DX_UM
        ax_design = fig.add_subplot(gs_left[0, 0])
        ax_design.set_title("Metasurface Design", fontsize=14)
        design_im = ax_design.imshow(
            np.asarray(side_lengths_opt),
            origin="lower",
            cmap="viridis",
            extent=[-L/2, L/2, -L/2, L/2],
        )
        ax_design.set_xlabel("x [µm]")
        ax_design.set_ylabel("y [µm]")
        fig.colorbar(design_im, ax=ax_design, fraction=0.05, pad=0.04, label="Side length [um]")

    if loss_history is not None and len(loss_history) > 0:
        ax_loss = fig.add_subplot(gs_left[1, 0])
        ax_loss.set_title("Loss History", fontsize=14)
        ax_loss.plot(range(len(loss_history)), loss_history, "b-", linewidth=1.5)
        ax_loss.set_xlabel("Iteration", fontsize=10)
        ax_loss.set_ylabel("Loss", fontsize=10)
        ax_loss.grid(True, alpha=0.3)
        ax_loss.set_yscale("symlog")
        ax_loss.yaxis.set_major_formatter(FormatStrFormatter("%.2e"))

    vmin_field = float(np.min(psf_field_opt))
    vmax_field = float(np.max(psf_field_opt))
    vmin_sensor = float(np.min(psf_sensor_opt))
    vmax_sensor = float(np.max(psf_sensor_opt))

    axes_phase = []
    axes_field = []
    axes_sensor = []
    im_phase = None
    im_field = None
    im_sensor = None
    for i in range(min(nwvl, 3)):
        ax_phase = fig.add_subplot(gs_right[0, i])
        axes_phase.append(ax_phase)
        ax_phase.set_title(f"{wvl_coords[i]:.3f} µm", fontsize=10)
        im_phase = ax_phase.imshow(
            np.angle(aperture_func_opt[:, :, i]),
            vmin=-np.pi,
            vmax=np.pi,
            cmap="twilight",
        )
        ax_phase.axis("off")
        if i == 0:
            ax_phase.text(
                -0.05,
                0.5,
                "Phase",
                transform=ax_phase.transAxes,
                fontsize=11,
                rotation=90,
                va="center",
                ha="right",
            )

        if i == 0:
            colors = [(0, 0, 0), (1, 0, 0)]
            cmap_name = "black_red"
        elif i == 1:
            colors = [(0, 0, 0), (0, 1, 0)]
            cmap_name = "black_green"
        else:
            colors = [(0, 0, 0), (0, 0, 1)]
            cmap_name = "black_blue"
        rgb_cmap = LinearSegmentedColormap.from_list(cmap_name, colors, N=256)

        ax_field = fig.add_subplot(gs_right[1, i])
        axes_field.append(ax_field)
        im_field = ax_field.imshow(
            psf_field_opt[:, :, i],
            vmin=vmin_field,
            vmax=vmax_field,
            cmap=rgb_cmap,
        )
        ax_field.axis("off")
        if i == 0:
            ax_field.text(
                -0.05,
                0.5,
                "Field PSF",
                transform=ax_field.transAxes,
                fontsize=11,
                rotation=90,
                va="center",
                ha="right",
            )

        ax_sensor = fig.add_subplot(gs_right[2, i])
        axes_sensor.append(ax_sensor)
        im_sensor = ax_sensor.imshow(
            psf_sensor_opt[:, :, i],
            vmin=vmin_sensor,
            vmax=vmax_sensor,
            cmap=rgb_cmap,
        )
        ax_sensor.axis("off")
        if i == 0:
            ax_sensor.text(
                -0.05,
                0.5,
                "Sensor PSF",
                transform=ax_sensor.transAxes,
                fontsize=11,
                rotation=90,
                va="center",
                ha="right",
            )

    if im_phase is not None and im_field is not None and im_sensor is not None:
        cbar_phase = fig.colorbar(im_phase, ax=axes_phase, fraction=0.03, pad=0.015, shrink=0.88)
        cbar_phase.set_label("Phase [rad]", fontsize=9)

        cbar_field = fig.colorbar(im_field, ax=axes_field, fraction=0.03, pad=0.015, shrink=0.88)
        cbar_field.set_label("Field Intensity", fontsize=9)

        cbar_sensor = fig.colorbar(im_sensor, ax=axes_sensor, fraction=0.03, pad=0.015, shrink=0.88)
        cbar_sensor.set_label("Sensor Intensity", fontsize=9)

    plt.suptitle(
        "Metasurface Optimization Results",
        fontsize=16,
    )
    if results_dir:
        save_path = Path(results_dir) / "optimization_results.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved optimization results to: {save_path}")

    plt.close(fig)


def plot_rgb_overlap_imaging(
    input_cube,
    output_cube,
    *,
    results_dir=None,
):
    """Plot the RGB overlap object and its incoherent-imager output."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(6.0, 10.0), dpi=150)
    output_array = np.clip(np.asarray(output_cube, dtype=np.float32), 0.0, None)
    output_mono = np.sum(output_array, axis=0)

    axes[0].imshow(render_rgb_cube(np.asarray(input_cube)))
    axes[0].set_title("RGB Input", fontsize=13)
    axes[0].axis("off")

    axes[1].imshow(output_mono, cmap="gray")
    axes[1].set_title("Monochromatic Measurement", fontsize=13)
    axes[1].axis("off")

    fig.tight_layout()
    if results_dir:
        save_path = Path(results_dir) / "rgb_overlap_imaging.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved RGB overlap imaging plot to: {save_path}")

    plt.close(fig)


def main() -> None:
    if NUM_WAVELENGTHS != 3:
        raise ValueError("this port currently expects exactly 3 wavelengths")
    if PRIOR_VARIANCE <= 0:
        raise ValueError("prior variance must be strictly positive")
    if NOISE_STD <= 0:
        raise ValueError("noise standard deviation must be strictly positive")

    selected_device = select_jax_device(DEVICE)
    jax.config.update("jax_default_device", selected_device)
    print(
        "device="
        f"{selected_device.platform} kind={getattr(selected_device, 'device_kind', 'unknown')}"
    )

    sensor_width_um = SENSOR_SIZE_PX * SENSOR_DX_UM
    meta_size_px = int(round(sensor_width_um / META_DX_UM))
    if meta_size_px <= 0:
        raise ValueError("meta grid size must be positive")
    if abs(meta_size_px * META_DX_UM - sensor_width_um) > 1e-6:
        raise ValueError(
            "sensor width must be divisible by the meta pitch so the sensor PSF "
            "can be binned exactly"
        )
    n_sensor = SENSOR_SIZE_PX * SENSOR_SIZE_PX
    n_sparse = n_sensor * NUM_WAVELENGTHS

    if OBJECTIVE == "d_opt":
        if RSVD_K > 0:
            rsvd_rank = RSVD_K
        else:
            rsvd_rank = int(RSVD_K_FRACTION * n_sparse)
        rsvd_rank = max(1, min(rsvd_rank, n_sensor - RSVD_OVERSAMPLE))
    else:
        rsvd_rank = None

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    save_dir, timestamp = build_save_dir(ARTIFACTS_DIR, run_tag=RUN_TAG)
    summary_path = save_dir / f"{RUN_TAG}_summary.json"
    results_npz = save_dir / f"{RUN_TAG}_{timestamp}.npz"

    library = load_square_pillar_library(NPZ_PATH)
    wavelengths_um = reciprocal_wavelength_grid(
        wavelength_min_um=WAVELENGTH_MIN_UM,
        wavelength_max_um=WAVELENGTH_MAX_UM,
        num_wavelengths=NUM_WAVELENGTHS,
    )
    spectrum = fx.Spectrum.from_array(wavelengths_um.astype(jnp.float32))
    mask_grid = fx.Grid.from_extent(
        nx=meta_size_px,
        ny=meta_size_px,
        dx_um=META_DX_UM,
        dy_um=META_DX_UM,
    )
    sensor_grid = fx.Grid.from_extent(
        nx=SENSOR_SIZE_PX,
        ny=SENSOR_SIZE_PX,
        dx_um=SENSOR_DX_UM,
        dy_um=SENSOR_DX_UM,
    )
    propagator = fx.plan_propagation(
        mode=PROPAGATION_MODE,
        grid=mask_grid,
        spectrum=spectrum,
        distance_um=DISTANCE_UM,
        input_sampling=MASK_RESAMPLE,
        samples_per_cell=SAMPLES_PER_CELL,
    )
    propagation_grid = propagator.precomputed_grid or mask_grid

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

    side_axis = library.parameter_axes[0]
    min_bounds = jnp.array([side_axis[0]], dtype=jnp.float32)
    max_bounds = jnp.array([side_axis[-1]], dtype=jnp.float32)
    psf_field_template = fx.Field.plane_wave(grid=mask_grid, spectrum=spectrum)
    sensor_array = fx.DetectorArray(
        detector_grid=sensor_grid,
        qe_curve=1.0,
        sum_wavelengths=False,
    )
    read_psf = _make_read_psf(sensor_array, sensor_grid, ARGS.psf_kernel)
    conv_template = fx.Intensity.zeros(grid=mask_grid, spectrum=spectrum)
    demo_object = make_demo_sensor_object(sensor_grid, NUM_WAVELENGTHS)
    rgb_overlap_object = make_rgb_overlap_object(sensor_grid, NUM_WAVELENGTHS)

    if OBJECTIVE == "d_opt":
        assert rsvd_rank is not None
        rsvd_key = jax.random.PRNGKey(SEED + 1)
        rsvd_sketch = jax.random.normal(
            rsvd_key,
            (NUM_WAVELENGTHS * SENSOR_SIZE_PX * SENSOR_SIZE_PX, rsvd_rank + RSVD_OVERSAMPLE),
            dtype=jnp.float32,
        )
    else:
        rsvd_sketch = None

    def build_meta_layer(raw_params: jnp.ndarray) -> fx.MetaAtomInterpolationLayer:
        return fx.MetaAtomInterpolationLayer(
            library=library,
            raw_geometry_params=raw_params,
            min_geometry_params=min_bounds,
            max_geometry_params=max_bounds,
        )

    def build_optical_module(raw_params: jnp.ndarray) -> fx.OpticalModule:
        return fx.OpticalModule(layers=(build_meta_layer(raw_params), propagator))

    def build_incoherent_imager(raw_params: jnp.ndarray) -> fx.PSFImager:
        return fx.PSFImager.for_far_field(
            optical_layer=build_meta_layer(raw_params),
            propagator=propagator,
            output_distance_um=DISTANCE_UM,
            mode="psf",
        )

    def sensing_operator(raw_params: jnp.ndarray) -> fx.LinearOperator:
        # Build the sensor-space operator from detector power so the MI/D-opt
        # objective uses the same physical pixel-area convention as the
        # saved PSFs and the coherence objective.
        measurement_op = build_measurement_operator_from_sensor_psf(
            params_to_sensor_psf(raw_params),
            num_wavelengths=NUM_WAVELENGTHS,
            sensor_size_px=SENSOR_SIZE_PX,
        )
        return build_sensing_operator(
            measurement_op,
            num_wavelengths=NUM_WAVELENGTHS,
            sensor_size_px=SENSOR_SIZE_PX,
        )

    def params_to_sensor_psf(raw_params: jnp.ndarray) -> jnp.ndarray:
        imager = build_incoherent_imager(raw_params)
        psf_field = imager.build_psf(psf_field_template).data.astype(jnp.float32)
        return read_psf(
            imager, fx.Intensity(data=psf_field, grid=mask_grid, spectrum=spectrum)
        ).astype(jnp.float32)

    blocks, _ = coefficient_blocks(n_sparse, num_blocks=NUM_BLOCKS)
    block_pairs_i, block_pairs_j = jnp.triu_indices(NUM_BLOCKS)
    block_pairs_diag = block_pairs_i == block_pairs_j

    def block_coeff_matrix(indices: jnp.ndarray) -> jnp.ndarray:
        valid = indices != -1
        safe = jnp.where(valid, indices, 0)
        block_len = indices.shape[0]
        coeffs = jnp.zeros((n_sparse, block_len), dtype=jnp.float32)
        return coeffs.at[safe, jnp.arange(block_len)].set(jnp.where(valid, 1.0, 0.0))

    def sense_block_columns(sensing_op: fx.LinearOperator, indices: jnp.ndarray) -> jnp.ndarray:
        coeff_block = block_coeff_matrix(indices)
        return normalize_columns(sensing_op.matmat(coeff_block))

    def block_loss_from_psf(
        psf_sensor: jnp.ndarray,
        indices_p: jnp.ndarray,
        indices_q: jnp.ndarray,
        is_diagonal_block: jnp.ndarray,
    ) -> jnp.ndarray:
        measurement_op = build_measurement_operator_from_sensor_psf(
            psf_sensor,
            num_wavelengths=NUM_WAVELENGTHS,
            sensor_size_px=SENSOR_SIZE_PX,
        )
        sensing_op = build_sensing_operator(
            measurement_op,
            num_wavelengths=NUM_WAVELENGTHS,
            sensor_size_px=SENSOR_SIZE_PX,
        )
        sensed_p = sense_block_columns(sensing_op, indices_p)
        sensed_q = sense_block_columns(sensing_op, indices_q)
        gram = jnp.abs(sensed_p.T @ sensed_q)
        return jnp.where(is_diagonal_block, jnp.sum(jnp.triu(gram, k=1)), jnp.sum(gram))

    def average_coherence_value_and_grad(raw_params: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        if n_sparse < 2:
            return jnp.array(0.0, dtype=jnp.float32), jnp.zeros_like(raw_params)

        psf_sensor, vjp_fn = jax.vjp(params_to_sensor_psf, raw_params)

        def scan_body(
            carry: tuple[jnp.ndarray, jnp.ndarray],
            pair_items: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray],
        ) -> tuple[tuple[jnp.ndarray, jnp.ndarray], None]:
            total_loss, psf_bar = carry
            indices_p, indices_q, is_diag = pair_items
            blk_loss = block_loss_from_psf(psf_sensor, indices_p, indices_q, is_diag)
            blk_psf_bar = jax.grad(block_loss_from_psf, argnums=0)(
                psf_sensor, indices_p, indices_q, is_diag
            )
            return (total_loss + blk_loss, psf_bar + blk_psf_bar), None

        init_carry = (jnp.array(0.0, dtype=jnp.float32), jnp.zeros_like(psf_sensor))
        (loss_sum, psf_cotangent), _ = jax.lax.scan(
            scan_body,
            init=init_carry,
            xs=(blocks[block_pairs_i], blocks[block_pairs_j], block_pairs_diag),
        )

        (param_grads,) = vjp_fn(psf_cotangent)
        pair_count = jnp.asarray(n_sparse * (n_sparse - 1) / 2.0, dtype=jnp.float32)
        return loss_sum / pair_count, param_grads / pair_count

    def optimize_average_coherence_optical_module(
        *,
        init_params: jnp.ndarray,
        build_module,
        optimizer: optax.GradientTransformation,
        steps: int,
        log_every: int = 50,
    ) -> fx.optim.OptimizationResult:
        if steps <= 0:
            raise ValueError("steps must be > 0")

        value_and_grad = jax.jit(average_coherence_value_and_grad)

        params = init_params
        opt_state = optimizer.init(params)
        loss_history: list[float] = []
        best_params: jnp.ndarray | None = None
        best_loss = float("inf")
        best_step = -1

        for step in range(steps):
            loss, grads = value_and_grad(params)
            updates, opt_state = optimizer.update(grads, opt_state, params)
            params = optax.apply_updates(params, updates)
            loss_val = float(loss)
            loss_history.append(loss_val)
            # Keep the historical ordering: the recorded loss is evaluated
            # before the update, while the corresponding saved best params are
            # the post-update params.
            if loss_val < best_loss:
                best_loss = loss_val
                best_params = jax.tree.map(lambda leaf: leaf, params)
                best_step = step
            if step == 0 or step % max(1, log_every) == 0 or step == steps - 1:
                print(f"step={step:03d} loss={loss_val:.6f}")

        if best_params is None:
            raise RuntimeError("optimization did not produce a best state")

        return fx.optim.OptimizationResult(
            best_params=best_params,
            final_params=params,
            loss_history=loss_history,
            best_loss=best_loss,
            final_loss=loss_history[-1],
            best_step=best_step,
        )

    def d_opt_value(raw_params: jnp.ndarray) -> jnp.ndarray:
        if rsvd_sketch is None or rsvd_rank is None:
            raise RuntimeError("d_opt objective requested without randomized-SVD state")
        singular_values = randomized_svd_linear_operator(
            sensing_operator(raw_params),
            omega=rsvd_sketch,
            k=rsvd_rank,
            q_iter=RSVD_POWER_ITERS,
        )
        fim_diag = (jnp.square(singular_values) / (NOISE_STD**2)).astype(jnp.float32)
        return fx.analysis.d_optimality(
            jnp.diag(fim_diag),
            prior_covariance=PRIOR_VARIANCE,
        )

    def average_coherence_objective(raw_params: jnp.ndarray) -> jnp.ndarray:
        return average_coherence_value(
            sensing_operator(raw_params),
            num_coeffs=n_sparse,
            num_blocks=NUM_BLOCKS,
        )

    def objective_value(raw_params: jnp.ndarray) -> jnp.ndarray:
        if OBJECTIVE == "d_opt":
            return d_opt_value(raw_params)
        return average_coherence_objective(raw_params)

    def loss_fn(raw_params: jnp.ndarray) -> jnp.ndarray:
        score = objective_value(raw_params)
        if OBJECTIVE == "d_opt":
            return jnp.where(jnp.isfinite(score), -score, 1e12)
        return jnp.where(jnp.isfinite(score), score, 1e12)

    key = jax.random.PRNGKey(SEED)
    init_params = 0.05 * jax.random.normal(
        key,
        (mask_grid.ny, mask_grid.nx),
        dtype=jnp.float32,
    )
    optimizer = optax.adam(LR)

    print("=== RGB Incoherent Imager Experiment ===")
    print(f"objective={OBJECTIVE}")
    print(f"library={NPZ_PATH}")
    print(
        "grids:"
        f" sensor={sensor_grid.nx}x{sensor_grid.ny} @ {sensor_grid.dx_um:.2f} um,"
        f" mask={mask_grid.nx}x{mask_grid.ny} @ {mask_grid.dx_um:.2f} um,"
        f" propagation={propagation_grid.nx}x{propagation_grid.ny} "
        f"@ {propagation_grid.dx_um:.2f} um"
    )
    print(f"wavelengths_um={np.asarray(wavelengths_um)}")
    if OBJECTIVE == "d_opt":
        print(
            f"distance_um={DISTANCE_UM:.1f}, prior_variance={PRIOR_VARIANCE:.3f}, "
            f"noise_std={NOISE_STD:.3f}, rsvd_rank={rsvd_rank}"
        )
    else:
        print(f"distance_um={DISTANCE_UM:.1f}, num_blocks={NUM_BLOCKS}")
    print("optimizing...")

    if OBJECTIVE == "d_opt":
        def report_d_opt_step(step: int, loss_value: float) -> None:
            if step == 0 or step % max(1, LOG_EVERY) == 0 or step == STEPS - 1:
                print(f"step={step:03d} loss={loss_value:.6f}")

        result = fx.optim.optimize(
            init_params=init_params,
            loss_fn=loss_fn,
            optimizer=optimizer,
            steps=STEPS,
            on_step=report_d_opt_step,
        )
    else:
        result = optimize_average_coherence_optical_module(
            init_params=init_params,
            build_module=build_optical_module,
            optimizer=optimizer,
            steps=STEPS,
            log_every=LOG_EVERY,
        )

    reference_params = jnp.zeros_like(init_params)
    optimized_params = result.best_params

    reference_imager = build_incoherent_imager(reference_params)
    optimized_imager = build_incoherent_imager(optimized_params)
    reference_objective = objective_value(reference_params)
    optimized_objective = objective_value(optimized_params)

    optimized_field_psf = optimized_imager.build_psf(psf_field_template).data.astype(jnp.float32)
    optimized_sensor_psf = read_psf(
        optimized_imager,
        fx.Intensity(data=optimized_field_psf, grid=mask_grid, spectrum=spectrum),
    ).astype(jnp.float32)
    optimized_measurement_op = build_measurement_operator_from_sensor_psf(
        optimized_sensor_psf,
        num_wavelengths=NUM_WAVELENGTHS,
        sensor_size_px=SENSOR_SIZE_PX,
    )
    optimized_sensing_op = build_sensing_operator(
        optimized_measurement_op,
        num_wavelengths=NUM_WAVELENGTHS,
        sensor_size_px=SENSOR_SIZE_PX,
    )
    if OBJECTIVE == "d_opt":
        assert rsvd_rank is not None
        assert rsvd_sketch is not None
        optimized_singular_values = randomized_svd_linear_operator(
            optimized_sensing_op,
            omega=rsvd_sketch,
            k=rsvd_rank,
            q_iter=RSVD_POWER_ITERS,
        )
    else:
        optimized_singular_values = None

    reference_field_psf = reference_imager.build_psf(psf_field_template).data.astype(jnp.float32)
    reference_sensor_psf = read_psf(
        reference_imager,
        fx.Intensity(data=reference_field_psf, grid=mask_grid, spectrum=spectrum),
    ).astype(jnp.float32)
    reference_measurement_op = build_measurement_operator_from_sensor_psf(
        reference_sensor_psf,
        num_wavelengths=NUM_WAVELENGTHS,
        sensor_size_px=SENSOR_SIZE_PX,
    )
    optimized_side_map = np.asarray(build_meta_layer(optimized_params).bounded_geometry_params()[0])

    plane_wave = fx.Field.plane_wave(grid=mask_grid, spectrum=spectrum)
    optimized_aperture = np.asarray(build_meta_layer(optimized_params).forward(plane_wave).data)

    reference_measurement = np.asarray(
        jnp.real(jnp.sum(reference_measurement_op.matvec(demo_object), axis=0)),
        dtype=np.float32,
    )
    optimized_measurement = np.asarray(
        jnp.real(jnp.sum(optimized_measurement_op.matvec(demo_object), axis=0)),
        dtype=np.float32,
    )
    rgb_overlap_imaged = np.asarray(
        jnp.real(optimized_measurement_op.matvec(rgb_overlap_object)),
        dtype=np.float32,
    )

    summary: dict[str, object] = {
        "npz_path": str(NPZ_PATH),
        "objective": OBJECTIVE,
        "requested_device": DEVICE,
        "selected_device_platform": selected_device.platform,
        "selected_device_kind": getattr(selected_device, "device_kind", "unknown"),
        "save_dir": str(save_dir),
        "timestamp": timestamp,
        "sensor_shape": [sensor_grid.ny, sensor_grid.nx],
        "sensor_dx_um": float(sensor_grid.dx_um),
        "mask_shape": [mask_grid.ny, mask_grid.nx],
        "mask_dx_um": float(mask_grid.dx_um),
        "propagation_shape": [propagation_grid.ny, propagation_grid.nx],
        "propagation_dx_um": float(propagation_grid.dx_um),
        "input_shape": [NUM_WAVELENGTHS, sensor_grid.ny, sensor_grid.nx],
        "wavelengths_um": np.asarray(wavelengths_um, dtype=np.float32).tolist(),
        "distance_um": float(DISTANCE_UM),
        "propagation_mode": PROPAGATION_MODE,
        "mask_resample": MASK_RESAMPLE,
        "psf_kernel": ARGS.psf_kernel,
        "fouriax": FOURIAX_RELEASE,
        "samples_per_cell": int(round(float(mask_grid.dx_um) / float(propagation_grid.dx_um))),
        "rs_kernel": RS_KERNEL,
        "code_commit": CODE_COMMIT,
        "seed": SEED,
        "steps": STEPS,
        "lr": float(LR),
        "best_step": result.best_step,
        "best_loss": float(result.best_loss),
        "final_loss": float(result.final_loss),
        "reference_objective": float(reference_objective),
        "optimized_objective": float(optimized_objective),
        "detector_normalization": "physical_power_overlap_area",
        "spectral_weight_convention": "unit_weights_band_integrated_channels",
        "results_npz": str(results_npz),
    }
    if OBJECTIVE == "d_opt":
        assert rsvd_rank is not None
        assert optimized_singular_values is not None
        summary.update(
            {
                "prior_variance": float(PRIOR_VARIANCE),
                "noise_std": float(NOISE_STD),
                "noise_variance": float(NOISE_STD**2),
                "rsvd_rank": int(rsvd_rank),
                "rsvd_oversample": int(RSVD_OVERSAMPLE),
                "rsvd_power_iters": int(RSVD_POWER_ITERS),
                "reference_d_opt": float(reference_objective),
                "optimized_d_opt": float(optimized_objective),
                "d_opt_gain": float(optimized_objective - reference_objective),
                "optimized_singular_values": np.asarray(optimized_singular_values).tolist(),
                "objective_note": (
                    "Matches the sensor-space DCT sensing task and scores the retained "
                    "sensing spectrum with fouriax.analysis.d_optimality. The Gaussian "
                    "likelihood uses isotropic measurement noise with the recorded "
                    "standard deviation."
                ),
            }
        )
    else:
        blocks, block_size = coefficient_blocks(n_sparse, num_blocks=NUM_BLOCKS)
        valid_counts = np.asarray(jnp.sum(blocks >= 0, axis=1)).astype(int).tolist()
        pair_count = n_sparse * (n_sparse - 1) // 2
        summary.update(
            {
                "num_blocks": int(NUM_BLOCKS),
                "block_size": int(block_size),
                "block_valid_counts": valid_counts,
                "pair_count": int(pair_count),
                "normalization": "l2",
                "reference_average_coherence": float(reference_objective),
                "optimized_average_coherence": float(optimized_objective),
                "coherence_improvement": float(reference_objective - optimized_objective),
                "objective_note": (
                    "Uses L2-normalized sensing columns and reports the average "
                    "absolute coherence over all off-diagonal column pairs. "
                    "The metasurface is defined on the mask grid and the propagator "
                    "owns the internal planned propagation grid implicitly."
                ),
            }
        )
    npz_payload: dict[str, np.ndarray] = {
        "wavelengths_um": np.asarray(wavelengths_um, dtype=np.float32),
        "history": np.asarray(result.loss_history, dtype=np.float32),
        "optimized_side_map_um": np.asarray(optimized_side_map, dtype=np.float32),
        "reference_measurement": np.asarray(reference_measurement, dtype=np.float32),
        "optimized_measurement": np.asarray(optimized_measurement, dtype=np.float32),
        "rgb_overlap_input": np.asarray(rgb_overlap_object, dtype=np.float32),
        "rgb_overlap_imaged": np.asarray(rgb_overlap_imaged, dtype=np.float32),
        "reference_objective": np.asarray(float(reference_objective), dtype=np.float32),
        "optimized_objective": np.asarray(float(optimized_objective), dtype=np.float32),
    }
    if OBJECTIVE == "d_opt":
        assert optimized_singular_values is not None
        npz_payload["optimized_singular_values"] = np.asarray(
            optimized_singular_values, dtype=np.float32
        )
    np.savez_compressed(results_npz, **npz_payload)
    plot_paths: list[Path] = []

    if OBJECTIVE == "d_opt":
        print(f"reference d_opt={float(reference_objective):.6f}")
        print(f"optimized d_opt={float(optimized_objective):.6f}")
    else:
        print(f"reference average_coherence={float(reference_objective):.6f}")
        print(f"optimized average_coherence={float(optimized_objective):.6f}")
    print(f"saved results: {results_npz}")

    if PLOT:
        plot_phase_psf_design(
            aperture_func_opt=np.moveaxis(optimized_aperture, 0, -1),
            psf_field_opt=np.moveaxis(np.asarray(optimized_field_psf), 0, -1),
            psf_sensor_opt=np.moveaxis(np.asarray(optimized_sensor_psf), 0, -1),
            side_lengths_opt=np.asarray(optimized_side_map),
            wvl_coords=np.asarray(wavelengths_um),
            loss_history=np.asarray(result.loss_history),
            results_dir=save_dir,
        )
        plot_path = save_dir / "optimization_results.png"
        if plot_path.exists():
            plot_paths.append(plot_path)
            print(f"saved plot: {plot_path}")

        rgb_overlap_plot_path = save_dir / "rgb_overlap_imaging.png"
        plot_rgb_overlap_imaging(
            input_cube=np.asarray(rgb_overlap_object),
            output_cube=rgb_overlap_imaged,
            results_dir=save_dir,
        )
        if rgb_overlap_plot_path.exists():
            plot_paths.append(rgb_overlap_plot_path)
            print(f"saved plot: {rgb_overlap_plot_path}")

    summary["plot_paths"] = [str(path) for path in plot_paths]
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"saved summary: {summary_path}")


if __name__ == "__main__":
    main()
