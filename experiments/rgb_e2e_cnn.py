"""End-to-end RGB metasurface + CNN reconstruction on registered RGB datasets."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
from flax import serialization

import fouriax as fx
from process_rgb_dataset import dataset_root, ensure_processed_dataset
from rgb_decoder import RGBReconCNN

EXPERIMENTS_ROOT = Path(__file__).resolve().parent
EXPERIMENTS_DATA_DIR = EXPERIMENTS_ROOT / "data"
EXPERIMENTS_ARTIFACTS_DIR = EXPERIMENTS_ROOT / "artifacts"
REPO_ROOT = EXPERIMENTS_ROOT.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fouriax RGB end-to-end metasurface + CNN experiment.",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "gpu"),
        default="gpu",
        help="JAX execution backend.",
    )
    parser.add_argument(
        "--train-npz",
        type=str,
        default="",
        help="Training shards (a folder or npz file). Default: the DIV2K shards at "
        "--sensor-size-px under --data-root, made by experiments/process_rgb_dataset.py. "
        "The cartoonized sets (make_div2k_palette.py) are passed here.",
    )
    parser.add_argument(
        "--valid-npz",
        type=str,
        default="",
        help="Validation shards; pass together with --train-npz.",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=str(EXPERIMENTS_DATA_DIR),
        help="Data directory holding DIV2K/ (or the DIV2K folder itself).",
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
        default="",
        help=(
            "Override artifact directory. Defaults to "
            "experiments/artifacts/rgb_e2e_cnn_<dataset>/default."
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-samples", type=int, default=800, help="all of DIV2K train")
    parser.add_argument("--val-samples", type=int, default=100, help="all of DIV2K valid")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--optical-lr", type=float, default=0.03)
    parser.add_argument("--decoder-lr", type=float, default=1e-3)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--noise-level", type=float, default=0.005)
    parser.add_argument(
        "--init-side-um",
        type=float,
        default=0.205,
        help="initial pillar side length (all pillars, plus small random jitter); "
        "0: the middle of the library range, which blocks 1.0 um light",
    )
    parser.add_argument(
        "--init-lens-wavelength-um",
        type=float,
        default=None,
        help="start from a lens focusing this wavelength at --distance-um, built "
        "only from pillar widths that pass >= --init-lens-min-transmission of the "
        "power at every training wavelength (overrides --init-side-um)",
    )
    parser.add_argument("--init-lens-min-transmission", type=float, default=0.5)
    parser.add_argument("--preview-count", type=int, default=4)
    parser.add_argument("--cnn-base-channels", type=int, default=64)
    parser.add_argument("--sensor-size-px", type=int, default=128)
    parser.add_argument("--sensor-dx-um", type=float, default=3.5)
    parser.add_argument("--meta-dx-um", type=float, default=0.7)
    parser.add_argument("--distance-um", type=float, default=2000.0)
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
        help="how the 0.7 um pillar mask is put on the propagation grid: uniform cells "
        "(paper; each grid point takes its cell's value, zero outside the aperture) or "
        "fouriax's bilinear interpolation of real/imag parts between cell centres "
        "(earlier runs); fouriax's input_sampling.",
    )
    parser.add_argument(
        "--samples-per-cell",
        type=int,
        default=None,
        help="propagation samples per 0.7 um cell (default: fouriax's planner, the "
        "smallest odd count at or above Nyquist for --mask-resample cell)",
    )
    parser.add_argument(
        "--propagation-mode",
        choices=("asm", "rs", "auto"),
        default="rs",
        help="fouriax propagation method (paper: rs); the sampling planner "
        "(automatic grid) is used for all of them.",
    )
    parser.add_argument("--wavelength-min-um", type=float, default=1.0)
    parser.add_argument("--wavelength-max-um", type=float, default=1.3)
    parser.add_argument("--num-wavelengths", type=int, default=3)
    parser.add_argument("--speed-of-light", type=float, default=299_792_458.0)
    parser.add_argument("--no-plot", action="store_true", help="Disable plotting")
    parser.add_argument(
        "--forward-check",
        type=Path,
        default=None,
        metavar="RUN_DIR",
        help="rebuild the field and sensor PSFs of a saved run from its best optical "
        "parameters with the current fouriax, compare them with the saved ones and "
        "write forward_check.json to --artifacts-dir; no data is loaded and nothing "
        "is trained. Pass the run's own optical settings.",
    )
    return parser.parse_args()


ARGS = parse_args()

DATASET_NAME = "div2k"
TRAIN_NPZ = Path(ARGS.train_npz) if ARGS.train_npz else None
VALID_NPZ = Path(ARGS.valid_npz) if ARGS.valid_npz else None
DATA_ROOT = Path(ARGS.data_root)
DATASET_ROOT = dataset_root(DATA_ROOT)
META_ATOM_NPZ = Path(ARGS.meta_atom_npz)
ARTIFACTS_DIR = (
    Path(ARGS.artifacts_dir)
    if ARGS.artifacts_dir
    else EXPERIMENTS_ARTIFACTS_DIR / f"rgb_e2e_cnn_{DATASET_NAME}" / "default"
)
PLOT_PATH = ARTIFACTS_DIR / "rgb_e2e_cnn_overview.png"
PREVIEW_GRID_PATH = ARTIFACTS_DIR / "rgb_e2e_cnn_examples.png"
SUMMARY_PATH = ARTIFACTS_DIR / "rgb_e2e_cnn_summary.json"
OPTIMIZED_PATH = ARTIFACTS_DIR / "rgb_e2e_cnn_optimized_artifacts.npz"
PARAMS_PATH = ARTIFACTS_DIR / "rgb_e2e_cnn_best_params.msgpack"

DEVICE = ARGS.device
SEED = ARGS.seed
TRAIN_SAMPLES = ARGS.train_samples
VAL_SAMPLES = ARGS.val_samples
BATCH_SIZE = ARGS.batch_size
EPOCHS = ARGS.epochs
OPTICAL_LR = ARGS.optical_lr
DECODER_LR = ARGS.decoder_lr
GRADIENT_CLIP = ARGS.gradient_clip
NOISE_LEVEL = ARGS.noise_level
INIT_SIDE_UM = ARGS.init_side_um or None  # 0: library midpoint
INIT_LENS_WAVELENGTH_UM = ARGS.init_lens_wavelength_um
INIT_LENS_MIN_TRANSMISSION = ARGS.init_lens_min_transmission
PREVIEW_COUNT = ARGS.preview_count
CNN_BASE_CHANNELS = ARGS.cnn_base_channels
SENSOR_SIZE_PX = ARGS.sensor_size_px
SENSOR_DX_UM = ARGS.sensor_dx_um
META_DX_UM = ARGS.meta_dx_um
DISTANCE_UM = ARGS.distance_um
PROPAGATION_MODE = ARGS.propagation_mode
MASK_RESAMPLE = ARGS.mask_resample
# "cell": every propagation sample takes its 0.7 um cell's value, zero outside
# the aperture (fouriax input_sampling="cell"). The field is returned at the cell
# centres, exact for the odd sample counts the planner picks.
SAMPLES_PER_CELL = ARGS.samples_per_cell

try:
    import subprocess as _sp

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
WAVELENGTH_MIN_UM = ARGS.wavelength_min_um
WAVELENGTH_MAX_UM = ARGS.wavelength_max_um
NUM_WAVELENGTHS = ARGS.num_wavelengths
SPEED_OF_LIGHT_M_PER_S = ARGS.speed_of_light
PLOT = not ARGS.no_plot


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


def reciprocal_wavelength_grid(
    wavelength_min_um: float,
    wavelength_max_um: float,
    num_wavelengths: int,
) -> jnp.ndarray:
    return 1.0 / jnp.linspace(
        1.0 / wavelength_max_um,
        1.0 / wavelength_min_um,
        num_wavelengths,
        dtype=jnp.float32,
    )


def load_square_pillar_library(npz_path: Path) -> fx.MetaAtomLibrary:
    with np.load(npz_path) as data:
        freqs_hz = np.asarray(data["freqs"], dtype=np.float64).reshape(-1)
        side_lengths_m = np.asarray(data["side_lengths"], dtype=np.float64).reshape(-1)
        trans = np.asarray(data["trans"], dtype=np.float64)
        phase = np.asarray(data["phase"], dtype=np.float64)

    wavelengths_um = (SPEED_OF_LIGHT_M_PER_S / freqs_hz) * 1e6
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


def lens_side_map(
    npz_path: Path,
    *,
    n: int,
    dx_um: float,
    distance_um: float,
    lens_wavelength_um: float,
    wavelengths_um: np.ndarray,
    min_transmission: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Pillar widths approximating a lens for one wavelength.

    Target phase ``-2 pi / lambda (sqrt(r^2 + z^2) - z)`` (mod 2 pi), the focusing
    sign for ``exp(+i k z)`` propagation. Each pixel takes the library width,
    among those with power transmission >= ``min_transmission`` at every
    training wavelength (nearest library wavelength), whose phase at the lens
    wavelength is circularly closest to the target.
    """
    with np.load(npz_path) as data:
        lib_wl = SPEED_OF_LIGHT_M_PER_S / np.asarray(data["freqs"], np.float64).reshape(-1) * 1e6
        sides = np.asarray(data["side_lengths"], np.float64).reshape(-1) * 1e6
        trans = np.minimum(np.asarray(data["trans"], np.float64), 1.0)
        phase = np.asarray(data["phase"], np.float64)
    cols = [int(np.argmin(np.abs(lib_wl - w))) for w in np.asarray(wavelengths_um)]
    good = np.all(trans[:, cols] ** 2 >= min_transmission, axis=1)
    if not good.any():
        raise ValueError("no library width meets --init-lens-min-transmission")
    lens_col = int(np.argmin(np.abs(lib_wl - lens_wavelength_um)))
    cand_sides, cand_phase = sides[good], phase[good, lens_col]
    coords = (np.arange(n) - n / 2) * dx_um
    r2 = coords[None, :] ** 2 + coords[:, None] ** 2
    target = -2 * np.pi / lens_wavelength_um * (np.sqrt(r2 + distance_um**2) - distance_um)
    dist = np.abs(np.angle(np.exp(1j * (target[..., None] - cand_phase))))
    side_map = cand_sides[np.argmin(dist, axis=-1)]
    info = {
        "lens_wavelength_um": float(lens_wavelength_um),
        "min_transmission": float(min_transmission),
        "num_candidate_widths": int(good.sum()),
        "mean_phase_error_rad": float(np.min(dist, axis=-1).mean()),
    }
    return side_map, info


def discover_dataset_files(dataset_path: Path, *, subset_name: str) -> list[Path]:
    if dataset_path.is_file():
        return [dataset_path]
    if dataset_path.is_dir():
        shard_files = sorted(
            path
            for path in dataset_path.glob("*.npz")
            if f"_{subset_name}_" in path.name and "shard" in path.name
        )
        if shard_files:
            return shard_files
        all_npz = sorted(path for path in dataset_path.glob("*.npz") if path.is_file())
        if len(all_npz) == 1:
            return all_npz
        raise FileNotFoundError(
            f"could not find {subset_name!r} shard files under directory {dataset_path}"
        )
    raise FileNotFoundError(f"dataset path does not exist: {dataset_path}")


def load_rgb_subset(
    dataset_path: Path,
    *,
    subset_name: str,
    max_samples: int,
) -> np.ndarray:
    files = discover_dataset_files(dataset_path, subset_name=subset_name)
    arrays: list[np.ndarray] = []
    remaining = max_samples if max_samples > 0 else None

    for file_path in files:
        with np.load(file_path) as data:
            if "images" not in data:
                raise KeyError(f"expected key 'images' in {file_path}")
            images = np.asarray(data["images"], dtype=np.float32)
        if remaining is not None:
            if remaining <= 0:
                break
            images = images[:remaining]
            remaining -= images.shape[0]
        arrays.append(images)

    if not arrays:
        raise ValueError(f"no images loaded for subset={subset_name} from {dataset_path}")
    return np.concatenate(arrays, axis=0).astype(np.float32)


def psnr_from_mse(mse: jnp.ndarray) -> jnp.ndarray:
    return 20.0 * jnp.log10(1.0 / jnp.sqrt(jnp.maximum(mse, 1e-12)))


def render_rgb(image: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)


def grid_plot_extent(grid: fx.Grid) -> tuple[float, float, float, float]:
    half_width = 0.5 * grid.nx * grid.dx_um
    half_height = 0.5 * grid.ny * grid.dy_um
    return (-half_width, half_width, -half_height, half_height)


def forward_check(run_dir: Path, build_incoherent_imager, psf_field_template, params_to_sensor_psf) -> None:
    """Compare a saved run's PSFs with the ones the current forward model gives."""

    raw = serialization.msgpack_restore((run_dir / PARAMS_PATH.name).read_bytes())["optical"]
    raw = jnp.asarray(raw, dtype=jnp.float32)
    saved = np.load(run_dir / "rgb_e2e_cnn_optimized_artifacts.npz")
    field_psf = np.asarray(build_incoherent_imager(raw).build_psf(psf_field_template).data, np.float64)
    sensor_psf = np.asarray(params_to_sensor_psf(raw), np.float64)
    report: dict[str, Any] = {"run_dir": str(run_dir), "fouriax": FOURIAX_RELEASE}
    for name, new in (("field_psf", field_psf), ("sensor_psf", sensor_psf)):
        old = saved[f"optimized_{name}"].astype(np.float64)
        if old.shape != new.shape:
            raise ValueError(f"{name}: saved shape {old.shape}, rebuilt {new.shape}")
        report[name] = {
            "max_rel_err": float(np.max(np.abs(new - old)) / np.max(np.abs(old))),
            "rel_rms_err": float(np.linalg.norm(new - old) / np.linalg.norm(old)),
            "saved_sum": np.sum(old, axis=(-2, -1)).tolist(),
            "rebuilt_sum": np.sum(new, axis=(-2, -1)).tolist(),
        }
    print(json.dumps(report, indent=1))
    (ARTIFACTS_DIR / "forward_check.json").write_text(json.dumps(report, indent=1))


def main() -> None:
    if NUM_WAVELENGTHS != 3:
        raise ValueError("this experiment expects exactly 3 wavelengths")

    try:
        selected_device = jax.devices(DEVICE)[0]
    except (RuntimeError, IndexError):
        print(f"requested JAX backend {DEVICE!r} is not available, falling back to CPU")
        selected_device = jax.devices("cpu")[0]
    jax.config.update("jax_default_device", selected_device)
    print(
        "device="
        f"{selected_device.platform} kind={getattr(selected_device, 'device_kind', 'unknown')}"
    )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    sensor_width_um = SENSOR_SIZE_PX * SENSOR_DX_UM
    meta_size_px = int(round(sensor_width_um / META_DX_UM))
    if meta_size_px <= 0:
        raise ValueError("meta grid size must be positive")
    if abs(meta_size_px * META_DX_UM - sensor_width_um) > 1e-6:
        raise ValueError("sensor width must be divisible by the meta pitch")

    library = load_square_pillar_library(META_ATOM_NPZ)
    wavelengths_um = reciprocal_wavelength_grid(
        wavelength_min_um=WAVELENGTH_MIN_UM,
        wavelength_max_um=WAVELENGTH_MAX_UM,
        num_wavelengths=NUM_WAVELENGTHS,
    )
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

    spectrum = fx.Spectrum.from_array(wavelengths_um.astype(jnp.float32))
    optical_grid = fx.Grid.from_extent(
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
        grid=optical_grid,
        spectrum=spectrum,
        distance_um=DISTANCE_UM,
        input_sampling=MASK_RESAMPLE,
        samples_per_cell=SAMPLES_PER_CELL,
    )
    _pgrid = getattr(propagator, "precomputed_grid", None)
    propagation_grid_shape = (
        [] if _pgrid is None else [int(_pgrid.ny), int(_pgrid.nx), float(_pgrid.dx_um)]
    )
    propagation_kernel_shape = list(
        getattr(getattr(propagator, "precomputed_transfer_stack", None), "shape", ())
    )
    psf_field_template = fx.Field.plane_wave(grid=optical_grid, spectrum=spectrum)
    sensor_array = fx.DetectorArray(
        detector_grid=sensor_grid,
        qe_curve=1.0,
        sum_wavelengths=False,
    )

    side_axis = library.parameter_axes[0]
    min_bounds = jnp.array([side_axis[0]], dtype=jnp.float32)
    max_bounds = jnp.array([side_axis[-1]], dtype=jnp.float32)

    def build_meta_layer(raw_params: jnp.ndarray) -> fx.MetaAtomInterpolationLayer:
        return fx.MetaAtomInterpolationLayer(
            library=library,
            raw_geometry_params=raw_params,
            min_geometry_params=min_bounds,
            max_geometry_params=max_bounds,
        )

    def build_incoherent_imager(raw_params: jnp.ndarray) -> fx.PSFImager:
        return fx.PSFImager.for_far_field(
            optical_layer=build_meta_layer(raw_params),
            propagator=propagator,
            output_distance_um=DISTANCE_UM,
            mode="psf",
        )

    # Object at infinity: one scene pixel per sensor pixel, i.e. an angular
    # pitch of sensor_dx / z. The PSF is the plane-wave focus on the
    # metasurface grid, binned onto the sensor by DetectorArray (area overlap),
    # and the scene is convolved with it on the sensor grid. Same convention as
    # experiments/rgb_incoherent_imager.py.
    sensor_pixel_area_um2 = SENSOR_DX_UM * SENSOR_DX_UM
    read_psf = _make_read_psf(sensor_array, sensor_grid, ARGS.psf_kernel)

    def params_to_sensor_psf(raw_params: jnp.ndarray) -> jnp.ndarray:
        imager = build_incoherent_imager(raw_params)
        field_psf = imager.build_psf(psf_field_template)
        return read_psf(
            imager,
            fx.Intensity(data=field_psf.data.astype(jnp.float32), grid=optical_grid,
                         spectrum=spectrum),
        ).astype(jnp.float32)

    def measurement_operator(raw_params: jnp.ndarray) -> fx.LinearOperator:
        # DetectorArray.read returns detector-pixel power; the array API takes an
        # intensity kernel and multiplies by the source-pixel area.
        return fx.PSFImager.linear_operator_from_psf(
            params_to_sensor_psf(raw_params) / sensor_pixel_area_um2,
            num_wavelengths=NUM_WAVELENGTHS,
            cache="otf",
            flatten=False,
            pixel_area_um2=sensor_pixel_area_um2,
        )

    if ARGS.forward_check is not None:
        forward_check(ARGS.forward_check, build_incoherent_imager, psf_field_template,
                      params_to_sensor_psf)
        return

    if bool(ARGS.train_npz) != bool(ARGS.valid_npz):
        raise ValueError("pass both --train-npz and --valid-npz, or neither")
    if ARGS.train_npz and ARGS.valid_npz:
        assert TRAIN_NPZ is not None and VALID_NPZ is not None
        train_source = TRAIN_NPZ
        valid_source = VALID_NPZ
    else:
        try:
            dataset_dir = ensure_processed_dataset(data_root=DATA_ROOT, size=SENSOR_SIZE_PX)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc
        train_source = dataset_dir
        valid_source = dataset_dir

    print("loading datasets...")
    train = load_rgb_subset(train_source, subset_name="train", max_samples=TRAIN_SAMPLES)
    val = load_rgb_subset(valid_source, subset_name="valid", max_samples=VAL_SAMPLES)
    print(f"train={train.shape}, val={val.shape}")
    expected_image_shape = (SENSOR_SIZE_PX, SENSOR_SIZE_PX, NUM_WAVELENGTHS)
    if train.ndim != 4 or train.shape[1:] != expected_image_shape:
        raise ValueError(
            "training dataset image shape must match sensor-size-px and num-wavelengths: "
            f"expected (*, {expected_image_shape[0]}, {expected_image_shape[1]}, "
            f"{expected_image_shape[2]}), got {train.shape}"
        )
    if val.ndim != 4 or val.shape[1:] != expected_image_shape:
        raise ValueError(
            "validation dataset image shape must match sensor-size-px and num-wavelengths: "
            f"expected (*, {expected_image_shape[0]}, {expected_image_shape[1]}, "
            f"{expected_image_shape[2]}), got {val.shape}"
        )

    decoder = RGBReconCNN(base_channels=CNN_BASE_CHANNELS)
    key = jax.random.PRNGKey(SEED)
    key, k_init, k_train_noise, k_val_noise = jax.random.split(key, 4)
    # Raw parameters map to side lengths through a sigmoid between the library
    # bounds; raw = 0 is the middle of the range (0.375 um for the square-pillar
    # library, which blocks 1.0 um light). --init-side-um starts every pillar at
    # a chosen width instead.
    init_info: dict[str, Any] = {}
    if INIT_LENS_WAVELENGTH_UM is not None:
        lo, hi = float(min_bounds[0]), float(max_bounds[0])
        side_map, init_info = lens_side_map(
            META_ATOM_NPZ,
            n=optical_grid.nx,
            dx_um=META_DX_UM,
            distance_um=DISTANCE_UM,
            lens_wavelength_um=INIT_LENS_WAVELENGTH_UM,
            wavelengths_um=np.asarray(wavelengths_um),
            min_transmission=INIT_LENS_MIN_TRANSMISSION,
        )
        u = np.clip((side_map - lo) / (hi - lo), 1e-3, 1 - 1e-3)
        init_raw_center = jnp.asarray(np.log(u / (1.0 - u)), dtype=jnp.float32)
        print(f"init: lens for {INIT_LENS_WAVELENGTH_UM} um, {init_info}")
    elif INIT_SIDE_UM is None:
        init_raw_center = 0.0
    else:
        lo, hi = float(min_bounds[0]), float(max_bounds[0])
        if not lo < INIT_SIDE_UM < hi:
            raise ValueError(f"--init-side-um must lie strictly inside ({lo}, {hi}) um")
        u = (INIT_SIDE_UM - lo) / (hi - lo)
        init_raw_center = float(np.log(u / (1.0 - u)))
    init_optical_params = init_raw_center + 0.05 * jax.random.normal(
        k_init,
        (optical_grid.ny, optical_grid.nx),
        dtype=jnp.float32,
    )
    init_decoder_params = decoder.init(
        {"params": k_init},
        jnp.zeros((1, SENSOR_SIZE_PX, SENSOR_SIZE_PX), dtype=jnp.float32),
    )
    init_sensor_psf_sum = np.asarray(
        jnp.sum(params_to_sensor_psf(init_optical_params), axis=(-2, -1))
    )
    print(
        "init: mean side "
        f"{float(jnp.mean(build_meta_layer(init_optical_params).bounded_geometry_params()[0])):.4f} um, "
        f"sensor-PSF sum (throughput) per wavelength {np.round(init_sensor_psf_sum, 4).tolist()}"
    )
    input_grid = sensor_grid
    input_dtheta_rad = SENSOR_DX_UM / DISTANCE_UM
    input_extent_deg = tuple(
        np.degrees(v / DISTANCE_UM) for v in grid_plot_extent(sensor_grid)
    )
    sensor_extent_um = grid_plot_extent(sensor_grid)

    train_noise_keys = np.asarray(jax.random.split(k_train_noise, train.shape[0]))
    val_noise_keys = np.asarray(jax.random.split(k_val_noise, val.shape[0]))

    def measure_batch(
        raw_params: jnp.ndarray,
        batch_rgb_nhwc: np.ndarray | jnp.ndarray,
        batch_noise_keys: np.ndarray | jnp.ndarray | None,
    ) -> jnp.ndarray:
        measurement_op = measurement_operator(raw_params)
        scene_cube = jnp.moveaxis(jnp.asarray(batch_rgb_nhwc, dtype=jnp.float32), -1, 1)
        # FFT convolution returns complex64; the measured power is its real part.
        spectral_sensor = jnp.real(jax.vmap(measurement_op.matvec)(scene_cube))
        # DetectorArray returns physical power per wavelength channel.  RGB
        # channels are band-integrated here, so the integrated readout is a
        # direct sum rather than an L2-normalized spectral projection.
        mono = jnp.sum(spectral_sensor, axis=1)
        if batch_noise_keys is None or NOISE_LEVEL <= 0.0:
            return mono.astype(jnp.float32)
        batch_noise_keys = jnp.asarray(batch_noise_keys, dtype=jnp.uint32)
        noise_scale = NOISE_LEVEL * jnp.mean(jnp.abs(mono), axis=(-2, -1), keepdims=True)
        noise = jax.vmap(
            lambda sample_key, scale: scale * jax.random.normal(
                sample_key,
                (SENSOR_SIZE_PX, SENSOR_SIZE_PX),
                dtype=jnp.float32,
            )
        )(batch_noise_keys, noise_scale)
        return (mono + noise).astype(jnp.float32)

    def reconstruct_batch(
        raw_params: jnp.ndarray,
        decoder_params: dict[str, Any],
        batch_rgb_nhwc: np.ndarray | jnp.ndarray,
        batch_noise_keys: np.ndarray | jnp.ndarray | None,
    ) -> jnp.ndarray:
        mono = measure_batch(raw_params, batch_rgb_nhwc, batch_noise_keys)
        return decoder.apply(decoder_params, mono)

    def hybrid_batch_loss(
        optical_params: jnp.ndarray,
        decoder_params: dict[str, Any],
        batch: tuple[np.ndarray, np.ndarray] | tuple[jnp.ndarray, jnp.ndarray],
    ) -> jnp.ndarray:
        batch_images, batch_noise = batch
        recon = reconstruct_batch(optical_params, decoder_params, batch_images, batch_noise)
        target = jnp.asarray(batch_images, dtype=jnp.float32)
        return jnp.mean((recon - target) ** 2)

    optical_optimizer = optax.chain(
        optax.clip_by_global_norm(GRADIENT_CLIP),
        optax.adam(OPTICAL_LR),
    )
    decoder_optimizer = optax.chain(
        optax.clip_by_global_norm(GRADIENT_CLIP),
        optax.adam(DECODER_LR),
    )

    print("=== RGB E2E CNN Experiment ===")
    print(f"dataset={DATASET_NAME}")
    print(f"train_npz={train_source}")
    print(f"valid_npz={valid_source}")
    print(
        "grids:"
        f" sensor={sensor_grid.nx}x{sensor_grid.ny} @ {sensor_grid.dx_um:.2f} um,"
        f" meta/field={optical_grid.nx}x{optical_grid.ny} @ {optical_grid.dx_um:.2f} um"
    )
    print(
        "planned_input_grid:"
        f" simulation={input_grid.nx}x{input_grid.ny} @ {input_grid.dx_um:.2f} um,"
        f" angular={np.degrees(input_dtheta_rad):.4f} x"
        f" {np.degrees(input_dtheta_rad):.4f} deg"
    )
    print(f"wavelengths_um={np.asarray(wavelengths_um)}")
    print(
        f"propagation: requested={PROPAGATION_MODE},"
        f" planned={type(propagator).__name__},"
        f" grid={propagation_grid_shape},"
        f" kernel={propagation_kernel_shape}"
        f" fouriax={FOURIAX_RELEASE}, mask_resample={MASK_RESAMPLE},"
        f" psf_kernel={ARGS.psf_kernel}"
    )
    print(
        f"epochs={EPOCHS}, batch_size={BATCH_SIZE}, "
        f"optical_lr={OPTICAL_LR:.2e}, decoder_lr={DECODER_LR:.2e}"
    )
    print("optimizing...")

    # Joint optimization of both parameter groups with one shared loss: separate
    # optimizers per group, training batches reshuffled each epoch with seed + epoch, validation
    # loss (mean over validation batches) after every epoch, and the best
    # parameters selected by validation loss.
    optimizer = optax.multi_transform(
        transforms={"optical": optical_optimizer, "decoder": decoder_optimizer},
        param_labels=lambda params: {
            "optical": "optical",
            "decoder": jax.tree.map(lambda _: "decoder", params["decoder"]),
        },
    )

    def combined_loss(params: dict[str, Any], batch: tuple[Any, Any]) -> jnp.ndarray:
        return hybrid_batch_loss(params["optical"], params["decoder"], batch)

    combined_loss_jit = jax.jit(combined_loss)

    def train_batches(epoch: int):
        return fx.optim.iter_minibatches(
            train, train_noise_keys, batch_size=BATCH_SIZE, shuffle=True, seed=SEED + epoch
        )

    def validation_loss(params: dict[str, Any]) -> float:
        losses = [
            float(combined_loss_jit(params, batch))
            for batch in fx.optim.iter_minibatches(
                val, val_noise_keys, batch_size=BATCH_SIZE, shuffle=False
            )
        ]
        return sum(losses) / len(losses)

    run_start = time.perf_counter()
    epoch_start = [run_start]

    def on_epoch_end(epoch: int, train_loss: float, val_loss: float | None) -> None:
        now = time.perf_counter()
        print(
            f"epoch {epoch + 1}/{EPOCHS}: train_loss={train_loss:.6f}"
            f" val_loss={val_loss:.6f} epoch_time_s={now - epoch_start[0]:.1f}"
            f" elapsed_s={now - run_start:.1f}",
            flush=True,
        )
        epoch_start[0] = now

    opt_result = fx.optim.optimize_minibatches(
        init_params={"optical": init_optical_params, "decoder": init_decoder_params},
        batch_iter_fn=train_batches,
        loss_fn=combined_loss,
        optimizer=optimizer,
        epochs=EPOCHS,
        validation_fn=validation_loss,
        jit=True,
        on_epoch_end=on_epoch_end,
    )
    train_time_s = time.perf_counter() - run_start
    best_optical_params = opt_result.best_params["optical"]
    best_decoder_params = opt_result.best_params["decoder"]

    # fouriax >= 0.2 also scores the final post-update state, recorded at
    # step == len(train_loss_history); it repeats the last epoch's validation.
    epoch_records = [
        record for record in opt_result.validation_history
        if record.step < len(opt_result.train_loss_history)
    ]
    history_steps = [record.step for record in epoch_records]
    history_val = [record.loss for record in epoch_records]
    history_train = [opt_result.train_loss_history[step] for step in history_steps]
    best_val_loss = float(opt_result.best_value)
    try:
        device_peak_bytes = int(jax.devices()[0].memory_stats().get("peak_bytes_in_use", -1))
    except Exception:  # CPU backends may not report memory stats
        device_peak_bytes = -1
    print(f"device_peak_bytes={device_peak_bytes}")

    preview_count = min(PREVIEW_COUNT, val.shape[0])
    preview_images = jnp.asarray(val[:preview_count], dtype=jnp.float32)
    preview_noise_keys = jnp.asarray(val_noise_keys[:preview_count], dtype=jnp.uint32)
    preview_recon = reconstruct_batch(
        best_optical_params,
        best_decoder_params,
        preview_images,
        preview_noise_keys,
    )
    preview_mono = measure_batch(best_optical_params, preview_images, preview_noise_keys)
    preview_mse = jnp.mean((preview_recon - preview_images) ** 2)
    preview_psnr = psnr_from_mse(preview_mse)

    optimized_imager = build_incoherent_imager(best_optical_params)
    optimized_field_psf = optimized_imager.build_psf(psf_field_template).data.astype(jnp.float32)
    optimized_sensor_psf = params_to_sensor_psf(best_optical_params)
    optimized_side_map = np.asarray(
        build_meta_layer(best_optical_params).bounded_geometry_params()[0]
    )
    optimized_measurement_op = measurement_operator(best_optical_params)
    preview_spectral_sensor = jnp.real(
        jax.vmap(optimized_measurement_op.matvec)(jnp.moveaxis(preview_images, -1, 1))
    )

    summary = {
        "dataset_name": DATASET_NAME,
        "train_npz": str(train_source),
        "valid_npz": str(valid_source),
        "data_root": str(DATA_ROOT),
        "dataset_root": str(DATASET_ROOT),
        "meta_atom_npz": str(META_ATOM_NPZ),
        "train_shape": list(train.shape),
        "val_shape": list(val.shape),
        "sensor_shape": [sensor_grid.ny, sensor_grid.nx],
        "meta_shape": [optical_grid.ny, optical_grid.nx],
        "sensor_dx_um": float(sensor_grid.dx_um),
        "meta_dx_um": float(optical_grid.dx_um),
        "input_dx_um": float(input_grid.dx_um),
        "input_dy_um": float(input_grid.dy_um),
        "input_dtheta_x_rad": float(input_dtheta_rad),
        "input_dtheta_y_rad": float(input_dtheta_rad),
        "wavelengths_um": np.asarray(wavelengths_um, dtype=np.float32).tolist(),
        "distance_um": float(DISTANCE_UM),
        "propagation_mode": PROPAGATION_MODE,
        "propagator": type(propagator).__name__,
        "propagation_grid_shape": propagation_grid_shape,
        "propagation_kernel_shape": propagation_kernel_shape,
        "rs_kernel": RS_KERNEL,
        "mask_resample": MASK_RESAMPLE,
        "psf_kernel": ARGS.psf_kernel,
        "fouriax": FOURIAX_RELEASE,
        "samples_per_cell": (
            int(round(META_DX_UM / propagation_grid_shape[2]))
            if propagation_grid_shape else None
        ),
        "code_commit": CODE_COMMIT,
        "device_peak_bytes": device_peak_bytes,
        "noise_level": float(NOISE_LEVEL),
        "noise_model": "Gaussian, std = noise_level * mean |mono| per image",
        "psf_normalization": "physical throughput: plane-wave PSF / incident power, "
        "no per-wavelength rescaling",
        "init_side_um": None if INIT_SIDE_UM is None else float(INIT_SIDE_UM),
        "init_lens": init_info or None,
        "init_sensor_psf_sum": init_sensor_psf_sum.tolist(),
        "sensor_psf_sum": np.asarray(
            jnp.sum(optimized_sensor_psf, axis=(-2, -1))
        ).tolist(),
        "batch_size": int(BATCH_SIZE),
        "epochs": int(EPOCHS),
        "optical_lr": float(OPTICAL_LR),
        "decoder_lr": float(DECODER_LR),
        "best_epoch": opt_result.best_epoch,
        "train_time_s": float(train_time_s),
        "seed": int(SEED),
        "cnn_base_channels": int(CNN_BASE_CHANNELS),
        "best_val_loss": best_val_loss,
        "preview_mse": float(preview_mse),
        "preview_psnr_db": float(preview_psnr),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))

    np.savez_compressed(
        OPTIMIZED_PATH,
        optimized_side_lengths_um=optimized_side_map,
        optimized_field_psf=np.asarray(optimized_field_psf),
        optimized_sensor_psf=np.asarray(optimized_sensor_psf),
        input_grid_extent_deg=np.asarray(input_extent_deg, dtype=np.float32),
        sensor_grid_extent_um=np.asarray(sensor_extent_um, dtype=np.float32),
        preview_target=np.asarray(preview_images),
        preview_measurement=np.asarray(preview_mono),
        preview_reconstruction=np.asarray(preview_recon),
        preview_spectral_sensor=np.asarray(preview_spectral_sensor),
        wavelengths_um=np.asarray(wavelengths_um),
    )

    # Best optical and decoder parameters, for offline evaluation on the full
    # validation set (flax msgpack; restore with flax.serialization.from_bytes).
    PARAMS_PATH.write_bytes(
        serialization.to_bytes(
            {"optical": best_optical_params, "decoder": best_decoder_params}
        )
    )

    print(f"best_val_loss={best_val_loss:.6f}")
    print(f"preview_psnr_db={float(preview_psnr):.3f}")
    print(f"saved: {SUMMARY_PATH}")
    print(f"saved: {OPTIMIZED_PATH}")

    if PLOT:
        fig, axes = plt.subplots(4, 3, figsize=(13.5, 14.0))

        axes[0, 0].plot(opt_result.train_loss_history)
        axes[0, 0].set_title("Train Loss")
        axes[0, 0].set_xlabel("Step")
        axes[0, 0].grid(alpha=0.3)

        axes[0, 1].plot(history_steps, history_train, label="train")
        axes[0, 1].plot(history_steps, history_val, label="val")
        axes[0, 1].set_title("Validation History")
        axes[0, 1].set_xlabel("Step")
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.3)

        side_im = axes[0, 2].imshow(optimized_side_map, cmap="viridis")
        axes[0, 2].set_title("Optimized Side Length (um)")
        axes[0, 2].set_xticks([])
        axes[0, 2].set_yticks([])
        plt.colorbar(side_im, ax=axes[0, 2], fraction=0.046, pad=0.04)

        fig.tight_layout(rect=(0.0, 0.0, 0.91, 1.0))

        mono_im = axes[1, 0].imshow(
            np.asarray(preview_mono[0]),
            cmap="magma",
            extent=sensor_extent_um,
        )
        axes[1, 0].set_title("Mono Measurement")
        axes[1, 0].set_xlabel("x (um)")
        axes[1, 0].set_ylabel("y (um)")
        mono_cbar_ax = fig.add_axes((0.88, 0.52, 0.015, 0.20))
        fig.colorbar(mono_im, cax=mono_cbar_ax, label="Mono Intensity")

        axes[1, 1].imshow(render_rgb(np.asarray(preview_images[0])), extent=input_extent_deg)
        axes[1, 1].set_title("Target RGB\nFar-Field Angular Grid")
        axes[1, 1].set_xlabel(r"$\theta_x$ (deg)")
        axes[1, 1].set_ylabel(r"$\theta_y$ (deg)")

        axes[1, 2].imshow(render_rgb(np.asarray(preview_recon[0])), extent=input_extent_deg)
        axes[1, 2].set_title(f"Reconstruction\nPSNR={float(preview_psnr):.2f} dB")
        axes[1, 2].set_xlabel(r"$\theta_x$ (deg)")
        axes[1, 2].set_ylabel(r"$\theta_y$ (deg)")

        psf_vmax = float(np.max(np.asarray(optimized_sensor_psf)))
        psf_artist = None
        for idx, wavelength_um in enumerate(np.asarray(wavelengths_um)):
            ax = axes[2, idx]
            sensor_psf = np.asarray(optimized_sensor_psf[idx])
            psf_artist = ax.imshow(
                sensor_psf,
                cmap="inferno",
                extent=sensor_extent_um,
                vmin=0.0,
                vmax=psf_vmax,
            )
            ax.set_title(f"Sensor PSF @ {float(wavelength_um):.3f} um")
            ax.set_xlabel("x (um)")
            ax.set_ylabel("y (um)")
        assert psf_artist is not None
        psf_cbar_ax = fig.add_axes((0.88, 0.27, 0.015, 0.20))
        fig.colorbar(psf_artist, cax=psf_cbar_ax, label="PSF Intensity")

        sensor_channel_vmax = float(np.max(np.asarray(preview_spectral_sensor[0])))
        sensor_channel_artist = None
        for idx, wavelength_um in enumerate(np.asarray(wavelengths_um)):
            ax = axes[3, idx]
            sensor_slice = np.asarray(preview_spectral_sensor[0, idx])
            sensor_channel_artist = ax.imshow(
                sensor_slice,
                cmap="cividis",
                extent=sensor_extent_um,
                vmin=0.0,
                vmax=sensor_channel_vmax,
            )
            ax.set_title(f"Sensor Channel @ {float(wavelength_um):.3f} um")
            ax.set_xlabel("x (um)")
            ax.set_ylabel("y (um)")
        assert sensor_channel_artist is not None
        sensor_cbar_ax = fig.add_axes((0.88, 0.02, 0.015, 0.20))
        fig.colorbar(sensor_channel_artist, cax=sensor_cbar_ax, label="Sensor Intensity")

        fig.savefig(PLOT_PATH, dpi=150)
        plt.close(fig)
        print(f"saved: {PLOT_PATH}")

        num_preview_examples = min(4, preview_images.shape[0])
        preview_fig, preview_axes = plt.subplots(3, 4, figsize=(14.0, 9.0))
        row_titles = ("Ground Truth", "Mono Sensor Output", "Reconstruction")
        for row_idx, row_title in enumerate(row_titles):
            preview_axes[row_idx, 0].set_ylabel(row_title, fontsize=11)
        for col_idx in range(4):
            if col_idx < num_preview_examples:
                preview_axes[0, col_idx].imshow(render_rgb(np.asarray(preview_images[col_idx])))
                preview_axes[1, col_idx].imshow(np.asarray(preview_mono[col_idx]), cmap="magma")
                preview_axes[2, col_idx].imshow(render_rgb(np.asarray(preview_recon[col_idx])))
                preview_axes[0, col_idx].set_title(f"Example {col_idx + 1}")
            for row_idx in range(3):
                ax = preview_axes[row_idx, col_idx]
                ax.set_xticks([])
                ax.set_yticks([])
                if col_idx >= num_preview_examples:
                    ax.axis("off")
        preview_fig.tight_layout()
        preview_fig.savefig(PREVIEW_GRID_PATH, dpi=150)
        plt.close(preview_fig)
        print(f"saved: {PREVIEW_GRID_PATH}")


if __name__ == "__main__":
    main()
