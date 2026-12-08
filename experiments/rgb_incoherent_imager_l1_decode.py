#!/usr/bin/env python3
"""Matrix-free L1/DCT decoding for saved RGB incoherent-imager results.

The historical decoder differentiated through the forward model with JAX
autodiff.  This implementation keeps the same FISTA objective and CLI, but
constructs the gradient from the explicit matrix-free adjoint instead:

    coefficients --IDCT--> spectral cube --PSF convolution--> measurements
    residual --adjoint PSF convolution--> cube --DCT--> coefficient gradient

This avoids materialising the sensing matrix and makes the scaling of the
decoder explicit for the larger E2E dimensions.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

import jax
import jax.numpy as jnp
import fouriax as fx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Decode saved RGB incoherent-imager artifacts with summed measurements and matrix-free FISTA."
    )
    parser.add_argument(
        "--artifact-dir",
        action="append",
        required=True,
        help="Artifact directory. Repeat this option to decode multiple artifacts.",
    )
    parser.add_argument("--lambda-reg", type=float, default=1e-4, help="L1 weight (paper: 1e-4)")
    parser.add_argument("--step-size", type=float, default=0.05, help="FISTA step (paper: 0.05)")
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for decoder outputs. Defaults to each artifact directory.",
    )
    parser.add_argument("--no-plot", action="store_true", help="Skip reconstruction plot files.")
    parser.add_argument(
        "--noise-level",
        type=float,
        default=0.01,
        help="add Gaussian noise to the summed measurement with std = noise_level * "
        "mean |measurement| (same model as the end-to-end runs; paper: 0.01; 0 = noise-free)",
    )
    parser.add_argument("--noise-seed", type=int, default=0)
    return parser.parse_args()


def load_summary(artifact_dir: Path) -> dict[str, Any]:
    summary_files = sorted(artifact_dir.glob("*_summary.json"))
    if not summary_files:
        raise FileNotFoundError(f"No *_summary.json found in {artifact_dir}")
    with summary_files[0].open() as handle:
        return json.load(handle)


def resolve_project_path(raw_path: str | Path | None) -> Path | None:
    """Resolve paths embedded in artifacts created on the original machine."""

    if raw_path is None:
        return None
    path = Path(raw_path).expanduser()
    if path.exists():
        return path

    # The saved summaries contain absolute paths from the original checkout.
    # Re-root paths at this checkout when they contain the experiments folder.
    try:
        experiments_index = path.parts.index("experiments")
    except ValueError:
        experiments_index = -1
    if experiments_index >= 0:
        candidate = PROJECT_ROOT.joinpath(*path.parts[experiments_index:])
        if candidate.exists():
            return candidate

    return None


def load_result_npz(artifact_dir: Path, summary: dict[str, Any]) -> dict[str, np.ndarray]:
    result_path = resolve_project_path(summary.get("results_npz"))
    if result_path is None:
        local_npz = sorted(artifact_dir.glob("*.npz"))
        if len(local_npz) != 1:
            raise FileNotFoundError(
                f"Could not resolve results_npz={summary.get('results_npz')!r} and found {len(local_npz)} NPZ files in {artifact_dir}"
            )
        result_path = local_npz[0]
    with np.load(result_path) as loaded:
        return {key: np.asarray(loaded[key]) for key in loaded.files}


def logit_from_bounded(value: np.ndarray, lower: float, upper: float) -> np.ndarray:
    fraction = (np.asarray(value, dtype=np.float32) - lower) / (upper - lower)
    fraction = np.clip(fraction, 1e-6, 1.0 - 1e-6)
    return np.log(fraction / (1.0 - fraction)).astype(np.float32)


def _fallback_meta_atom_path() -> Path:
    return PROJECT_ROOT / "experiments" / "data" / "meta_atoms" / "square_pillar_0p7um_cell_sweep_results.npz"


def load_square_pillar_library(npz_path: Path) -> fx.MetaAtomLibrary:
    """Load the same square-pillar LUT used by the proxy optimizer."""

    with np.load(npz_path) as data:
        freqs_hz = np.asarray(data["freqs"], dtype=np.float64).reshape(-1)
        side_lengths_m = np.asarray(data["side_lengths"], dtype=np.float64).reshape(-1)
        trans = np.asarray(data["trans"], dtype=np.float64)
        phase = np.asarray(data["phase"], dtype=np.float64)

    wavelengths_um = (299_792_458.0 / freqs_hz) * 1e6
    side_lengths_um = side_lengths_m * 1e6
    wav_order = np.argsort(wavelengths_um)
    side_order = np.argsort(side_lengths_um)
    wavelengths_um = wavelengths_um[wav_order]
    side_lengths_um = side_lengths_um[side_order]
    trans = trans[side_order, :][:, wav_order]
    phase = phase[side_order, :][:, wav_order]
    # Keep the reconstructed LUT compatible with fouriax's passive-library
    # validation, matching the optimization experiment's loader.
    transmission_complex = np.minimum(trans, 1.0).T * np.exp(1j * phase.T)
    return fx.MetaAtomLibrary.from_complex(
        wavelengths_um=jnp.asarray(wavelengths_um, dtype=jnp.float32),
        parameter_axes=(jnp.asarray(side_lengths_um, dtype=jnp.float32),),
        transmission_complex=jnp.asarray(transmission_complex),
    )


import subprocess as _sp  # noqa: E402

# fouriax >= 0.2 always uses the full first RS kernel with the (1 + i/(k r)) factor.
RS_KERNEL = "full (1 + i/(k r))"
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


def rebuild_sensor_psf(
    artifact_dir: Path,
    summary: dict[str, Any],
    arrays: dict[str, np.ndarray],
    device: str,
) -> np.ndarray:
    """Recreate the saved proxy sensor PSF when an older artifact lacks it."""

    if "optimized_sensor_psf" in arrays:
        psf = np.asarray(arrays["optimized_sensor_psf"], dtype=np.float32)
        if psf.ndim != 3:
            raise ValueError(f"optimized_sensor_psf must have shape (wavelength, y, x), got {psf.shape}")
        return psf

    try:
        gpu_devices = jax.devices("gpu")
    except RuntimeError:
        gpu_devices = []
    if device == "gpu" and not gpu_devices:
        raise RuntimeError("--device gpu was requested, but JAX reports no GPU device")
    selected_device = gpu_devices[0] if device == "gpu" else jax.devices("cpu")[0]

    wavelength_key = "wavelengths" if "wavelengths" in arrays else "wavelengths_um"
    wavelengths = np.asarray(arrays[wavelength_key], dtype=np.float32)
    sensor_shape = tuple(int(v) for v in summary["sensor_shape"])
    mask_shape = tuple(int(v) for v in summary["mask_shape"])
    sensor_dx = float(summary["sensor_dx_um"])
    mask_dx = float(summary["mask_dx_um"])
    distance = float(summary["distance_um"])
    propagation_mode = str(summary.get("propagation_mode", "asm")).lower()
    # Rebuild the PSFs with the mask sampling the optimization used.
    input_sampling = summary.get("mask_resample", "bilinear")
    samples_per_cell = summary.get("samples_per_cell")
    if propagation_mode not in {"asm", "rs"}:
        raise ValueError(
            f"Unsupported propagation_mode={propagation_mode!r} in {artifact_dir}; "
            "expected 'asm' or 'rs'"
        )

    library_path = resolve_project_path(summary.get("npz_path"))
    if library_path is None:
        library_path = _fallback_meta_atom_path()
    if not library_path.exists():
        raise FileNotFoundError(
            f"Could not locate the meta-atom library referenced by {summary.get('npz_path')!r}; tried {library_path}"
        )

    with jax.default_device(selected_device):
        library = load_square_pillar_library(library_path)
        spectrum = fx.Spectrum.from_array(wavelengths)
        mask_grid = fx.Grid.from_extent(
            nx=mask_shape[1], ny=mask_shape[0], dx_um=mask_dx, dy_um=mask_dx
        )
        sensor_grid = fx.Grid.from_extent(
            nx=sensor_shape[1], ny=sensor_shape[0], dx_um=sensor_dx, dy_um=sensor_dx
        )
        propagation = fx.plan_propagation(
            mode=propagation_mode,
            grid=mask_grid,
            spectrum=spectrum,
            distance_um=distance,
            input_sampling=input_sampling,
            samples_per_cell=None if samples_per_cell is None else int(samples_per_cell),
        )
        sensor_array = fx.DetectorArray(
            detector_grid=sensor_grid,
            qe_curve=1.0,
            sum_wavelengths=False,
        )
        plane_wave = fx.Field.plane_wave(grid=mask_grid, spectrum=spectrum)

        side_axis = np.asarray(library.parameter_axes[0], dtype=np.float32)
        side_map = np.asarray(arrays["optimized_side_map_um"], dtype=np.float32)
        raw_side = logit_from_bounded(side_map, float(side_axis.min()), float(side_axis.max()))
        meta_layer = fx.MetaAtomInterpolationLayer(
            library=library,
            raw_geometry_params=jnp.asarray(raw_side),
            min_geometry_params=jnp.asarray([side_axis.min()], dtype=jnp.float32),
            max_geometry_params=jnp.asarray([side_axis.max()], dtype=jnp.float32),
        )
        imager = fx.PSFImager.for_far_field(
            optical_layer=meta_layer,
            propagator=propagation,
            output_distance_um=distance,
            mode="psf",
        )
        # The interpolation layer expects a raw parameter map and internally
        # applies the bounded sigmoid used by the optimizer.
        psf_field = imager.build_psf(plane_wave).data.astype(jnp.float32)
        # Kernel binning as recorded by the optimization run.
        read_psf = _make_read_psf(sensor_array, sensor_grid, summary.get("psf_kernel", "detector"))
        psf_sensor = read_psf(
            imager, fx.Intensity(data=psf_field, grid=mask_grid, spectrum=spectrum)
        )

    return np.asarray(psf_sensor, dtype=np.float32)


def build_dct_sensing_operator(
    sensor_conv: fx.LinearOperator,
    *,
    num_wavelengths: int,
    sensor_size_px: int,
) -> fx.LinearOperator:
    """Compose an exact PSF operator with an orthonormal DCT and wavelength sum."""

    in_shape = (num_wavelengths * sensor_size_px * sensor_size_px,)
    out_shape = (sensor_size_px * sensor_size_px,)
    def matvec_fn(coefficients: jax.Array) -> jax.Array:
        cube = jax.scipy.fft.idctn(
            coefficients.reshape(num_wavelengths, sensor_size_px, sensor_size_px),
            type=2,
            axes=(-2, -1),
            norm="ortho",
        )
        sensed = sensor_conv.matvec(cube)
        return jnp.real(jnp.sum(sensed, axis=0)).reshape(out_shape).astype(jnp.float32)

    def rmatvec_fn(sensor_residual: jax.Array) -> jax.Array:
        residual = sensor_residual.reshape(sensor_size_px, sensor_size_px)
        residual_cube = jnp.broadcast_to(residual, sensor_conv.out_shape)
        backprojected = sensor_conv.rmatvec(residual_cube)
        coefficients = jax.scipy.fft.dctn(
            backprojected,
            type=2,
            axes=(-2, -1),
            norm="ortho",
        )
        return jnp.real(coefficients).reshape(in_shape).astype(jnp.float32)

    return fx.LinearOperator(
        in_shape=in_shape,
        out_shape=out_shape,
        in_dtype=jnp.float32,
        out_dtype=jnp.float32,
        matvec_fn=matvec_fn,
        rmatvec_fn=rmatvec_fn,
    )


def soft_threshold(values: jnp.ndarray, threshold: float) -> jnp.ndarray:
    return jnp.sign(values) * jnp.maximum(jnp.abs(values) - threshold, 0.0)


def fista_matrix_free_reconstruct(
    operator: fx.LinearOperator,
    coefficient_shape: tuple[int, int, int],
    y_obs: np.ndarray,
    lambda_reg: float,
    step_size: float,
    max_iter: int,
    tol: float,
    log_every: int,
) -> dict[str, Any]:
    """Solve 0.5||A alpha-y||_2^2 + lambda||alpha||_1 with matrix-free FISTA."""

    y_obs_jax = jnp.asarray(np.asarray(y_obs, dtype=np.float32).reshape(-1))
    alpha_size = int(np.prod(operator.in_shape))
    alpha_prev = jnp.zeros(alpha_size, dtype=jnp.float32)
    alpha_accel = alpha_prev
    t_prev = jnp.asarray(1.0, dtype=jnp.float32)

    forward_jit = jax.jit(operator.matvec)
    adjoint_jit = jax.jit(operator.rmatvec)

    def loss_fn(alpha: jnp.ndarray) -> jnp.ndarray:
        residual = forward_jit(alpha) - y_obs_jax
        return 0.5 * jnp.sum(residual * residual)

    loss_jit = jax.jit(loss_fn)
    losses: list[float] = []
    residuals: list[float] = []
    changes: list[float] = []
    l1_norms: list[float] = []

    start_time = time.perf_counter()
    iterations = 0
    for iteration in range(1, max_iter + 1):
        residual_at_accel = forward_jit(alpha_accel) - y_obs_jax
        gradient = adjoint_jit(residual_at_accel)
        alpha_candidate = soft_threshold(
            alpha_accel - step_size * gradient,
            lambda_reg * step_size,
        )
        t_new = 0.5 * (1.0 + jnp.sqrt(1.0 + 4.0 * t_prev * t_prev))
        alpha_next = alpha_candidate + ((t_prev - 1.0) / t_new) * (alpha_candidate - alpha_prev)

        loss_value = float(loss_jit(alpha_candidate))
        residual_value = float(jnp.linalg.norm(forward_jit(alpha_candidate) - y_obs_jax))
        change_value = float(
            jnp.linalg.norm(alpha_candidate - alpha_prev) / (jnp.linalg.norm(alpha_prev) + 1e-10)
        )
        l1_value = float(jnp.sum(jnp.abs(alpha_candidate)))
        losses.append(loss_value)
        residuals.append(residual_value)
        changes.append(change_value)
        l1_norms.append(l1_value)
        iterations = iteration

        if iteration == 1 or iteration % max(1, log_every) == 0 or iteration == max_iter:
            print(
                f"  iter={iteration:4d} loss={loss_value:.6e} residual={residual_value:.6e} "
                f"change={change_value:.6e} l1={l1_value:.6e}"
            )

        alpha_prev = alpha_candidate
        alpha_accel = alpha_next
        t_prev = t_new
        if change_value < tol:
            print(f"  converged at iter={iteration} (relative coefficient change {change_value:.3e})")
            break

    reconstruction = jax.scipy.fft.idctn(
        alpha_prev.reshape(coefficient_shape),
        type=2,
        axes=(-2, -1),
        norm="ortho",
    )
    return {
        "coefficients": np.asarray(alpha_prev),
        "reconstruction": np.asarray(reconstruction),
        "iterations": iterations,
        "elapsed_seconds": time.perf_counter() - start_time,
        "losses": losses,
        "residuals": residuals,
        "changes": changes,
        "l1_norms": l1_norms,
    }


def rgb_for_plot(cube: np.ndarray) -> np.ndarray:
    rgb = np.moveaxis(np.asarray(cube, dtype=np.float32), 0, -1)
    return np.clip(rgb, 0.0, 1.0)


def save_plot(
    output_dir: Path,
    artifact_name: str,
    objective_name: str,
    ground_truth: np.ndarray,
    measurement: np.ndarray,
    reconstruction: np.ndarray,
    lambda_reg: float,
    step_size: float,
    mse: float,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    axes[0, 0].imshow(rgb_for_plot(ground_truth))
    axes[0, 0].set_title("RGB overlap input")
    axes[0, 1].imshow(measurement, cmap="gray")
    axes[0, 1].set_title("Summed measurement")
    axes[1, 0].imshow(rgb_for_plot(reconstruction))
    axes[1, 0].set_title("L1/DCT reconstruction")
    axes[1, 1].imshow(np.mean(np.abs(reconstruction - ground_truth), axis=0), cmap="magma")
    axes[1, 1].set_title("Mean absolute error")
    for axis in axes.flat:
        axis.set_axis_off()
    figure.suptitle(
        f"objective={objective_name} | lambda={lambda_reg:.2e} | step={step_size:.2e} | mse={mse:.4e}"
    )
    for extension in ("png", "pdf", "svg"):
        figure.savefig(output_dir / f"lasso_dct_reconstruction.{extension}", dpi=160)
    plt.close(figure)
    # Keep a native-resolution RGB reconstruction alongside the diagnostic
    # four-panel figure so other figures can use the decoded image
    # without cropping or resampling a composite plot.
    plt.imsave(output_dir / "reconstruction_rgb.png", rgb_for_plot(reconstruction))
    print(f"  wrote {output_dir / 'lasso_dct_reconstruction.png'}")
    print(f"  wrote {output_dir / 'reconstruction_rgb.png'}")


def decode_artifact(artifact_dir: Path, args: argparse.Namespace, output_dir: Path) -> dict[str, Any]:
    summary = load_summary(artifact_dir)
    arrays = load_result_npz(artifact_dir, summary)
    required = {"rgb_overlap_input", "rgb_overlap_imaged"}
    missing = sorted(required.difference(arrays))
    if missing:
        raise KeyError(f"{artifact_dir} is missing required result arrays: {missing}")
    if "wavelengths" not in arrays and "wavelengths_um" not in arrays:
        raise KeyError(f"{artifact_dir} is missing required wavelength array ('wavelengths' or 'wavelengths_um')")

    objective_name = str(summary.get("objective", "unknown"))
    lambda_reg, step_size = args.lambda_reg, args.step_size
    if lambda_reg < 0 or step_size <= 0:
        raise ValueError("lambda-reg must be non-negative and step-size must be positive")

    ground_truth = np.asarray(arrays["rgb_overlap_input"], dtype=np.float32)
    rgb_overlap_imaged = np.asarray(arrays["rgb_overlap_imaged"], dtype=np.float32)
    measurement = np.sum(rgb_overlap_imaged, axis=0)
    noise_std = 0.0
    if args.noise_level > 0:
        noise_std = float(args.noise_level * np.mean(np.abs(measurement)))
        rng = np.random.default_rng(args.noise_seed)
        measurement = measurement + noise_std * rng.standard_normal(measurement.shape).astype(
            measurement.dtype
        )
    sensor_psf = rebuild_sensor_psf(artifact_dir, summary, arrays, args.device)
    if sensor_psf.shape != ground_truth.shape:
        raise ValueError(
            f"PSF/input shape mismatch in {artifact_dir}: psf={sensor_psf.shape}, input={ground_truth.shape}"
        )

    print(f"Decoding {artifact_dir}")
    print(f"  objective={objective_name}, PSF source={'saved NPZ' if 'optimized_sensor_psf' in arrays else 'rebuilt'}")
    print(f"  dimensions={ground_truth.shape}, lambda={lambda_reg:.3e}, step={step_size:.3e}")
    sensor_pixel_area_um2 = float(summary["sensor_dx_um"]) ** 2
    sensor_operator = fx.PSFImager.linear_operator_from_psf(
        sensor_psf / sensor_pixel_area_um2,
        num_wavelengths=ground_truth.shape[0],
        cache="otf",
        flatten=False,
        pixel_area_um2=sensor_pixel_area_um2,
    )
    operator = build_dct_sensing_operator(
        sensor_operator,
        num_wavelengths=ground_truth.shape[0],
        sensor_size_px=ground_truth.shape[-1],
    )
    coefficient_shape = tuple(int(v) for v in ground_truth.shape)


    # A direct adjoint identity check is a useful smoke check for the restored
    # matrix-free path and does not create or require a test file.
    rng = np.random.default_rng(0)
    random_coefficients = rng.standard_normal(np.prod(operator.in_shape)).astype(np.float32)
    random_residual = rng.standard_normal(np.prod(operator.out_shape)).astype(np.float32)
    lhs = float(jnp.vdot(operator.matvec(jnp.asarray(random_coefficients)), jnp.asarray(random_residual)))
    rhs = float(jnp.vdot(jnp.asarray(random_coefficients), operator.rmatvec(jnp.asarray(random_residual))))
    print(f"  adjoint check: <Ax,y>-<x,A*y>={lhs - rhs:.3e}")

    result = fista_matrix_free_reconstruct(
        operator,
        coefficient_shape,
        measurement,
        lambda_reg=lambda_reg,
        step_size=step_size,
        max_iter=args.max_iter,
        tol=args.tol,
        log_every=args.log_every,
    )
    reconstruction = np.asarray(result["reconstruction"], dtype=np.float32)
    clipped_reconstruction = np.clip(reconstruction, 0.0, 1.0)
    mse = float(np.mean((clipped_reconstruction - ground_truth) ** 2))
    nonzero_coefficients = int(np.count_nonzero(np.abs(result["coefficients"]) > 1e-6))

    output_dir.mkdir(parents=True, exist_ok=True)
    output_summary = {
        "artifact_dir": str(artifact_dir),
        "objective": objective_name,
        "decoder": "matrix_free_fista_l1_dct",
        "mask_resample": summary.get("mask_resample", "bilinear"),
        "psf_kernel": summary.get("psf_kernel", "detector"),
        "rs_kernel": RS_KERNEL,
        "fouriax": FOURIAX_RELEASE,
        "code_commit": CODE_COMMIT,
        "lambda_reg": lambda_reg,
        "noise_level": float(args.noise_level),
        "noise_seed": int(args.noise_seed),
        "noise_std": noise_std,
        "noise_model": "Gaussian, std = noise_level * mean |summed measurement|",
        "step_size": step_size,
        "max_iter": args.max_iter,
        "tol": args.tol,
        "device": args.device,
        "dimensions": list(ground_truth.shape),
        "mse": mse,
        "iterations": result["iterations"],
        "elapsed_seconds": result["elapsed_seconds"],
        "nonzero_coefficients_at_1e-6": nonzero_coefficients,
        "adjoint_error": lhs - rhs,
        "losses": result["losses"],
        "residuals": result["residuals"],
        "changes": result["changes"],
        "l1_norms": result["l1_norms"],
    }
    with (output_dir / "l1_dct_decode_summary.json").open("w") as handle:
        json.dump(output_summary, handle, indent=2)
    np.savez_compressed(
        output_dir / "l1_dct_decode_arrays.npz",
        coefficients=np.asarray(result["coefficients"], dtype=np.float32),
        reconstruction=reconstruction,
        clipped_reconstruction=clipped_reconstruction,
        measurement=measurement,
        ground_truth=ground_truth,
    )
    if not args.no_plot:
        save_plot(
            output_dir,
            artifact_dir.name,
            objective_name,
            ground_truth,
            measurement,
            clipped_reconstruction,
            lambda_reg,
            step_size,
            mse,
        )
    print(
        f"  result: mse={mse:.4e}, iterations={result['iterations']}, "
        f"nonzero_coefficients={nonzero_coefficients}, elapsed={result['elapsed_seconds']:.1f}s"
    )
    return output_summary


def main() -> None:
    args = parse_args()
    for artifact_string in args.artifact_dir:
        artifact_dir = Path(artifact_string).expanduser().resolve()
        if not artifact_dir.is_dir():
            raise NotADirectoryError(artifact_dir)
        output_dir = (
            args.output_dir.expanduser().resolve() / artifact_dir.name
            if args.output_dir is not None
            else artifact_dir
        )
        decode_artifact(artifact_dir, args, output_dir)


if __name__ == "__main__":
    main()
