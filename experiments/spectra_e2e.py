"""Fig. 5 / Table III: end-to-end super-pixel spectrometer (metasurface + MLP decoder).

A 20 x 20 square-pillar metasurface (0.7 um pitch) over a 4 x 4 detector (3.5 um
pixels, z = 3 um) is trained jointly with a residual-MLP decoder to reconstruct the
94-band Indian Pines spectra (0.8-1.7 um) of single pixels.

- Forward model: a unit plane wave per band passes the metasurface (meta-atom library
  interpolation) and is propagated by Rayleigh-Sommerfeld on the fouriax sampling
  planner's grid (Nyquist factor 4, uniform cells). The super-pixel is embedded at the
  centre of an opaque F x F super-pixel domain (F = 5) and the detector-plane intensity
  is folded onto one period: the centre-patch intensity of an array of identical,
  mutually incoherent super-pixels carrying the same spectrum.
- Detector reading: band-resolved detector power divided by the power incident on the
  super-pixel aperture, times one gain for all bands (incident-power normalization),
  so transmission differences between bands are kept; the measurement is the sum over
  bands weighted by the spectrum, plus Gaussian noise at 2 % of its mean.
- Training: 30 epochs of PCA pre-optimization of the metasurface (D-optimality of the
  16-component PCA coefficients), then 50 epochs end to end (MSE).
- Split: validation is every pixel of 10 evenly spaced 2-row bands of the image; one
  guard row on each side of a band is left out of training.

The defaults are the paper's Fig. 5 run (37 min on an A100):

    .venv/bin/python experiments/spectra_e2e.py --artifacts-dir <dir>

Table III then comes from `superpixel_crosstalk.py` on the run folder.
"""

from __future__ import annotations

import argparse
import dataclasses as dc
import json
import re
import subprocess
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import jax
import jax.numpy as jnp
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import optax
from flax import linen as nn
from flax import serialization
from matplotlib.gridspec import GridSpec
from scipy.io import loadmat
from sklearn.decomposition import PCA

import fouriax as fx

EXPERIMENTS_ROOT = Path(__file__).resolve().parent
EXPERIMENTS_DATA_DIR = EXPERIMENTS_ROOT / "data"
EXPERIMENTS_ARTIFACTS_DIR = EXPERIMENTS_ROOT / "artifacts"
REPO_ROOT = EXPERIMENTS_ROOT.parent
INDIAN_PINES_WIDTH = 145  # the image is 145 x 145 pixels

INDIAN_PINES_LABEL_NAMES: dict[int, str] = {
    0: "Unlabeled",
    1: "Alfalfa",
    2: "Corn-notill",
    3: "Corn-mintill",
    4: "Corn",
    5: "Grass-pasture",
    6: "Grass-trees",
    7: "Grass-pasture-mowed",
    8: "Hay-windrowed",
    9: "Oats",
    10: "Soybean-notill",
    11: "Soybean-mintill",
    12: "Soybean-clean",
    13: "Wheat",
    14: "Woods",
    15: "Buildings-Grass-Trees-Drives",
    16: "Stone-Steel-Towers",
}


@dc.dataclass
class SpectraE2EConfig:
    """Run settings (defaults: the paper's Fig. 5 run); saved to config.json."""

    device: str = "gpu"
    spectra_path: str = str(EXPERIMENTS_DATA_DIR / "indian_pines" / "indian_pines_flat.npy")
    wavelengths_path: str = str(EXPERIMENTS_DATA_DIR / "indian_pines" / "wavelengths.npy")
    labels_path: str = str(EXPERIMENTS_DATA_DIR / "indian_pines" / "Indian_pines_gt.mat")
    meta_atom_npz: str = str(
        EXPERIMENTS_DATA_DIR / "meta_atoms" / "square_pillar_0p7um_cell_sweep_results.npz"
    )
    artifacts_dir: str = ""
    seed: int = 0
    wavelength_min_nm: float = 800.0
    wavelength_max_nm: float = 1700.0
    batch_size: int = 256
    epochs: int = 50
    optical_lr: float = 0.05
    decoder_lr: float = 0.001
    gradient_clip: float = 1.0
    noise_level: float = 0.02
    preopt_pca_components: int = 16
    preopt_center_spectra: bool = True
    preopt_batch_size: int = 256
    preopt_epochs: int = 30
    preopt_lr: float = 0.02
    decoder_activation: str = "gelu"
    hidden_dims: tuple[int, ...] = (256, 256, 256)
    preview_count: int = 500
    preview_seed: int = 20260910
    sensor_size_px: int = 4
    sensor_dx_um: float = 3.5
    meta_dx_um: float = 0.7
    distance_um: float = 3.0
    speed_of_light: float = 299_792_458.0
    # Detector gain common to all bands. It sets the mean detector signal to that of an
    # earlier per-band-normalized model (mean band sum 0.3759 at mean throughput 0.2786).
    sensor_gain: float = 1.349
    periodic_fold: int = 5
    nyquist_factor: float = 4.0
    min_padding_factor: float = 1.0
    holdout_lines: tuple[int, int, int] = (10, 2, 6)  # bands, rows per band, first row
    holdout_guard: int = 1
    plot: bool = True

    # Filled at runtime and saved only to config.json.
    selected_device_platform: str = ""
    selected_device_kind: str = ""
    train_shape: list[int] = dc.field(default_factory=list)
    val_shape: list[int] = dc.field(default_factory=list)
    wavelengths_nm: list[float] = dc.field(default_factory=list)
    meta_size_px: int = 0
    optical_grid_shape: list[int] = dc.field(default_factory=list)
    sensor_grid_shape: list[int] = dc.field(default_factory=list)
    measurement_shape: list[int] = dc.field(default_factory=list)
    incident_power_um2: float = 0.0
    holdout_rows: list[int] = dc.field(default_factory=list)
    guard_rows: list[int] = dc.field(default_factory=list)
    propagation_grids: dict[str, Any] = dc.field(default_factory=dict)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dc.asdict(self), indent=2))


@dc.dataclass
class SpectraE2EResult:
    optim_result: fx.optim.MinibatchOptimizationResult
    preopt_result: fx.optim.MinibatchOptimizationResult | None
    preopt_best_optical_params: np.ndarray | None
    best_optical_params: np.ndarray
    final_optical_params: np.ndarray
    optimized_side_lengths_um: np.ndarray
    optimized_field_psf: np.ndarray
    optimized_sensor_psf: np.ndarray
    preview_target: np.ndarray
    preview_measurement: np.ndarray
    preview_reconstruction: np.ndarray
    preview_spectral_sensor: np.ndarray
    preview_label_ids: np.ndarray
    preview_label_names: np.ndarray
    preview_flat_indices: np.ndarray
    preview_mse: float
    mean_train_spectrum: np.ndarray
    pca_mean_spectrum: np.ndarray | None
    pca_basis: np.ndarray | None
    pca_explained_variance: np.ndarray | None
    pca_explained_variance_ratio: np.ndarray | None

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        train_loss_history = np.asarray(self.optim_result.train_loss_history, dtype=np.float32)
        val_steps = np.asarray(
            [record.step for record in self.optim_result.validation_history], dtype=np.int32
        )
        val_loss_history = np.asarray(
            [record.loss for record in self.optim_result.validation_history],
            dtype=np.float32,
        )
        val_train_loss_at_eval = np.asarray(
            [train_loss_history[step] for step in val_steps],
            dtype=np.float32,
        )
        final_val_loss = self.optim_result.final_validation_loss

        payload: dict[str, np.ndarray] = {
            "train_loss_history": train_loss_history,
            "val_steps": val_steps,
            "val_loss_history": val_loss_history,
            "val_train_loss_at_eval": val_train_loss_at_eval,
            "best_epoch": np.asarray(
                -1 if self.optim_result.best_epoch is None else self.optim_result.best_epoch,
                dtype=np.int32,
            ),
            "best_step": np.asarray(
                self.optim_result.best_step,
                dtype=np.int32,
            ),
            "best_val_loss": np.asarray(self.optim_result.best_value, dtype=np.float32),
            "final_train_loss": np.asarray(self.optim_result.final_train_loss, dtype=np.float32),
            "final_val_loss": np.asarray(final_val_loss, dtype=np.float32),
            "preview_mse": np.asarray(self.preview_mse, dtype=np.float32),
            "best_optical_params": self.best_optical_params,
            "final_optical_params": self.final_optical_params,
            "optimized_side_lengths_um": self.optimized_side_lengths_um,
            "optimized_field_psf": self.optimized_field_psf,
            "optimized_sensor_psf": self.optimized_sensor_psf,
            "preview_target": self.preview_target,
            "preview_measurement": self.preview_measurement,
            "preview_reconstruction": self.preview_reconstruction,
            "preview_spectral_sensor": self.preview_spectral_sensor,
            "preview_label_ids": self.preview_label_ids,
            "preview_label_names": self.preview_label_names,
            "preview_flat_indices": self.preview_flat_indices,
            "mean_train_spectrum": self.mean_train_spectrum,
        }
        if self.preopt_result is not None:
            payload["preopt_train_loss_history"] = np.asarray(
                self.preopt_result.train_loss_history,
                dtype=np.float32,
            )
            payload["preopt_best_metric_value"] = np.asarray(
                self.preopt_result.best_value,
                dtype=np.float32,
            )
            payload["preopt_final_train_loss"] = np.asarray(
                self.preopt_result.final_train_loss,
                dtype=np.float32,
            )
            payload["preopt_best_epoch"] = np.asarray(
                -1 if self.preopt_result.best_epoch is None else self.preopt_result.best_epoch,
                dtype=np.int32,
            )
            payload["preopt_best_step"] = np.asarray(
                self.preopt_result.best_step,
                dtype=np.int32,
            )
            if self.preopt_result.final_validation_loss is not None:
                payload["preopt_final_val_loss"] = np.asarray(
                    self.preopt_result.final_validation_loss,
                    dtype=np.float32,
                )
        if self.preopt_best_optical_params is not None:
            payload["preopt_best_optical_params"] = self.preopt_best_optical_params
        if self.pca_mean_spectrum is not None:
            payload["pca_mean_spectrum"] = self.pca_mean_spectrum
        if self.pca_basis is not None:
            payload["pca_basis"] = self.pca_basis
        if self.pca_explained_variance is not None:
            payload["pca_explained_variance"] = self.pca_explained_variance
        if self.pca_explained_variance_ratio is not None:
            payload["pca_explained_variance_ratio"] = self.pca_explained_variance_ratio
        np.savez_compressed(path, **payload)



class ResidualMLPBlock(nn.Module):
    width: int
    activation: str = "gelu"

    def _apply_activation(self, x: jnp.ndarray) -> jnp.ndarray:
        if self.activation == "relu":
            return nn.relu(x)
        if self.activation == "gelu":
            return nn.gelu(x)
        if self.activation == "silu":
            return nn.silu(x)
        raise ValueError(f"unsupported activation {self.activation!r}")

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        residual = x
        y = nn.LayerNorm()(x)
        y = nn.Dense(self.width)(y)
        y = self._apply_activation(y)
        y = nn.Dense(self.width)(y)
        return residual + y


class SpectralReconResMLP(nn.Module):
    hidden_dims: Sequence[int]
    out_dim: int
    activation: str = "gelu"

    @nn.compact
    def __call__(self, mono: jnp.ndarray) -> jnp.ndarray:
        if mono.ndim > 2:
            x = mono.reshape((mono.shape[0], -1))
        else:
            x = mono
        width = int(self.hidden_dims[0]) if self.hidden_dims else 256
        x = nn.Dense(width)(x)
        for _ in range(max(1, len(self.hidden_dims))):
            x = ResidualMLPBlock(width=width, activation=self.activation)(x)
        x = nn.LayerNorm()(x)
        x = nn.Dense(self.out_dim)(x)
        return nn.sigmoid(x).astype(jnp.float32)



def build_decoder(cfg: SpectraE2EConfig, out_dim: int) -> nn.Module:
    return SpectralReconResMLP(
        hidden_dims=cfg.hidden_dims,
        out_dim=out_dim,
        activation=cfg.decoder_activation,
    )


def select_jax_device(device_name: str) -> jax.Device:
    """Resolve a requested JAX backend, falling back to CPU when unavailable."""
    try:
        return jax.devices(device_name)[0]
    except (RuntimeError, IndexError):
        if device_name != "cpu":
            print(f"requested JAX backend {device_name!r} is not available, falling back to CPU")
        return jax.devices("cpu")[0]


def load_pillar_library(npz_path: Path, *, speed_of_light_m_per_s: float) -> fx.MetaAtomLibrary:
    """Square-pillar meta-atom library, with transmission amplitudes clipped to |t| <= 1.

    The npz holds the simulated sweep: `freqs` (Hz), `side_lengths` (m), `trans`
    (amplitude) and `phase` (rad), each (side length, frequency).
    """
    with np.load(npz_path) as data:
        freqs_hz = np.asarray(data["freqs"], dtype=np.float64).reshape(-1)
        side_lengths_m = np.asarray(data["side_lengths"], dtype=np.float64).reshape(-1)
        trans = np.asarray(data["trans"], dtype=np.float64)
        phase = np.asarray(data["phase"], dtype=np.float64)

    wavelengths_um = (speed_of_light_m_per_s / freqs_hz) * 1e6
    side_lengths_um = side_lengths_m * 1e6
    wav_order = np.argsort(wavelengths_um)
    side_order = np.argsort(side_lengths_um)

    transmission_complex = trans[side_order, :][:, wav_order].T * np.exp(
        1j * phase[side_order, :][:, wav_order].T
    )
    library = fx.MetaAtomLibrary.from_complex(
        wavelengths_um=jnp.asarray(wavelengths_um[wav_order], dtype=jnp.float32),
        parameter_axes=(jnp.asarray(side_lengths_um[side_order], dtype=jnp.float32),),
        transmission_complex=jnp.asarray(transmission_complex),
    )
    transmission = np.asarray(library.transmission_complex())
    magnitude = np.abs(transmission)
    transmission = np.where(magnitude > 1.0, transmission / np.maximum(magnitude, 1.0), transmission)
    return fx.MetaAtomLibrary.from_complex(
        wavelengths_um=library.wavelengths_um,
        parameter_axes=library.parameter_axes,
        transmission_complex=jnp.asarray(transmission),
    )


def load_spectra(cfg: SpectraE2EConfig) -> tuple[np.ndarray, np.ndarray]:
    """All Indian Pines pixel spectra in the band window, (pixels, bands), and the bands (nm).

    Pixels are in row-major image order (flat index = row * 145 + column).
    """
    spectra_path = Path(cfg.spectra_path)
    wavelengths_path = Path(cfg.wavelengths_path)
    if not spectra_path.exists():
        raise FileNotFoundError(f"spectra file not found: {spectra_path}")
    if not wavelengths_path.exists():
        raise FileNotFoundError(f"wavelength file not found: {wavelengths_path}")

    spectra = np.asarray(np.load(spectra_path), dtype=np.float32)
    wavelengths_nm = np.asarray(np.load(wavelengths_path), dtype=np.float32).reshape(-1)
    if spectra.ndim != 2:
        raise ValueError("expected spectra with shape (num_samples, num_wavelengths)")
    if spectra.shape[1] != wavelengths_nm.shape[0]:
        raise ValueError(
            "spectra and wavelength file disagree on the spectral dimension: "
            f"spectra={spectra.shape}, wavelengths={wavelengths_nm.shape}"
        )

    wav_mask = (wavelengths_nm >= cfg.wavelength_min_nm) & (wavelengths_nm <= cfg.wavelength_max_nm)
    if not bool(np.any(wav_mask)):
        raise ValueError(
            "wavelength filter selected no bands: "
            f"[{cfg.wavelength_min_nm:.1f}, {cfg.wavelength_max_nm:.1f}] nm"
        )
    wavelengths_nm = wavelengths_nm[wav_mask]
    spectra = spectra[:, wav_mask]

    order = np.argsort(wavelengths_nm)
    return spectra[:, order], wavelengths_nm[order].astype(np.float32)


def split_rows(
    spectra: np.ndarray, held_rows: np.ndarray, guard_rows: np.ndarray, width: int = INDIAN_PINES_WIDTH
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validation = every pixel of `held_rows`; training excludes held and guard rows.

    Returns train and validation spectra and their flat pixel indices.
    """
    rows = np.arange(spectra.shape[0]) // width
    val_mask = np.isin(rows, held_rows)
    train_mask = ~val_mask & ~np.isin(rows, guard_rows)
    all_idx = np.arange(spectra.shape[0], dtype=np.int32)
    return (
        spectra[train_mask].astype(np.float32),
        spectra[val_mask].astype(np.float32),
        all_idx[train_mask],
        all_idx[val_mask],
    )


def plan_propagation(grid: fx.Grid, spectrum: fx.Spectrum, cfg: SpectraE2EConfig, record: dict):
    """Rayleigh-Sommerfeld propagator over `cfg.distance_um` on the sampling planner's grid.

    The metasurface field enters as uniform 0.7 um cells; the planned grid, samples per
    cell, z_crit and any regime warning are added to `record` under "<nx>x<ny>".
    """
    planned = fx.recommend_nyquist_grid(
        grid, spectrum, cfg.nyquist_factor, cfg.min_padding_factor, input_sampling="cell"
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        propagator = fx.plan_propagation(
            grid=grid,
            spectrum=spectrum,
            distance_um=cfg.distance_um,
            mode="rs",
            use_sampling_planner=True,
            nyquist_factor=cfg.nyquist_factor,
            min_padding_factor=cfg.min_padding_factor,
            input_sampling="cell",
        )
    for w in caught:
        warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    record[f"{grid.nx}x{grid.ny}"] = {
        "method": "rs",
        "recommended_method": fx.select_propagator_method(planned, spectrum, cfg.distance_um),
        "planned_grid": [planned.nx, planned.ny],
        "planned_dx_um": planned.dx_um,
        "samples_per_cell": int(round(grid.dx_um / planned.dx_um)),
        "z_crit_um": fx.critical_distance_um(planned, spectrum),
        "regime_warnings": sorted({str(w.message).split("(")[0].strip() for w in caught}),
    }
    return propagator


def gaussian_fisher_information(forward_fn, params: jnp.ndarray, noise_std: float) -> jnp.ndarray:
    """Fisher information of `forward_fn` at `params` under i.i.d. Gaussian noise."""
    fim = fx.analysis.fisher_information(forward_fn, params)
    variance = jnp.ones_like(forward_fn(params)) * jnp.square(jnp.asarray(noise_std))
    return fim / jnp.maximum(jnp.mean(variance), jnp.asarray(1e-12, dtype=fim.dtype))


def optimize_minibatches(**kwargs) -> fx.optim.MinibatchOptimizationResult:
    """fouriax `optimize_minibatches`, keeping only validation records within the training steps.

    fouriax records validation once more after the last epoch, on the same parameters
    as the last epoch's record; it is dropped so the saved histories align by step.
    """
    result = fx.optim.optimize_minibatches(**kwargs)
    n_steps = len(result.train_loss_history)
    return dc.replace(
        result,
        validation_history=[r for r in result.validation_history if r.step < n_steps],
    )


def build_pca_basis(
    train_spectra: np.ndarray,
    *,
    n_components: int,
    center_spectra: bool,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if train_spectra.ndim != 2:
        raise ValueError("expected train_spectra with shape (num_samples, num_wavelengths)")
    mean_spectrum = (
        np.mean(train_spectra, axis=0, dtype=np.float32)
        if center_spectra
        else np.zeros(train_spectra.shape[1], dtype=np.float32)
    )
    centered = train_spectra - mean_spectrum[None, :]
    pca = PCA(
        n_components=min(n_components, train_spectra.shape[0], train_spectra.shape[1]),
        svd_solver="full",
        random_state=seed,
    )
    pca.fit(centered)
    return (
        mean_spectrum,
        np.asarray(pca.components_.T, dtype=np.float32),
        np.asarray(pca.explained_variance_, dtype=np.float32),
        np.asarray(pca.explained_variance_ratio_, dtype=np.float32),
    )



def load_indian_pines_labels(labels_path: Path) -> np.ndarray:
    if not labels_path.exists():
        raise FileNotFoundError(f"Indian Pines label file not found: {labels_path}")
    data = loadmat(labels_path)
    if "indian_pines_gt" not in data:
        raise KeyError("expected key 'indian_pines_gt' in Indian_pines_gt.mat")
    labels = np.asarray(data["indian_pines_gt"], dtype=np.int32)
    if labels.shape != (145, 145):
        raise ValueError(f"expected Indian Pines labels shape (145, 145), got {labels.shape}")
    return labels.reshape(-1)



def select_random_preview_samples(
    val: np.ndarray,
    val_flat_indices: np.ndarray,
    flat_labels: np.ndarray,
    preview_count: int,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select a reproducible random set of labeled validation samples."""

    if preview_count <= 0:
        raise ValueError("preview_count must be positive")
    val_count = int(np.asarray(val).shape[0])
    flat_indices = np.asarray(val_flat_indices, dtype=np.int32)
    if val_count != flat_indices.shape[0]:
        raise ValueError("val and val_flat_indices must have the same leading dimension")
    labels = np.asarray(flat_labels, dtype=np.int32)[flat_indices]
    labeled_positions = np.flatnonzero(labels > 0)
    if labeled_positions.shape[0] < preview_count:
        raise ValueError(
            f"expected at least {preview_count} labeled validation samples, "
            f"found {labeled_positions.shape[0]}"
        )
    chosen_val_indices = np.random.default_rng(seed).choice(
        labeled_positions, size=preview_count, replace=False
    )
    return (
        np.asarray(chosen_val_indices, dtype=np.int32),
        flat_indices[chosen_val_indices],
        labels[chosen_val_indices],
    )


def holdout_line_rows(
    n_lines: int, width: int, offset: int, guard: int, height: int = 145
) -> tuple[np.ndarray, np.ndarray]:
    """Return (held-out rows, guard rows) for evenly spaced scan-line bands.

    Band ``i`` starts at ``round(offset + i * height / n_lines)`` and covers
    ``width`` rows; ``guard`` rows on each side are excluded from training.
    """

    pitch = height / n_lines
    starts = [int(round(offset + i * pitch)) for i in range(n_lines)]
    held = sorted({r for s in starts for r in range(s, s + width) if 0 <= r < height})
    guard_rows = sorted(
        {
            r
            for s in starts
            for r in (*range(s - guard, s), *range(s + width, s + width + guard))
            if 0 <= r < height
        }
        - set(held)
    )
    return np.asarray(held, dtype=np.int32), np.asarray(guard_rows, dtype=np.int32)


def choose_psf_indices(num_wavelengths: int, max_count: int = 4) -> np.ndarray:
    if num_wavelengths <= 0:
        raise ValueError("num_wavelengths must be positive")
    count = min(num_wavelengths, max_count)
    return np.unique(np.round(np.linspace(0, num_wavelengths - 1, count)).astype(np.int32))


def centered_extent(shape: tuple[int, int], dx_um: float) -> list[float]:
    ny, nx = shape
    half_width = 0.5 * nx * dx_um
    half_height = 0.5 * ny * dx_um
    return [-half_width, half_width, -half_height, half_height]


def set_position_axes(ax: plt.Axes, *, extent: list[float], tick_count: int = 3) -> None:
    x_min, x_max, y_min, y_max = extent
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xticks(np.linspace(x_min, x_max, tick_count))
    ax.set_yticks(np.linspace(y_min, y_max, tick_count))
    ax.set_xlabel("x position [um]")
    ax.set_ylabel("y position [um]")


def draw_square_metasurface(
    ax: plt.Axes,
    side_lengths_um: np.ndarray,
    *,
    pitch_um: float,
) -> None:
    ax.set_title("Metasurface Design", fontsize=14, fontweight="bold")
    width_um = side_lengths_um.shape[1] * pitch_um
    height_um = side_lengths_um.shape[0] * pitch_um
    for i in range(side_lengths_um.shape[0]):
        for j in range(side_lengths_um.shape[1]):
            side_um = float(side_lengths_um[i, j])
            center_x = (j + 0.5) * pitch_um - width_um / 2.0
            center_y = (i + 0.5) * pitch_um - height_um / 2.0
            square = patches.Rectangle(
                (center_x - side_um / 2.0, center_y - side_um / 2.0),
                side_um,
                side_um,
                edgecolor="k",
                facecolor="k",
                linewidth=0.2,
            )
            ax.add_patch(square)
    ax.set_xlim(-width_um / 2.0, width_um / 2.0)
    ax.set_ylim(-height_um / 2.0, height_um / 2.0)
    ax.set_aspect("equal")
    ax.set_xlabel("x position [um]")
    ax.set_ylabel("y position [um]")


def save_overview_plot(
    *,
    cfg: SpectraE2EConfig,
    result: SpectraE2EResult,
    output_path: Path,
) -> None:
    wavelengths_nm = np.asarray(cfg.wavelengths_nm, dtype=np.float32)
    psf_indices = choose_psf_indices(wavelengths_nm.shape[0])
    num_preview = min(result.preview_target.shape[0], result.preview_measurement.shape[0], 5)
    sensor_responses = np.asarray(result.preview_measurement[:num_preview], dtype=np.float32)
    sensor_vmin = float(np.min(sensor_responses))
    sensor_vmax = float(np.max(sensor_responses))
    sensor_extent = centered_extent(
        np.asarray(result.preview_measurement[0]).shape,
        cfg.sensor_dx_um,
    )
    psf_extent = centered_extent(
        np.asarray(result.optimized_sensor_psf[0]).shape,
        cfg.sensor_dx_um,
    )

    fig = plt.figure(figsize=(22.0, 12.1), constrained_layout=True)
    with plt.rc_context():
        gs = GridSpec(
            nrows=3,
            ncols=5,
            figure=fig,
            height_ratios=(1.05, 1.0, 1.55),
            width_ratios=(1.0, 1.0, 1.0, 1.0, 1.0),
        )

        side_ax = fig.add_subplot(gs[0, 0])
        side_map = np.asarray(result.optimized_side_lengths_um, dtype=np.float32)
        draw_square_metasurface(side_ax, side_map, pitch_um=cfg.meta_dx_um)

        sensor_psf = np.asarray(result.optimized_sensor_psf, dtype=np.float32)
        for plot_col, psf_idx in enumerate(psf_indices, start=1):
            ax = fig.add_subplot(gs[0, plot_col])
            psf_im = ax.imshow(
                sensor_psf[psf_idx],
                cmap="inferno",
                extent=psf_extent,
                origin="lower",
            )
            ax.set_title(f"Sensor PSF {wavelengths_nm[psf_idx]:.0f} nm")
            set_position_axes(ax, extent=psf_extent)
            fig.colorbar(psf_im, ax=ax, fraction=0.046, pad=0.04, label="Intensity")

        for idx in range(num_preview):
            ax = fig.add_subplot(gs[1, idx])
            mono_im = ax.imshow(
                sensor_responses[idx],
                cmap="magma",
                vmin=sensor_vmin,
                vmax=sensor_vmax,
                extent=sensor_extent,
                origin="lower",
            )
            label_name = str(result.preview_label_names[idx])
            ax.set_title(label_name)
            set_position_axes(ax, extent=sensor_extent)
            fig.colorbar(mono_im, ax=ax, fraction=0.046, pad=0.04, label="Signal")

        spectra_ax = fig.add_subplot(gs[2, 0:2])
        for idx in range(num_preview):
            label_name = str(result.preview_label_names[idx])
            target_norm = result.preview_target[idx] / (np.max(result.preview_target[idx]) + 1e-9)
            recon_norm = result.preview_reconstruction[idx] / (
                np.max(result.preview_reconstruction[idx]) + 1e-9
            )
            (target_line,) = spectra_ax.plot(
                wavelengths_nm,
                target_norm,
                linewidth=1.8,
                label=f"Target: {label_name}",
            )
            spectra_ax.plot(
                wavelengths_nm,
                recon_norm,
                "--",
                color=target_line.get_color(),
                linewidth=1.8,
                label=f"Recon: {label_name}",
            )
        spectra_ax.set_title(
            f"Validation spectral reconstructions "
            f"(Normalized, original MSE {result.preview_mse:.4e})"
        )
        spectra_ax.set_xlabel("Wavelength (nm)")
        spectra_ax.set_ylabel("Reflectance")
        spectra_ax.grid(True, alpha=0.3)
        spectra_ax.legend(ncol=2, fontsize=8)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        for suffix in ("svg", "pdf", "png"):
            fig.savefig(
                output_path.with_suffix(f".{suffix}"),
                dpi=200,
                bbox_inches="tight",
            )
        plt.close(fig)



def run_experiment(cfg: SpectraE2EConfig) -> SpectraE2EResult:
    selected_device = select_jax_device(cfg.device)
    jax.config.update("jax_default_device", selected_device)
    cfg.selected_device_platform = selected_device.platform
    cfg.selected_device_kind = getattr(selected_device, "device_kind", "unknown")
    print(f"device={cfg.selected_device_platform} kind={cfg.selected_device_kind}")

    artifacts_dir = Path(cfg.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    spectra, wavelengths_nm = load_spectra(cfg)
    held_rows, guard_rows = holdout_line_rows(*cfg.holdout_lines, guard=cfg.holdout_guard)
    cfg.holdout_rows = held_rows.tolist()
    cfg.guard_rows = guard_rows.tolist()
    print(f"holdout_rows={cfg.holdout_rows}")
    print(f"guard_rows={cfg.guard_rows}")
    train, val, _train_flat_indices, val_flat_indices = split_rows(spectra, held_rows, guard_rows)
    cfg.train_shape = list(train.shape)
    cfg.val_shape = list(val.shape)
    cfg.wavelengths_nm = wavelengths_nm.astype(np.float32).tolist()

    flat_labels = load_indian_pines_labels(Path(cfg.labels_path))
    preview_val_indices, preview_flat_indices, preview_label_ids = select_random_preview_samples(
        val, val_flat_indices, flat_labels, cfg.preview_count, seed=cfg.preview_seed
    )
    preview_label_names = np.asarray(
        [
            INDIAN_PINES_LABEL_NAMES.get(int(label_id), f"Class {int(label_id)}")
            for label_id in preview_label_ids
        ],
        dtype=str,
    )

    sensor_width_um = cfg.sensor_size_px * cfg.sensor_dx_um
    meta_size_px = int(round(sensor_width_um / cfg.meta_dx_um))
    if meta_size_px <= 0:
        raise ValueError("meta grid size must be positive")
    if abs(meta_size_px * cfg.meta_dx_um - sensor_width_um) > 1e-6:
        raise ValueError("sensor width must be divisible by the meta pitch")
    cfg.meta_size_px = meta_size_px
    cfg.optical_grid_shape = [meta_size_px, meta_size_px]
    cfg.sensor_grid_shape = [cfg.sensor_size_px, cfg.sensor_size_px]
    # A unit-amplitude plane wave carries this power (um^2) through the super-pixel aperture.
    cfg.incident_power_um2 = (meta_size_px * cfg.meta_dx_um) ** 2
    power_scale = cfg.sensor_gain / cfg.incident_power_um2
    print(f"incident-power normalization: power_scale={power_scale:.9g}")

    library = load_pillar_library(
        Path(cfg.meta_atom_npz),
        speed_of_light_m_per_s=cfg.speed_of_light,
    )
    wavelengths_um = jnp.asarray(wavelengths_nm * 1e-3, dtype=jnp.float32)
    if float(jnp.min(wavelengths_um)) < float(jnp.min(library.wavelengths_um)) or float(
        jnp.max(wavelengths_um)
    ) > float(jnp.max(library.wavelengths_um)):
        raise ValueError(
            "requested wavelengths fall outside the meta-atom library range: "
            f"requested=({float(jnp.min(wavelengths_um)):.3f}, {float(jnp.max(wavelengths_um)):.3f}) um, "
            f"library=({float(jnp.min(library.wavelengths_um)):.3f}, {float(jnp.max(library.wavelengths_um)):.3f}) um"
        )

    spectrum = fx.Spectrum.from_array(wavelengths_um)
    optical_grid = fx.Grid.from_extent(
        nx=meta_size_px,
        ny=meta_size_px,
        dx_um=cfg.meta_dx_um,
        dy_um=cfg.meta_dx_um,
    )
    sensor_grid = fx.Grid.from_extent(
        nx=cfg.sensor_size_px,
        ny=cfg.sensor_size_px,
        dx_um=cfg.sensor_dx_um,
        dy_um=cfg.sensor_dx_um,
    )
    # Periodic incoherent tiling: the super-pixel sits at the centre of an opaque F x F
    # super-pixel domain, and the propagated intensity is folded onto one period.
    fold = cfg.periodic_fold
    if fold < 1 or fold % 2 == 0:
        raise ValueError("periodic_fold must be a positive odd integer")
    domain_grid = fx.Grid.from_extent(
        nx=fold * optical_grid.nx,
        ny=fold * optical_grid.ny,
        dx_um=optical_grid.dx_um,
        dy_um=optical_grid.dy_um,
    )
    cfg.propagation_grids = {}
    propagator = plan_propagation(domain_grid, spectrum, cfg, cfg.propagation_grids)
    plan_propagation(optical_grid, spectrum, cfg, cfg.propagation_grids)  # recorded for reference
    # The RS transfer stack (3 GB here) reaches the jitted training steps through each
    # minibatch (`with_stack`), not through the closure: JAX embeds a closed-over array
    # in every compiled function as a constant, which does not fit a 12 GB GPU.
    transfer_stack = propagator.precomputed_transfer_stack
    propagator = dc.replace(propagator, precomputed_transfer_stack=None)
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

    def detector_plane_intensity(raw_params: jnp.ndarray, stack: jnp.ndarray) -> fx.Intensity:
        """Per-band intensity on the super-pixel's own patch, folded over the F x F domain.

        `stack` is the RS transfer stack (`transfer_stack`).
        """
        field = build_meta_layer(raw_params).forward(psf_field_template)
        grid = field.grid
        cy, cx = (fold // 2) * grid.ny, (fold // 2) * grid.nx
        data = jnp.zeros(field.data.shape[:-2] + (domain_grid.ny, domain_grid.nx), dtype=field.data.dtype)
        data = data.at[..., cy:cy + grid.ny, cx:cx + grid.nx].set(field.data)
        out = dc.replace(propagator, precomputed_transfer_stack=stack).forward(
            fx.Field(data=data, grid=domain_grid, spectrum=field.spectrum)
        )
        inten = out.to_intensity().data
        lead = inten.shape[:-2]
        folded = inten.reshape(*lead, fold, grid.ny, fold, grid.nx).sum(axis=(-4, -2))
        return fx.Intensity(data=folded, grid=grid, spectrum=field.spectrum)

    def normalize_sensor_output(unit_spectral_sensor: jnp.ndarray) -> jnp.ndarray:
        # Incident-power normalization: one factor for every band.
        return unit_spectral_sensor * power_scale

    decoder = build_decoder(cfg, out_dim=spectrum.size)
    key = jax.random.PRNGKey(cfg.seed)
    key, k_init, k_train_noise, k_val_noise = jax.random.split(key, 4)
    init_optical_params = 0.05 * jax.random.normal(
        k_init,
        (optical_grid.ny, optical_grid.nx),
        dtype=jnp.float32,
    )
    init_decoder_params = decoder.init(
        {"params": k_init},
        jnp.zeros((1, sensor_grid.ny, sensor_grid.nx), dtype=jnp.float32),
    )

    train_noise_keys = np.asarray(jax.random.split(k_train_noise, train.shape[0]))
    val_noise_keys = np.asarray(jax.random.split(k_val_noise, val.shape[0]))

    mean_train_spectrum = jnp.mean(jnp.asarray(train, dtype=jnp.float32), axis=0)

    def measure_batch(
        raw_params: jnp.ndarray,
        stack: jnp.ndarray,
        batch_spectra: np.ndarray | jnp.ndarray,
        batch_noise_keys: np.ndarray | jnp.ndarray | None,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        batch_spectra = jnp.asarray(batch_spectra, dtype=jnp.float32)
        if batch_spectra.ndim == 1:
            batch_spectra = batch_spectra[None, :]

        unit_spectral_sensor = normalize_sensor_output(
            sensor_array.read(detector_plane_intensity(raw_params, stack)).astype(jnp.float32)
        )
        spectral_sensor = batch_spectra[:, :, None, None] * unit_spectral_sensor[None, :, :, :]
        mono = jnp.sum(spectral_sensor, axis=1)
        if batch_noise_keys is None or cfg.noise_level <= 0.0:
            return spectral_sensor, mono
        batch_noise_keys = jnp.asarray(batch_noise_keys, dtype=jnp.uint32)
        noise_scale = cfg.noise_level * jnp.mean(jnp.abs(mono), axis=(-2, -1), keepdims=True)
        noise = jax.vmap(
            lambda sample_key, scale: (
                scale
                * jax.random.normal(
                    sample_key,
                    (sensor_grid.ny, sensor_grid.nx),
                    dtype=jnp.float32,
                )
            )
        )(batch_noise_keys, noise_scale)
        return spectral_sensor, (mono + noise).astype(jnp.float32)

    def sensor_response_matrix(raw_params: jnp.ndarray, stack: jnp.ndarray) -> jnp.ndarray:
        unit_spectral_sensor = normalize_sensor_output(
            sensor_array.read(detector_plane_intensity(raw_params, stack)).astype(jnp.float32)
        )
        return unit_spectral_sensor.reshape((spectrum.size, -1)).T

    # ---- PCA pre-optimization of the metasurface (D-optimality of the PCA coefficients) ----
    n_measurements = sensor_grid.nx * sensor_grid.ny
    pca_components = min(
        max(1, int(cfg.preopt_pca_components)),
        n_measurements,
        train.shape[0],
        train.shape[1],
    )
    (
        pca_mean_spectrum_np,
        pca_basis_np,
        pca_explained_variance_np,
        pca_explained_variance_ratio_np,
    ) = build_pca_basis(
        train,
        n_components=pca_components,
        center_spectra=cfg.preopt_center_spectra,
        seed=cfg.seed,
    )
    pca_mean_spectrum = jnp.asarray(pca_mean_spectrum_np, dtype=jnp.float32)
    pca_basis = jnp.asarray(pca_basis_np, dtype=jnp.float32)
    pca_prior_cov = jnp.asarray(np.maximum(pca_explained_variance_np, 1e-6), dtype=jnp.float32)
    preopt_noise_std = max(float(cfg.noise_level), 1e-3)

    def with_stack(batches):
        """Append `transfer_stack` to each minibatch tuple (see where it is defined)."""
        for batch in batches:
            yield (*batch, transfer_stack)

    def preopt_batch_loss(raw_params: jnp.ndarray, batch: tuple) -> jnp.ndarray:
        """Negative mean D-optimality; `batch` is (spectra, transfer stack)."""
        batch_spectra, stack = batch
        batch_spectra = jnp.asarray(batch_spectra, dtype=jnp.float32)
        batch_coeffs = (batch_spectra - pca_mean_spectrum[None, :]) @ pca_basis
        measurement_basis = sensor_response_matrix(raw_params, stack) @ pca_basis
        d_opt = jnp.mean(
            jax.vmap(
                lambda coeffs: fx.analysis.d_optimality(
                    gaussian_fisher_information(
                        lambda c: measurement_basis @ c,
                        coeffs,
                        preopt_noise_std,
                    ),
                    prior_covariance=pca_prior_cov,
                )
            )(batch_coeffs)
        )
        return -d_opt

    print(
        "preopt:"
        f" pca_components={pca_components},"
        f" batch_size={cfg.preopt_batch_size},"
        f" epochs={cfg.preopt_epochs},"
        f" lr={cfg.preopt_lr:.2e}"
    )
    preopt_optimizer = optax.chain(
        optax.clip_by_global_norm(cfg.gradient_clip),
        optax.adam(cfg.preopt_lr),
    )

    def preopt_batch_iter(epoch: int):
        return with_stack(fx.optim.iter_minibatches(
            train,
            batch_size=cfg.preopt_batch_size,
            seed=cfg.seed + epoch,
        ))

    def preopt_validation(params: jnp.ndarray) -> float:
        losses = [
            float(preopt_batch_loss(params, batch))
            for batch in with_stack(fx.optim.iter_minibatches(
                val,
                batch_size=cfg.preopt_batch_size,
                shuffle=False,
            ))
        ]
        return sum(losses) / len(losses)

    preopt_result = optimize_minibatches(
        init_params=init_optical_params,
        batch_iter_fn=preopt_batch_iter,
        loss_fn=preopt_batch_loss,
        optimizer=preopt_optimizer,
        epochs=cfg.preopt_epochs,
        validation_fn=preopt_validation,
        jit=True,
    )
    init_optical_params = preopt_result.best_params
    preopt_best_optical_params_np = np.asarray(init_optical_params, dtype=np.float32)
    print(f"preopt_best_val_loss={float(preopt_result.best_value):.6f}")

    # ---- end-to-end training of metasurface and decoder ----
    def reconstruct_batch(
        raw_params: jnp.ndarray,
        decoder_params: dict[str, Any],
        stack: jnp.ndarray,
        batch_spectra: np.ndarray | jnp.ndarray,
        batch_noise_keys: np.ndarray | jnp.ndarray | None,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        spectral_sensor, mono = measure_batch(raw_params, stack, batch_spectra, batch_noise_keys)
        recon = decoder.apply(decoder_params, mono)
        return spectral_sensor, mono, recon

    def hybrid_batch_loss(
        optical_params: jnp.ndarray,
        decoder_params: dict[str, Any],
        batch: tuple,
    ) -> jnp.ndarray:
        batch_spectra_raw, batch_noise_keys_raw, stack = batch[0], batch[1], batch[-1]
        batch_spectra = jnp.asarray(batch_spectra_raw, dtype=jnp.float32)
        batch_noise_keys = (
            None
            if batch_noise_keys_raw is None
            else jnp.asarray(batch_noise_keys_raw, dtype=jnp.uint32)
        )
        _, _, recon = reconstruct_batch(
            optical_params,
            decoder_params,
            stack,
            batch_spectra,
            batch_noise_keys,
        )
        return jnp.mean((recon - batch_spectra) ** 2)

    optical_optimizer = optax.chain(
        optax.clip_by_global_norm(cfg.gradient_clip),
        optax.adam(cfg.optical_lr),
    )
    decoder_optimizer = optax.chain(
        optax.clip_by_global_norm(cfg.gradient_clip),
        optax.adam(cfg.decoder_lr),
    )

    cfg.measurement_shape = [int(spectrum.size), sensor_grid.ny, sensor_grid.nx]

    print("=== Spectra E2E Experiment ===")
    print(f"train={train.shape}, val={val.shape}")
    print(
        f"wavelengths_nm=({float(wavelengths_nm[0]):.1f}, {float(wavelengths_nm[-1]):.1f}) "
        f"count={wavelengths_nm.shape[0]}"
    )
    print(
        "grids:"
        f" sensor={sensor_grid.nx}x{sensor_grid.ny} @ {sensor_grid.dx_um:.2f} um,"
        f" meta/field={optical_grid.nx}x{optical_grid.ny} @ {optical_grid.dx_um:.2f} um,"
        f" periodic fold {fold}x{fold}"
    )
    print(
        f"epochs={cfg.epochs}, batch_size={cfg.batch_size}, "
        f"optical_lr={cfg.optical_lr:.2e}, decoder_lr={cfg.decoder_lr:.2e}"
    )
    print(f"decoder=resmlp activation={cfg.decoder_activation} hidden_dims={cfg.hidden_dims}")
    print("optimizing...")

    # The third array marks training batches; the loss does not use it. `with_stack`
    # appends the transfer stack as the last element.
    train_is_train = np.ones(train.shape[0], dtype=np.bool_)
    val_is_train = np.zeros(val.shape[0], dtype=np.bool_)

    def batch_iter_fn(epoch: int):
        return with_stack(fx.optim.iter_minibatches(
            train,
            train_noise_keys,
            train_is_train,
            batch_size=cfg.batch_size,
            seed=cfg.seed + epoch,
        ))

    def validation_fn(params: dict[str, Any]) -> float:
        losses = [
            float(hybrid_batch_loss(params["optical"], params["decoder"], batch))
            for batch in with_stack(fx.optim.iter_minibatches(
                val,
                val_noise_keys,
                val_is_train,
                batch_size=cfg.batch_size,
                shuffle=False,
            ))
        ]
        return sum(losses) / len(losses)

    params = {"optical": init_optical_params, "decoder": init_decoder_params}
    optimizer = optax.multi_transform(
        transforms={"optical": optical_optimizer, "decoder": decoder_optimizer},
        param_labels={"optical": "optical", "decoder": "decoder"},
    )
    optim_result = optimize_minibatches(
        init_params=params,
        batch_iter_fn=batch_iter_fn,
        loss_fn=lambda p, batch: hybrid_batch_loss(p["optical"], p["decoder"], batch),
        optimizer=optimizer,
        epochs=cfg.epochs,
        validation_fn=validation_fn,
        jit=True,
    )

    best_val_loss = float(optim_result.best_value)
    best_optical_params = optim_result.best_params["optical"]
    best_decoder_params = optim_result.best_params["decoder"]
    final_optical_params = optim_result.final_params["optical"]
    preview_target = jnp.asarray(val[preview_val_indices], dtype=jnp.float32)
    preview_spectral_sensor, preview_measurement, preview_recon = reconstruct_batch(
        best_optical_params,
        best_decoder_params,
        transfer_stack,
        preview_target,
        None,
    )
    preview_mse = float(jnp.mean((preview_recon - preview_target) ** 2))

    optimized_field_psf = detector_plane_intensity(best_optical_params, transfer_stack).data.astype(jnp.float32)
    optimized_sensor_psf = normalize_sensor_output(
        sensor_array.read(
            fx.Intensity(data=optimized_field_psf, grid=optical_grid, spectrum=spectrum)
        ).astype(jnp.float32)
    )
    optimized_side_map = np.asarray(
        build_meta_layer(best_optical_params).bounded_geometry_params()[0],
        dtype=np.float32,
    )

    print(f"best_val_loss={best_val_loss:.6f}")
    print(f"preview_mse={preview_mse:.6f}")

    return SpectraE2EResult(
        optim_result=optim_result,
        preopt_result=preopt_result,
        preopt_best_optical_params=preopt_best_optical_params_np,
        best_optical_params=np.asarray(best_optical_params, dtype=np.float32),
        final_optical_params=np.asarray(final_optical_params, dtype=np.float32),
        optimized_side_lengths_um=optimized_side_map,
        optimized_field_psf=np.asarray(optimized_field_psf, dtype=np.float32),
        optimized_sensor_psf=np.asarray(optimized_sensor_psf, dtype=np.float32),
        preview_target=np.asarray(preview_target, dtype=np.float32),
        preview_measurement=np.asarray(preview_measurement, dtype=np.float32),
        preview_reconstruction=np.asarray(preview_recon, dtype=np.float32),
        preview_spectral_sensor=np.asarray(preview_spectral_sensor, dtype=np.float32),
        preview_label_ids=np.asarray(preview_label_ids, dtype=np.int32),
        preview_label_names=np.asarray(preview_label_names),
        preview_flat_indices=np.asarray(preview_flat_indices, dtype=np.int32),
        preview_mse=preview_mse,
        mean_train_spectrum=np.asarray(mean_train_spectrum, dtype=np.float32),
        pca_mean_spectrum=pca_mean_spectrum_np,
        pca_basis=pca_basis_np,
        pca_explained_variance=pca_explained_variance_np,
        pca_explained_variance_ratio=pca_explained_variance_ratio_np,
    )


def _save_model_params(result, output_dir: Path) -> None:
    """Persist the best and final optical/decoder parameter pytrees."""

    payload = {
        "best_params": result.optim_result.best_params,
        "final_params": result.optim_result.final_params,
    }
    if result.preopt_result is not None:
        payload["preopt_best_params"] = result.preopt_result.best_params
    (output_dir / "model_params.msgpack").write_bytes(serialization.to_bytes(payload))


def _save_reconstruction_bundle(result, cfg, output_dir: Path) -> np.ndarray:
    """Save the preview GTs, reconstructions, measurements, and sample MSEs."""

    target = np.asarray(result.preview_target, dtype=np.float32)
    reconstruction = np.asarray(result.preview_reconstruction, dtype=np.float32)
    sample_mse = np.mean(np.square(reconstruction - target), axis=1).astype(np.float32)
    np.savez_compressed(
        output_dir / "reconstructions.npz",
        wavelengths_nm=np.asarray(cfg.wavelengths_nm, dtype=np.float32),
        ground_truth=target,
        reconstruction=reconstruction,
        measurement=np.asarray(result.preview_measurement, dtype=np.float32),
        spectral_sensor=np.asarray(result.preview_spectral_sensor, dtype=np.float32),
        label_ids=np.asarray(result.preview_label_ids, dtype=np.int32),
        label_names=np.asarray(result.preview_label_names, dtype=str),
        flat_indices=np.asarray(result.preview_flat_indices, dtype=np.int32),
        sample_mse=sample_mse,
    )
    return sample_mse


def _save_preview_set_grid(
    result,
    cfg,
    output_path: Path,
    *,
    set_count: int,
    set_size: int,
    sample_mse: np.ndarray,
) -> None:
    """Save a comparison sheet of random validation sets."""

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    total = set_count * set_size
    target = np.asarray(result.preview_target, dtype=np.float32)[:total]
    reconstruction = np.asarray(result.preview_reconstruction, dtype=np.float32)[:total]
    names = np.asarray(result.preview_label_names).astype(str)[:total]
    flat_indices = np.asarray(result.preview_flat_indices, dtype=np.int32)[:total]
    wavelengths_nm = np.asarray(cfg.wavelengths_nm, dtype=np.float32)
    y_values = np.concatenate((target.ravel(), reconstruction.ravel()))
    y_max = max(0.62, float(np.ceil(np.max(y_values) * 10.0) / 10.0))
    colors = plt.get_cmap("tab10")(np.linspace(0.05, 0.95, set_size))

    fig, axes = plt.subplots(
        set_count,
        set_size,
        figsize=(15.0, 2.1 * set_count),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    fig.suptitle(
        "Random held-out validation sets: ground truth and reconstruction",
        fontsize=13,
        y=0.998,
    )
    fig.legend(
        handles=(
            Line2D([0], [0], color="0.25", linewidth=1.4, label="GT (solid)"),
            Line2D([0], [0], color="0.25", linewidth=1.2, linestyle="--", label="Recon (dashed)"),
        ),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=2,
        frameon=False,
        fontsize=8,
    )

    for set_idx in range(set_count):
        start = set_idx * set_size
        stop = start + set_size
        axes[set_idx, 0].set_ylabel(
            f"Set {set_idx + 1}\nMSE {np.mean(sample_mse[start:stop]):.2e}",
            fontsize=8,
            rotation=0,
            labelpad=30,
            va="center",
        )
        for sample_idx, ax in enumerate(axes[set_idx]):
            idx = start + sample_idx
            ax.plot(wavelengths_nm, target[idx], color=colors[sample_idx], linewidth=1.25)
            ax.plot(
                wavelengths_nm,
                reconstruction[idx],
                color=colors[sample_idx],
                linewidth=1.05,
                linestyle="--",
            )
            wrapped_name = names[idx].replace("-", "-\n")
            ax.set_title(
                f"{wrapped_name}\nidx {flat_indices[idx]}",
                fontsize=6.5,
                pad=2,
            )
            ax.set_ylim(0.1, y_max)
            ax.grid(True, alpha=0.25, linewidth=0.45)
            ax.tick_params(labelsize=6, pad=1)
            if set_idx == set_count - 1:
                ax.set_xlabel("Wavelength (nm)", fontsize=7)
            if sample_idx == 0:
                ax.set_ylabel(ax.get_ylabel(), fontsize=8)

    fig.subplots_adjust(left=0.105, right=0.995, bottom=0.04, top=0.955, wspace=0.22, hspace=0.65)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("svg", "pdf", "png"):
        fig.savefig(output_path.with_suffix(f".{suffix}"), dpi=240, bbox_inches="tight")
    plt.close(fig)


def _save_preview_set_overlays(
    result,
    cfg,
    output_path: Path,
    *,
    set_count: int,
    set_size: int,
    sample_mse: np.ndarray,
) -> None:
    """Save one overlapping spectral plot per random validation set."""

    import textwrap

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    total = set_count * set_size
    target = np.asarray(result.preview_target, dtype=np.float32)[:total]
    reconstruction = np.asarray(result.preview_reconstruction, dtype=np.float32)[:total]
    names = np.asarray(result.preview_label_names).astype(str)[:total]
    flat_indices = np.asarray(result.preview_flat_indices, dtype=np.int32)[:total]
    wavelengths_nm = np.asarray(cfg.wavelengths_nm, dtype=np.float32)
    y_values = np.concatenate((target.ravel(), reconstruction.ravel()))
    y_max = max(0.62, float(np.ceil(np.max(y_values) * 10.0) / 10.0))
    colors = plt.get_cmap("tab10")(np.linspace(0.05, 0.95, set_size))

    fig, axes = plt.subplots(
        set_count,
        1,
        figsize=(14.0, 1.9 * set_count),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    axes = axes[:, 0]
    fig.suptitle(
        "Random held-out validation sets: overlapping ground truths and reconstructions",
        fontsize=13,
        y=0.998,
    )
    fig.legend(
        handles=(
            Line2D([0], [0], color="0.25", linewidth=1.35, label="GT (solid)"),
            Line2D([0], [0], color="0.25", linewidth=1.15, linestyle="--", label="Recon (dashed)"),
            *(Line2D([0], [0], color=colors[i], linewidth=1.35, label=f"Sample {i + 1}") for i in range(set_size)),
        ),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=7,
        frameon=False,
        fontsize=8,
    )

    for set_idx, ax in enumerate(axes):
        start = set_idx * set_size
        stop = start + set_size
        for sample_idx in range(set_size):
            idx = start + sample_idx
            ax.plot(wavelengths_nm, target[idx], color=colors[sample_idx], linewidth=1.25)
            ax.plot(
                wavelengths_nm,
                reconstruction[idx],
                color=colors[sample_idx],
                linewidth=1.05,
                linestyle="--",
            )
        sample_labels = " • ".join(
            f"{sample_idx + 1}: {names[start + sample_idx]} (#{flat_indices[start + sample_idx]})"
            for sample_idx in range(set_size)
        )
        title = (
            f"Set {set_idx + 1} | mean MSE {np.mean(sample_mse[start:stop]):.2e}\n"
            f"{textwrap.fill(sample_labels, width=155, subsequent_indent='    ')}"
        )
        ax.set_title(title, fontsize=8, loc="left", pad=3)
        ax.set_ylim(0.1, y_max)
        ax.grid(True, alpha=0.25, linewidth=0.5)
        ax.tick_params(labelsize=7, pad=1)
        if set_idx == 0:
            ax.set_ylabel("Reflectance", fontsize=8)
        if set_idx == set_count - 1:
            ax.set_xlabel("Wavelength (nm)", fontsize=8)

    fig.subplots_adjust(left=0.065, right=0.995, bottom=0.04, top=0.945, hspace=0.72)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("svg", "pdf", "png"):
        fig.savefig(output_path.with_suffix(f".{suffix}"), dpi=240, bbox_inches="tight")
    plt.close(fig)


def _save_separate_preview_set_plots(
    result,
    cfg,
    output_dir: Path,
    *,
    set_count: int,
    set_size: int,
    sample_mse: np.ndarray,
) -> None:
    """Save one Figure 5-style spectral plot for each random sample set."""

    import matplotlib.pyplot as plt

    total = set_count * set_size
    target = np.asarray(result.preview_target, dtype=np.float32)[:total]
    reconstruction = np.asarray(result.preview_reconstruction, dtype=np.float32)[:total]
    names = np.asarray(result.preview_label_names).astype(str)[:total]
    wavelengths_nm = np.asarray(cfg.wavelengths_nm, dtype=np.float32)
    colors = ("#2166AC", "#E08214", "#1B7837", "#B2182B", "#7B52AB")
    y_values = np.concatenate((target.ravel(), reconstruction.ravel()))
    y_max = max(0.62, float(np.ceil(np.max(y_values) * 10.0) / 10.0))

    output_dir.mkdir(parents=True, exist_ok=True)
    for set_idx in range(set_count):
        start = set_idx * set_size
        stop = start + set_size
        fig, ax = plt.subplots(figsize=(133.35 / 25.4, 44.0 / 25.4), facecolor="white")
        for sample_idx in range(set_size):
            idx = start + sample_idx
            color = colors[sample_idx % len(colors)]
            ax.plot(
                wavelengths_nm,
                target[idx],
                color=color,
                linewidth=0.8,
                label=str(names[idx]),
            )
            ax.plot(
                wavelengths_nm,
                reconstruction[idx],
                color=color,
                linewidth=0.8,
                linestyle="--",
                label="_nolegend_",
            )
        ax.set_xlabel("Wavelength (nm)", fontsize=8.0, labelpad=1.0)
        ax.set_ylabel("Reflectance", fontsize=8.0, labelpad=1.0)
        ax.set_xlim(760, 1735)
        ax.set_ylim(0.1, y_max)
        ax.tick_params(labelsize=7.0, length=2, width=0.6, pad=1)
        ax.grid(color="#BFBFBF", linewidth=0.35, alpha=0.45)
        ax.legend(
            loc="upper right",
            ncol=2,
            fontsize=7.0,
            frameon=True,
            borderpad=0.35,
            labelspacing=0.2,
            handlelength=2.0,
            columnspacing=1.0,
        )
        ax.text(
            0.80,
            0.62,
            f"Set {set_idx + 1}\nMSE {np.mean(sample_mse[start:stop]):.4e}",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=8.0,
        )
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)
        fig.subplots_adjust(left=0.075, right=0.985, bottom=0.17, top=0.96)
        output_path = output_dir / f"set_{set_idx + 1:02d}"
        for suffix in ("svg", "pdf", "png"):
            fig.savefig(output_path.with_suffix(f".{suffix}"), dpi=240, bbox_inches="tight")
        plt.close(fig)




def _fouriax_release() -> str:
    """Tag and commit of the vendored fouriax copy (its VENDORED.md), else the installed version."""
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


def build_parser() -> argparse.ArgumentParser:
    """The command line; its defaults are the settings of the paper's Fig. 5 run."""
    defaults = SpectraE2EConfig()
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--artifacts-dir", type=Path,
                        help="output folder (default experiments/artifacts/spectra_e2e/run_<time>)")
    parser.add_argument("--data-dir", type=Path, default=EXPERIMENTS_DATA_DIR,
                        help="folder with indian_pines/ and meta_atoms/")
    parser.add_argument("--device", choices=("cpu", "gpu"), default=defaults.device)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--epochs", type=int, default=defaults.epochs, help="end-to-end epochs")
    parser.add_argument("--preopt-epochs", type=int, default=defaults.preopt_epochs,
                        help="PCA pre-optimization epochs")
    parser.add_argument("--noise-level", type=float, default=defaults.noise_level,
                        help="detector noise std as a fraction of each sample's mean signal")
    parser.add_argument("--distance-um", type=float, default=defaults.distance_um,
                        help="metasurface-detector distance")
    parser.add_argument("--periodic-fold", type=int, default=defaults.periodic_fold, metavar="F",
                        help="periodic incoherent tiling: propagate on an FxF super-pixel domain and "
                        "fold the intensity onto one period (odd F; 1: isolated super-pixel)")
    parser.add_argument("--sensor-gain", type=float, default=defaults.sensor_gain,
                        help="detector gain common to all bands (incident-power normalization)")
    parser.add_argument("--nyquist-factor", type=float, default=defaults.nyquist_factor,
                        help="fouriax sampling planner Nyquist factor")
    parser.add_argument("--min-padding-factor", type=float, default=defaults.min_padding_factor,
                        help="fouriax sampling planner padding factor")
    parser.add_argument("--holdout-lines", type=int, nargs=3, default=list(defaults.holdout_lines),
                        metavar=("N", "WIDTH", "OFFSET"),
                        help="validate on N evenly spaced bands of WIDTH image rows starting at OFFSET")
    parser.add_argument("--guard-rows", type=int, default=defaults.holdout_guard,
                        help="rows on each side of a held-out band excluded from training")
    parser.add_argument("--preview-count", type=int, default=defaults.preview_count,
                        help="random labeled validation pixels saved with their reconstructions")
    parser.add_argument("--preview-seed", type=int, default=defaults.preview_seed)
    parser.add_argument("--preview-set-count", type=int, default=10)
    parser.add_argument("--preview-set-size", type=int, default=5)
    parser.add_argument("--no-plot", action="store_true", help="skip the overview and preview plots")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (args.artifacts_dir or EXPERIMENTS_ARTIFACTS_DIR / "spectra_e2e" / f"run_{timestamp}").resolve()
    if (output_dir / "result.npz").exists():
        raise FileExistsError(f"refusing to overwrite completed run: {output_dir}")
    data = args.data_dir
    cfg = SpectraE2EConfig(
        device=args.device,
        spectra_path=str(data / "indian_pines" / "indian_pines_flat.npy"),
        wavelengths_path=str(data / "indian_pines" / "wavelengths.npy"),
        labels_path=str(data / "indian_pines" / "Indian_pines_gt.mat"),
        meta_atom_npz=str(data / "meta_atoms" / "square_pillar_0p7um_cell_sweep_results.npz"),
        artifacts_dir=str(output_dir),
        seed=args.seed,
        epochs=args.epochs,
        preopt_epochs=args.preopt_epochs,
        noise_level=args.noise_level,
        distance_um=args.distance_um,
        periodic_fold=args.periodic_fold,
        sensor_gain=args.sensor_gain,
        nyquist_factor=args.nyquist_factor,
        min_padding_factor=args.min_padding_factor,
        holdout_lines=tuple(args.holdout_lines),
        holdout_guard=args.guard_rows,
        preview_count=args.preview_count,
        preview_seed=args.preview_seed,
        plot=not args.no_plot,
    )
    print(f"output_dir={output_dir}")

    result = run_experiment(cfg)
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(output_dir / "config.json")
    result.save(output_dir / "result.npz")
    _save_model_params(result, output_dir)
    sample_mse = _save_reconstruction_bundle(result, cfg, output_dir)
    preview_set_total = args.preview_set_count * args.preview_set_size
    make_preview_sets = cfg.plot and args.preview_count >= preview_set_total
    if make_preview_sets:
        for save, name in (
            (_save_preview_set_grid, "random_preview_sets"),
            (_save_preview_set_overlays, "random_preview_set_overlays"),
            (_save_separate_preview_set_plots, "random_preview_set_plots"),
        ):
            save(result, cfg, output_dir / name, set_count=args.preview_set_count,
                 set_size=args.preview_set_size, sample_mse=sample_mse)
    if cfg.plot:
        save_overview_plot(cfg=cfg, result=result, output_path=output_dir / "spectra_e2e_overview.png")

    # Labels of the model choices, read by superpixel_crosstalk.py, and provenance.
    config_path = output_dir / "config.json"
    config = json.loads(config_path.read_text())
    config.update(
        {
            "operator_normalization": "incident_power_v1",
            "sensor_normalization": "detector_power * sensor_gain / incident_power_um2",
            "spectral_weight_convention": "ones",
            "spectral_weight_count": len(cfg.wavelengths_nm),
            "library_transmission_clipped_to_unit_amplitude": True,
            "preview_selection": "random",
            "split": "holdout_rows",
            "forward_model": "periodic_incoherent_fold",
            "propagation_mode": "rs",
            "mask_resample": "cell",
            "field_restore": "bilinear",
            "fouriax_rs_kernel": "near_field_fixed",
            "fouriax_rs_kernel_centering": "zero_displacement",
            "fouriax": _fouriax_release(),
            "code_commit": subprocess.run(
                ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
                capture_output=True, text=True,
            ).stdout.strip(),
            "model_params_file": "model_params.msgpack",
            "reconstructions_file": "reconstructions.npz",
            "preview_set_count": args.preview_set_count,
            "preview_set_size": args.preview_set_size,
            "preview_sets_file": "random_preview_sets.png" if make_preview_sets else None,
            "preview_set_overlays_file": "random_preview_set_overlays.png" if make_preview_sets else None,
            "preview_set_plots_dir": "random_preview_set_plots" if make_preview_sets else None,
        }
    )
    config_path.write_text(json.dumps(config, indent=2) + "\n")

    operator = np.asarray(result.optimized_sensor_psf, dtype=np.float64).reshape(
        len(cfg.wavelengths_nm), -1
    ).T
    singular_values = np.linalg.svd(operator, compute_uv=False)
    print(f"sigma_max={singular_values[0]:.9g}")
    print(f"sigma_min={singular_values[-1]:.9g}")
    print(f"noise_rank_sigma_gt_0.02={int(np.sum(singular_values > 0.02))}")
    print(f"saved={output_dir}")


if __name__ == "__main__":
    main()
