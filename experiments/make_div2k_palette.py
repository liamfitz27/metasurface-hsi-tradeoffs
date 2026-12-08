"""Write "cartoonized" DIV2K palette variants (reduced spectral prior, same spatial content).

Each variant keeps DIV2K's spatial content but restricts the spectral prior:

- intensity ``s`` = mean of the three channels; chromaticity ``c = x/s - 1``;
- palette: k-means (k-means++ init) with ``C`` entries on ``c`` of training-split
  pixels with ``s > 0.05`` (200k sampled, fixed seed); the same palette is used
  for the validation split and for every variant;
- each pixel takes the palette entry nearest the chromaticity of the image
  Gaussian-blurred with ``sigma = 2.5`` px (numpy ``reflect`` padding, radius
  ``int(3 sigma)``), which suppresses speckled labels;
- intensity exact, or quantized per pixel to ``L`` uniform levels with centres
  ``(floor(s L) + 1/2) / L``;
- output ``x' = s' (1 + c_k)``; where a channel leaves [0, 1] the chroma is shrunk
  toward grey (largest ``t <= 1`` with ``s' + t s' c_k`` in [0, 1]); ``s'`` is
  never changed.

Shards have the same format as ``experiments/data/DIV2K/div2k_nx128_shards``
(``images`` (N, 128, 128, 3) float32 in [0, 1], ``params_json``), one folder per
variant, so ``experiments/rgb_e2e_cnn.py --train-npz DIR --valid-npz DIR`` reads
them directly. The palette, C, L, blur and seed are stored in ``params_json`` and
in the folder's manifest; dataset checks are written to ``checks.json``.

Usage (from the repo root; about 1 min on a laptop CPU):
    .venv/bin/python experiments/make_div2k_palette.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = REPO / "experiments/data/DIV2K/div2k_nx128_shards"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT,
                   help="original DIV2K shard folder (one train and one valid shard)")
    p.add_argument("--output-root", type=Path, default=None,
                   help="folder that receives one sub-folder per variant "
                        "(default: the input folder's parent)")
    p.add_argument("--colors", type=int, default=16, help="palette size C")
    p.add_argument("--levels", type=int, nargs="+", default=[0, 8, 4],
                   help="intensity levels L per variant; 0 keeps intensity exact")
    p.add_argument("--blur-px", type=float, default=2.5)
    p.add_argument("--min-intensity", type=float, default=0.05,
                   help="palette is fitted on training pixels with s above this")
    p.add_argument("--kmeans-samples", type=int, default=200_000)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


# --- transform --------------------------

def chromaticity(px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = px.mean(-1)
    return px / np.maximum(s, 1e-6)[..., None] - 1.0, s


def kmeans(x: np.ndarray, k: int, rng: np.random.Generator, iters: int = 100) -> np.ndarray:
    cent = [x[rng.integers(len(x))]]
    for _ in range(1, k):  # k-means++ initialisation
        d = np.min(((x[:, None] - np.array(cent)[None]) ** 2).sum(-1), 1)
        cent.append(x[rng.choice(len(x), p=d / d.sum())])
    cent = np.array(cent)
    for _ in range(iters):
        lab = np.argmin(((x[:, None] - cent[None]) ** 2).sum(-1), 1)
        new = np.array([x[lab == j].mean(0) if np.any(lab == j) else cent[j] for j in range(k)])
        if np.allclose(new, cent, atol=1e-7):
            break
        cent = new
    return cent


def blur(images: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur of (N, H, W, 3) images, numpy-reflect padding."""
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(images, ((0, 0), (r, r), (r, r), (0, 0)), mode="reflect")
    h, w = images.shape[1:3]
    tmp = sum(k[i] * pad[:, i:i + h] for i in range(2 * r + 1))
    return sum(k[i] * tmp[:, :, i:i + w] for i in range(2 * r + 1))


def quantize_intensity(s: np.ndarray, levels: int) -> np.ndarray:
    if not levels:
        return s
    return (np.clip(np.floor(s * levels), 0, levels - 1) + 0.5) / levels


def cartoonize(images: np.ndarray, palette: np.ndarray, levels: int, blur_px: float):
    """Return cartoonized images, palette labels, quantized intensity and shrink factor."""
    s = quantize_intensity(images.mean(-1), levels)
    cb, _ = chromaticity(blur(images, blur_px))
    lab = np.argmin(((cb[..., None, :] - palette) ** 2).sum(-1), -1)
    d = s[..., None] * palette[lab]  # chroma offset, sums to zero over channels
    with np.errstate(divide="ignore", invalid="ignore"):
        hi = np.where(d > 0, (1 - s[..., None]) / d, np.inf)
        lo = np.where(d < 0, -s[..., None] / d, np.inf)
    t = np.clip(np.min(np.minimum(hi, lo), -1), 0, 1)
    return s[..., None] + t[..., None] * d, lab, s, t


def cartoonize_all(images: np.ndarray, palette: np.ndarray, levels: int, blur_px: float,
                   chunk: int = 50):
    """``cartoonize`` in chunks of images, to bound memory."""
    parts = [cartoonize(images[i:i + chunk], palette, levels, blur_px)
             for i in range(0, len(images), chunk)]
    return tuple(np.concatenate(p) for p in zip(*parts))


# --- checks -----------------------------------------------------------------

def channel_correlation(images: np.ndarray) -> float:
    """Mean over images and channel pairs of the per-image Pearson correlation."""
    x = images.reshape(len(images), -1, 3)
    x = x - x.mean(1, keepdims=True)
    sd = np.sqrt((x ** 2).mean(1))
    vals = []
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        cov = (x[..., a] * x[..., b]).mean(1)
        ok = (sd[:, a] > 1e-8) & (sd[:, b] > 1e-8)
        vals.append(cov[ok] / (sd[ok, a] * sd[ok, b]))
    return float(np.mean(np.concatenate(vals)))


def chroma_variance(images: np.ndarray) -> float:
    """Variance of each pixel's deviation from its channel mean (chroma)."""
    return float(np.var(images - images.mean(-1, keepdims=True)))


def radial_power(images: np.ndarray, nbins: int = 16) -> np.ndarray:
    """Mean radially binned power spectrum per band: (nbins, 3), DC excluded."""
    n = images.shape[1]
    f = np.fft.fft2(images - images.mean((1, 2), keepdims=True), axes=(1, 2))
    p = (np.abs(f) ** 2).mean(0)  # (H, W, 3)
    fr = np.hypot(*np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij"))
    edges = np.linspace(0, 0.5, nbins + 1)
    idx = np.digitize(fr, edges) - 1
    out = np.zeros((nbins, 3))
    for b in range(nbins):
        m = (idx == b) & (fr > 0)
        out[b] = p[m].mean(0)
    return out


# --- io ---------------------------------------------------------------------

def load_split(input_dir: Path, subset: str) -> tuple[Path, np.ndarray, dict]:
    files = sorted(input_dir.glob(f"*_{subset}_*shard*.npz"))
    if len(files) != 1:
        raise FileNotFoundError(f"expected one {subset} shard in {input_dir}, got {files}")
    with np.load(files[0], allow_pickle=True) as z:
        return files[0], np.asarray(z["images"], np.float64), json.loads(str(z["params_json"]))


def main() -> None:
    a = parse_args()
    out_root = a.output_root or a.input_dir.parent
    rng = np.random.default_rng(a.seed)

    train_path, train, train_params = load_split(a.input_dir, "train")
    valid_path, valid, valid_params = load_split(a.input_dir, "valid")
    n = train.shape[1]

    cr, s = chromaticity(train.reshape(-1, 3))
    cr = cr[s > a.min_intensity]
    palette = kmeans(cr[rng.choice(len(cr), a.kmeans_samples, replace=False)], a.colors, rng)
    print(f"palette fitted: C={a.colors}, {len(cr)} eligible training pixels")

    original = {"train": train, "valid": valid}
    ref = {k: {"channel_corr": channel_correlation(v), "chroma_var": chroma_variance(v),
               "power": radial_power(v)} for k, v in original.items()}

    for levels in a.levels:
        tag = f"c{a.colors}" + (f"_l{levels}" if levels else "")
        name = f"div2k_{tag}"
        out_dir = out_root / f"{name}_nx{n}_shards"
        out_dir.mkdir(parents=True, exist_ok=True)
        transform = {
            "source_dir": str(a.input_dir), "colors": a.colors, "levels": levels or None,
            "intensity": "exact" if not levels else f"quantized, {levels} uniform levels",
            "blur_sigma_px": a.blur_px, "blur_padding": "numpy reflect",
            "palette_fit": {"split": "train", "min_intensity": a.min_intensity,
                            "samples": a.kmeans_samples, "init": "k-means++",
                            "seed": a.seed},
            "palette_chromaticity": palette.tolist(),
        }
        checks: dict = {"variant": name}
        manifest = {"dataset_name": name, "size": n, "transform": transform}
        for subset, src_path, src_params in [("train", train_path, train_params),
                                             ("valid", valid_path, valid_params)]:
            x = original[subset]
            y, lab, s_new, t = cartoonize_all(x, palette, levels, a.blur_px)
            y32 = y.astype(np.float32)
            fname = f"{name}_{subset}_nx{n}_nwvl3_ns{len(x)}_shard000.npz"
            params = {**src_params, "dataset_name": name, "source_shard": src_path.name,
                      "transform": transform}
            np.savez_compressed(out_dir / fname, images=y32, params_json=json.dumps(params))
            manifest[f"{subset}_shards"] = [{"subset": subset, "shard_index": 0,
                                             "filename": fname, "num_samples": len(x)}]

            power = radial_power(y32.astype(np.float64))
            ratio = power / ref[subset]["power"]
            checks[subset] = {
                "num_samples": len(x),
                "range": [float(y32.min()), float(y32.max())],
                "intensity_max_abs_err": float(np.abs(y32.astype(np.float64).mean(-1) - s_new).max()),
                "intensity_max_abs_err_float32": float(np.abs(y32.mean(-1) - s_new).max()),
                "channel_corr": channel_correlation(y32),
                "channel_corr_original": ref[subset]["channel_corr"],
                "chroma_var_ratio": chroma_variance(y32) / ref[subset]["chroma_var"],
                "fraction_chroma_shrunk": float(np.mean(t < 1)),
                "palette_usage": np.bincount(lab.ravel(), minlength=a.colors).tolist(),
                "power_ratio_bins_0_to_nyquist": ratio.tolist(),
                "power_ratio_band_mean": {
                    "low (0-1/8)": ratio[:4].mean(0).tolist(),
                    "mid (1/8-1/4)": ratio[4:8].mean(0).tolist(),
                    "high (1/4-1/2)": ratio[8:].mean(0).tolist(),
                },
            }
            print(f"{name} {subset}: intensity err {checks[subset]['intensity_max_abs_err']:.2e}, "
                  f"chroma var {checks[subset]['chroma_var_ratio']:.3f}x, "
                  f"corr {checks[subset]['channel_corr']:.3f} "
                  f"(orig {ref[subset]['channel_corr']:.3f})")
        (out_dir / f"{name}_manifest_nx{n}.json").write_text(json.dumps(manifest, indent=2))
        (out_dir / "checks.json").write_text(json.dumps(checks, indent=2))
        print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
