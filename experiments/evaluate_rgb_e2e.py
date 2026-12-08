"""Table I: evaluate trained end-to-end RGB runs on their full validation set.

For each run folder written by `rgb_e2e_cnn.py`, the validation images (the run's
`val_shape[0]` first images of its validation shards) are measured with the run's saved
sensor PSFs, Gaussian detector noise is added at each test noise level (standard
deviation = level x mean measured signal of each image, drawn with the run's own
validation noise keys, as in training), and the trained decoder reconstructs them.
Reported per run and noise level:

- PSNR = 10 log10(1 / MSE), MSE over all validation pixels and bands;
- color recovery = 1 - sum_p ||c^_p - c_p||^2 / sum_p ||c_p||^2, with c_p = x_p - mean_b(x_p)
  the deviation of pixel p from its band mean (1 for exact color, 0 for a gray result);

and the cosine overlap O_ij = <PSF_i, PSF_j> / (||PSF_i|| ||PSF_j||) of the three sensor
PSFs (R, G, B = 1.300, 1.130, 1.000 um). Table I's rows are the means over the runs
(seeds) of each validation set.

Paper (Table I): the seed 0 and seed 1 runs of each dataset,

    .venv/bin/python experiments/evaluate_rgb_e2e.py --runs <the four run folders> \\
        --out <dir>/table_i.json

About 20 s per run on a laptop CPU. Validation shards are looked up as `--data-root` /
the run's `valid_npz` (repository-relative in the paper runs).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization
from rgb_decoder import RGBReconCNN

import fouriax as fx

REPO_ROOT = Path(__file__).resolve().parents[1]
BATCH = 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", type=Path, nargs="+", required=True,
                        help="rgb_e2e_cnn.py run folders")
    parser.add_argument("--noise-levels", type=float, nargs="+", default=[0.005, 0.02, 0.05],
                        help="test noise, relative to the mean measured signal")
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT,
                        help="folder that the runs' valid_npz paths are relative to")
    parser.add_argument("--out", type=Path, default=None, help="write the results as JSON")
    return parser.parse_args()


def load_validation(path: Path, count: int) -> np.ndarray:
    shards = sorted(p for p in path.glob("*.npz") if "_valid_" in p.name and "shard" in p.name)
    if not shards:
        raise SystemExit(f"no validation shards in {path}")
    images = np.concatenate([np.load(p)["images"] for p in shards]).astype(np.float32)
    if images.shape[0] < count:
        raise SystemExit(f"{path}: {images.shape[0]} validation images, run used {count}")
    return images[:count]


def color_recovery(recon: np.ndarray, truth: np.ndarray) -> float:
    c = truth.astype(np.float64) - truth.mean(-1, keepdims=True, dtype=np.float64)
    c_hat = recon.astype(np.float64) - recon.mean(-1, keepdims=True, dtype=np.float64)
    return float(1.0 - np.sum((c_hat - c) ** 2) / np.sum(c**2))


def psf_overlaps(psf: np.ndarray) -> list[float]:
    """O_RG, O_RB, O_GB of the (3, H, W) sensor PSFs (bands ordered R, G, B)."""
    v = psf.reshape(len(psf), -1).astype(np.float64)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    o = v @ v.T
    return [float(o[0, 1]), float(o[0, 2]), float(o[1, 2])]


def evaluate_run(run: Path, noise_levels: list[float], data_root: Path) -> dict:
    summary = json.loads((run / "rgb_e2e_cnn_summary.json").read_text())
    with np.load(run / "rgb_e2e_cnn_optimized_artifacts.npz") as z:
        psf = np.asarray(z["optimized_sensor_psf"])
    n_val, ny, nx, nb = summary["val_shape"]
    valid_path = Path(summary["valid_npz"])
    if not valid_path.is_absolute():
        valid_path = data_root / valid_path
    val = load_validation(valid_path, n_val)

    area = summary["sensor_dx_um"] ** 2
    op = fx.PSFImager.linear_operator_from_psf(
        jnp.asarray(psf) / area, num_wavelengths=nb, cache="otf", flatten=False,
        pixel_area_um2=area,
    )
    decoder = RGBReconCNN(base_channels=summary["cnn_base_channels"])
    template = {
        "optical": jnp.zeros(tuple(summary["meta_shape"])),
        "decoder": decoder.init({"params": jax.random.PRNGKey(0)}, jnp.zeros((1, ny, nx))),
    }
    params = serialization.from_bytes(template, (run / "rgb_e2e_cnn_best_params.msgpack").read_bytes())
    # rgb_e2e_cnn.py: key, k_init, k_train_noise, k_val_noise = split(PRNGKey(seed), 4)
    k_val_noise = jax.random.split(jax.random.PRNGKey(summary["seed"]), 4)[3]
    val_keys = jax.random.split(k_val_noise, n_val)

    @jax.jit
    def reconstruct(images, keys, level):
        mono = jnp.real(jax.vmap(op.matvec)(jnp.moveaxis(images, -1, 1))).sum(1)
        scale = level * jnp.mean(jnp.abs(mono), axis=(-2, -1), keepdims=True)
        mono = mono + jax.vmap(lambda k, s: s * jax.random.normal(k, (ny, nx)))(keys, scale)
        return decoder.apply(params["decoder"], mono)

    evals = {}
    for level in noise_levels:
        recon = np.concatenate([
            np.asarray(reconstruct(jnp.asarray(val[i:i + BATCH]), val_keys[i:i + BATCH], level))
            for i in range(0, n_val, BATCH)
        ])
        mse = float(np.mean((recon.astype(np.float64) - val) ** 2))
        evals[str(level)] = {"mse": mse, "psnr": float(10 * np.log10(1 / mse)),
                             "color_recovery": color_recovery(recon, val)}
    return {
        "dataset": valid_path.name, "seed": summary["seed"], "best_epoch": summary["best_epoch"],
        "train_noise": summary["noise_level"], "n_validation": n_val, "eval": evals,
        "overlaps_rg_rb_gb": psf_overlaps(psf),
    }


def table(runs: dict[str, dict], noise_levels: list[float]) -> list[dict]:
    rows = []
    for dataset in dict.fromkeys(r["dataset"] for r in runs.values()):
        group = [r for r in runs.values() if r["dataset"] == dataset]
        rows.append({
            "dataset": dataset,
            "seeds": [r["seed"] for r in group],
            "psnr": {str(n): float(np.mean([r["eval"][str(n)]["psnr"] for r in group]))
                     for n in noise_levels},
            "color_recovery": float(np.mean(
                [r["eval"][str(noise_levels[0])]["color_recovery"] for r in group])),
            "overlaps_rg_rb_gb": np.mean([r["overlaps_rg_rb_gb"] for r in group], 0).tolist(),
        })
    return rows


def main() -> None:
    args = parse_args()
    runs = {}
    for run in args.runs:
        t0 = time.time()
        runs[run.name] = evaluate_run(run, args.noise_levels, args.data_root)
        r = runs[run.name]
        print(f"{run.name}: PSNR "
              + " / ".join(f"{e['psnr']:.2f}" for e in r["eval"].values())
              + f" dB, color {r['eval'][str(args.noise_levels[0])]['color_recovery']:.3f}, "
              + "overlaps " + " / ".join(f"{o:.3f}" for o in r["overlaps_rg_rb_gb"])
              + f" ({time.time() - t0:.0f} s)", flush=True)
    rows = table(runs, args.noise_levels)
    print("\nTable I (mean over seeds): PSNR (dB) at "
          + ", ".join(f"{100 * n:g}%" for n in args.noise_levels)
          + f" test noise | color recovery at {100 * args.noise_levels[0]:g}% | O_RG O_RB O_GB")
    for row in rows:
        print(f"{row['dataset']:<28} seeds {row['seeds']}: "
              + " ".join(f"{v:.2f}" for v in row["psnr"].values())
              + f" | {row['color_recovery']:.2f} | "
              + " ".join(f"{o:.2f}" for o in row["overlaps_rg_rb_gb"]))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(
            {"noise_levels": args.noise_levels, "runs": runs, "table": rows}, indent=1) + "\n")
        print("wrote", args.out)


if __name__ == "__main__":
    main()
