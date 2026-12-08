"""Table II: information score and mean band-PSF overlap of the Fig. 4 shape sweeps.

Reads the ladder folders written by `svd_shape_sweep.py` (read only) and
picks, for each binning C, datacube shape chi and transmission model (pillar = meta_atom,
resonator = Decker-form lorentzian, unconstrained = complex_full), the one run at the
requested z and seed. C comes from the run's sensor binning (C = bin^2).

- Score -L_I = sum_i log(1 + p sigma_i^2) over the saved singular values of the best
  design (p = the run's prior-to-noise variance ratio); this equals the run's -best_loss.
- Mean PSF overlap = mean over all band pairs of O_ij = <PSF_i, PSF_j> / (||PSF_i||
  ||PSF_j||), from the saved field PSFs on the 0.7 um design grid (none for chi = 256,
  which has one band).

Paper (Table II, z = 50 um, seed 42), from the folders holding the sweep runs:

    .venv/bin/python experiments/shape_sweep_table.py --ladders <dir> [<dir> ...] --out <dir>/table_ii.json

Seconds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

MODELS = {"meta_atom": "pillar", "lorentzian": "resonator", "complex_full": "unconstrained"}
CASES = ["256", "16", "1"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ladders", type=Path, nargs="+", required=True,
                        help="folders holding the sweep runs (each with runs/*/)")
    parser.add_argument("--z-um", type=float, default=50.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=None, help="write the table as JSON")
    return parser.parse_args()


def mean_band_overlap(psfs: np.ndarray) -> float | None:
    if len(psfs) < 2:
        return None
    v = psfs.reshape(len(psfs), -1).astype(np.float64)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return float((v @ v.T)[np.triu_indices(len(v), 1)].mean())


def collect(ladders: list[Path], z_um: float, seed: int) -> dict[tuple[int, str, str], dict]:
    found: dict[tuple[int, str, str], dict] = {}
    for ladder in ladders:
        for path in sorted(ladder.glob("runs/*/shape_sweep_mutual_information_summary.json")):
            s = json.loads(path.read_text())
            model = s["parameterization"]
            if model not in MODELS or s["seed"] != seed:
                continue
            if model == "lorentzian" and s["lorentzian"].get("form") != "decker":
                continue
            for r in s["runs"]:
                if r["distance_um"] != z_um:
                    continue
                key = (int(s["sensor_bin"]) ** 2, r["case_name"], model)
                if key in found:
                    raise SystemExit(f"two runs for C={key[0]} chi={key[1]} {model}: "
                                     f"{found[key]['run']} and {path.parent}")
                with np.load(path.parent / f"case_{r['case_name']}_z{z_um:.1f}.npz") as d:
                    sv = np.asarray(d["singular_values"], np.float64)
                    p = float(d["prior_variance"])
                    psfs = np.asarray(d["optimized_field_psf"])
                found[key] = {
                    "run": str(path.parent),
                    "score": float(np.log1p(p * sv**2).sum()),
                    "best_loss": r["best_loss"],
                    "prior_variance": p,
                    "mean_band_overlap": mean_band_overlap(psfs),
                    "datacube": list(r["signal_shape"]),
                }
    return found


def main() -> None:
    args = parse_args()
    found = collect(args.ladders, args.z_um, args.seed)
    if not found:
        raise SystemExit(f"no runs at z = {args.z_um:g} um, seed {args.seed} in {args.ladders}")
    rows = []
    print(f"Table II (z = {args.z_um:g} um, seed {args.seed}): -L_I (mean PSF overlap)")
    print(f"{'C':>2} {'chi':>4}  " + "  ".join(f"{m:>16}" for m in MODELS.values()))
    for c in sorted({k[0] for k in found}):
        for case in CASES:
            cells = []
            for model, label in MODELS.items():
                rec = found.get((c, case, model))
                if rec is None:
                    raise SystemExit(f"missing run: C={c} chi={case} {label}")
                if not np.isclose(rec["score"], -rec["best_loss"], rtol=1e-4):
                    raise SystemExit(f"score {rec['score']} != -best_loss {-rec['best_loss']}: {rec['run']}")
                rows.append({"C": c, "chi": int(case), "model": label, **rec})
                o = rec["mean_band_overlap"]
                cells.append(f"{rec['score']:.1f}" + ("" if o is None else f" ({o:.2f})"))
            print(f"{c:>2} {case:>4}  " + "  ".join(f"{t:>16}" for t in cells))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"z_um": args.z_um, "seed": args.seed, "rows": rows},
                                       indent=1) + "\n")
        print("wrote", args.out)


if __name__ == "__main__":
    main()
