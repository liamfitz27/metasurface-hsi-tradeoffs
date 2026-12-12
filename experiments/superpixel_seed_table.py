"""Table III over training seeds: mean and standard deviation of the crosstalk table.

Reads the ``crosstalk_report.json`` written by ``superpixel_crosstalk.py`` for each
trained seed of the Fig. 5 super-pixel spectrometer and prints

1. Table III: validation MSE (x 1e-5) with same-spectrum neighbours, with the actual
   Indian Pines neighbours, and for the 5 % of held-out pixels whose neighbours differ
   most spectrally, at each table noise level, as mean +- sample standard deviation
   (ddof = 1) over the seeds;
2. the paired crosstalk increases quoted in the text, computed within each seed (actual
   vs same-spectrum neighbours, same pixels and decoder): all pixels, and the 5 % subset;
3. the neighbour-difference threshold of the 5 % subset in each seed.

Paper (Table III, Sec. 4.3): seeds 0-4,

    .venv/bin/python experiments/superpixel_seed_table.py \\
        --reports <run>/seed{0,1,2,3,4}/crosstalk/crosstalk_report.json --out table_iii.json

Takes a second; needs only numpy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROWS = {
    "same_spectrum": "Same spectrum",
    "image_neighbours": "Indian Pines neighbours",
    "spectral_edge_top5_image": "  5% most different",
}


def mean_sd(values) -> tuple[float, float]:
    """Mean and sample standard deviation (ddof = 1; 0 for a single seed)."""
    v = np.asarray(values, dtype=np.float64)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reports", type=Path, nargs="+", required=True,
                        help="crosstalk_report.json of each seed")
    parser.add_argument("--out", type=Path, default=None, help="write the results as JSON")
    args = parser.parse_args()

    reports = [json.loads(p.read_text())["table_b"] for p in args.reports]
    mse = [r["mse"] for r in reports]
    levels = list(mse[0]["same_spectrum"])
    n_edge = {r["spectral_edges_at_train_noise"]["top5pct"]["n"] for r in reports}

    table = {row: {lv: mean_sd([m[row][lv] for m in mse]) for lv in levels} for row in ROWS}
    increases = {}
    for name, (with_img, with_same) in {
        "all_pixels": ("image_neighbours", "same_spectrum"),
        "top5_most_different": ("spectral_edge_top5_image", "spectral_edge_top5_same_spectrum"),
    }.items():
        increases[name] = {}
        for lv in levels:
            per_seed = [m[with_img][lv] / m[with_same][lv] - 1 for m in mse]
            increases[name][lv] = {"per_seed": per_seed, "mean_sd": mean_sd(per_seed),
                                   "all_positive": bool(min(per_seed) > 0)}
    thresholds = [r["spectral_edges_at_train_noise"]["top5pct"]["min_neighbour_dev"] for r in reports]

    print(f"Table III over {len(reports)} seeds: validation MSE (x1e-5), mean ± sd; "
          f"5% subset n = {sorted(n_edge)}")
    print(f"{'Neighbouring super-pixels':<26}" + "".join(f"{100 * float(lv):>14g}%" for lv in levels))
    for row, label in ROWS.items():
        print(f"{label:<26}" + "".join(
            f"{1e5 * m:>9.1f}±{1e5 * sd:<4.1f}" for m, sd in table[row].values()))
    print("\nCrosstalk increase over same-spectrum neighbours, within each seed (mean ± sd, range):")
    for name, by_level in increases.items():
        for lv, d in by_level.items():
            m, sd = d["mean_sd"]
            print(f"  {name:<20} {100 * float(lv):>4g}%: {100 * m:5.1f} ± {100 * sd:.1f} % "
                  f"[{100 * min(d['per_seed']):.1f}, {100 * max(d['per_seed']):.1f}]"
                  + ("" if d["all_positive"] else "  (not positive in every seed)"))
    print(f"\n5% subset threshold Delta: {min(thresholds):.3f}-{max(thresholds):.3f}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "reports": [str(p) for p in args.reports], "levels": levels,
            "table_mse": table, "increases": increases, "top5_threshold": thresholds,
            "top5_n": sorted(n_edge),
        }, indent=1) + "\n")
        print("wrote", args.out)


if __name__ == "__main__":
    main()
