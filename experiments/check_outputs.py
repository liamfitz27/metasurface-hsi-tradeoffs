"""Check that the archived trained outputs reproduce the archived tables here.

Unzip the trained-outputs archive at the repository root first (README, "Trained
outputs"); the runs are then in experiments/artifacts/ where the README commands write
them. This script reruns every analysis command of the README on those runs, as the
README gives it, but with the outputs going to a separate work folder (the archived
files are only read), and prints the largest relative difference of each result from
the archived one:

  Table I     evaluate_rgb_e2e.py on the ten end-to-end runs
  Fig. 3(a,b) rgb_incoherent_imager_l1_decode.py on the two figure designs
              (--all-proxy: all ten designs)
  Table III   superpixel_crosstalk.py on one Fig. 5 seed (--crosstalk-seed, default 1),
              then superpixel_seed_table.py on the five archived crosstalk reports
  Table II    shape_sweep_table.py on the shape-sweep runs

Needs the processed DIV2K validation shards and Indian Pines data (README, "Data").
About 4 min on a laptop CPU (Apple M4 Pro), under 3 GB of RAM. Each step's output is in its log in the work
folder. Exit status 1 if a step fails to run or a difference exceeds --rtol.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = Path("experiments/artifacts")  # relative to ROOT, as the README writes it
TABLES = ART / "tables"
PROXY_FIGURE = (("average_coherence", 2), ("d_opt", 4))
CROSSTALK_ARGS = ["--band-chunk", "2", "--domains", "3", "5", "7", "11", "--draws", "10",
                  "--noise-draws", "5", "--table-levels", "0.02", "0.05", "0.1",
                  "--noise-sweep", "0", "0.005", "0.01", "0.02", "0.05", "0.1", "0.2", "0.5"]


def leaves(obj, prefix=""):
    """Numeric leaves of a JSON object as {path: value}; strings and booleans are skipped."""
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(leaves(v, f"{prefix}/{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(leaves(v, f"{prefix}[{i}]"))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out[prefix] = float(obj)
    return out


def compare(new, old, skip=()):
    """Largest relative difference over the numeric leaves of old; leaves missing in new."""
    a, b = leaves(new), leaves(old)
    keys = [k for k in b if not any(s in k for s in skip)]
    missing = [k for k in keys if k not in a]
    worst, where = 0.0, ""
    for k in keys:
        if k in a:
            d = abs(a[k] - b[k]) / max(abs(b[k]), 1e-30) if a[k] != b[k] else 0.0
            if d > worst:
                worst, where = d, k
    return worst, where, len(keys) - len(missing), missing


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work-dir", type=Path, default=None,
                    help="folder for the recomputed outputs (default: a new temporary folder)")
    ap.add_argument("--only", nargs="+", choices=("table_i", "proxy", "crosstalk", "table_iii", "table_ii"),
                    default=None, help="run only these checks")
    ap.add_argument("--crosstalk-seed", type=int, default=1, choices=range(5))
    ap.add_argument("--all-proxy", action="store_true", help="decode all ten proxy designs")
    ap.add_argument("--rtol", type=float, default=1e-3,
                    help="largest relative difference reported as matching (default 1e-3)")
    args = ap.parse_args()

    work = args.work_dir or Path(tempfile.mkdtemp(prefix="check_outputs_"))
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    want = set(args.only or ("table_i", "proxy", "crosstalk", "table_iii", "table_ii"))
    py = sys.executable
    results: list[tuple[str, str, int, float, str]] = []
    failed: list[str] = []

    def run(name: str, cmd: list[str]) -> bool:
        log = work / f"{name}.log"
        t0 = time.time()
        print(f"[{name}] python {' '.join(cmd)}", flush=True)
        with log.open("w") as fh:
            rc = subprocess.run([py, *cmd], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
        print(f"[{name}] {'done' if rc == 0 else f'FAILED (exit {rc}), see {log}'} in {time.time() - t0:.0f} s",
              flush=True)
        if rc:
            failed.append(name)
        return rc == 0

    def record(name: str, what: str, new, old, skip=()):
        worst, where, n, missing = compare(new, old, skip)
        if missing:
            failed.append(f"{name}: {len(missing)} archived values missing, e.g. {missing[0]}")
        results.append((name, what, n, worst, where))

    def load(path: Path):
        return json.loads((ROOT / path).read_text())

    if "table_ii" in want:
        sweep = ART / "svd_shape_sweep/paper"
        out = work / "table_ii.json"
        if run("table_ii", ["experiments/shape_sweep_table.py", "--ladders", str(sweep / "C1"),
                            str(sweep / "C4"), "--out", str(out)]):
            record("table_ii", "Table II scores and overlaps", json.loads(out.read_text()),
                   load(TABLES / "table_ii.json"))

    if "table_iii" in want:
        out = work / "table_iii.json"
        reports = [str(ART / f"fig5/seed{k}/crosstalk/crosstalk_report.json") for k in range(5)]
        if run("table_iii", ["experiments/superpixel_seed_table.py", "--reports", *reports, "--out", str(out)]):
            record("table_iii", "Table III over seeds", json.loads(out.read_text()),
                   load(TABLES / "table_iii.json"))

    if "proxy" in want:
        pairs = [(o, s) for o in ("average_coherence", "d_opt") for s in range(1, 6)] if args.all_proxy \
            else list(PROXY_FIGURE)
        for obj, seed in pairs:
            designs = sorted((ROOT / ART / f"proxy/{obj}/seed{seed}").glob(f"{obj}_*"))
            if len(designs) != 1:
                failed.append(f"proxy {obj} seed {seed}: expected one design folder, found {len(designs)}")
                continue
            design = designs[0].relative_to(ROOT)
            name = f"decode_{obj}_seed{seed}"
            if run(name, ["experiments/rgb_incoherent_imager_l1_decode.py", "--artifact-dir", str(design),
                          "--device", "cpu", "--no-plot", "--output-dir", str(work / name)]):
                new = json.loads(next((work / name).glob("*/*_summary.json")).read_text())
                old = json.loads(next((ROOT / ART / f"proxy/{name}").glob("*/*_summary.json")).read_text())
                record(name, "LASSO decode MSE", {"mse": new["mse"]}, {"mse": old["mse"]})

    if "crosstalk" in want:
        k = args.crosstalk_seed
        out = work / f"crosstalk_seed{k}"
        if run(f"crosstalk_seed{k}", ["experiments/superpixel_crosstalk.py", "--run-dir",
                                      str(ART / f"fig5/seed{k}/run"), "--out", str(out), *CROSSTALK_ARGS]):
            new = json.loads((out / "crosstalk_report.json").read_text())
            old = load(ART / f"fig5/seed{k}/crosstalk/crosstalk_report.json")
            for key, what in (("table_b", "Table III, one seed"),
                              ("full_validation_mse", "Fig. 5(c) validation MSE"),
                              ("noise_sweep", "noise sweep")):
                record(f"crosstalk_seed{k}", what, new[key], old[key])

    if "table_i" in want:
        out = work / "table_i.json"
        runs = sorted(str(p.relative_to(ROOT)) for p in (ROOT / ART / "rgb_e2e").iterdir() if p.is_dir())
        if run("table_i", ["experiments/evaluate_rgb_e2e.py", "--runs", *runs, "--out", str(out)]):
            new, old = json.loads(out.read_text()), load(TABLES / "table_i.json")
            record("table_i", "Table I, per run", new["runs"], old["runs"])
            record("table_i", "Table I, mean and sd", {r["dataset"]: r for r in new["table"]},
                   {r["dataset"]: r for r in old["table"]})

    print(f"\nRecomputed outputs and logs: {work}\n")
    print(f"{'check':<28} {'compared with the archive':<30} {'values':>6}  {'max rel. diff':>13}")
    for name, what, n, worst, where in results:
        flag = "" if worst <= args.rtol else f"  > rtol at {where}"
        print(f"{name:<28} {what:<30} {n:>6}  {worst:>13.2e}{flag}")
    over = [r for r in results if r[3] > args.rtol]
    for f in failed:
        print("FAILED:", f)
    if not failed and not over:
        print(f"\nAll {len(results)} comparisons within rtol = {args.rtol:g}.")
    return 1 if failed or over else 0


if __name__ == "__main__":
    sys.exit(main())
