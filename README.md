# metasurface-hsi-tradeoffs

Code for the experiments in

> L. Fitzpatrick, S. Molesky and K. Wang, "Spatial–Spectral Trade-offs in
> Metasurface-Based Snapshot Hyperspectral Imaging" (2026).

Every optimization and every table number in the paper is produced by a script
here. The optical model is [fouriax](fouriax/README.md), a differentiable
wave-optics library in JAX, included unchanged (v0.2.2, commit `19b46b4`). Every result in the paper was computed with
this copy. The end-to-end designs (Fig. 3(c,d), Table I) and the
super-pixel spectrometer (Fig. 5, Table III) were trained with five seeds each
(0–4): the tables give the mean ± standard deviation over the seeds, and the
figures show the seed with the lowest validation error. The proxy designs
(Fig. 3(a,b)) show the best objective of seeds 1–5, and the shape sweep (Fig. 4,
Table II) is one run per design (seed 42). Training on a GPU is not bitwise
repeatable, so a rerun of the same seed gives a different design: seed 0 of
Fig. 5 trained on two GPUs gave validation errors 13 % apart, as much as the
spread over seeds, and the natural-DIV2K PSF overlaps of Table I range from 0.18
to 0.87 between seeds. Compare a rerun with the spread in the tables, not with
one seed. The optimizations also amplify float-level differences between
library versions: with fouriax v0.2.0 (this repository's first commit), Table
II agreed with this copy to 0.03 %, the mutual-information objectives to 0.12 %
and the average-coherence objectives to 1.8 %; with an earlier, unreleased
version, Table II differed by up to 3.6 % in its two unconstrained $\chi = 1$
rows. Plotting code is not included: the scripts save
the arrays and numbers the figures show.

| Paper | Scripts |
|---|---|
| Fig. 3(a,b): average-coherence and mutual-information designs, LASSO reconstructions | `rgb_incoherent_imager.py`, `rgb_incoherent_imager_l1_decode.py` |
| Fig. 3(c,d), Table I: end-to-end designs on natural and cartoonized DIV2K | `rgb_e2e_cnn.py` (decoder in `rgb_decoder.py`), `evaluate_rgb_e2e.py` |
| Fig. 4, Table II: datacube shape and meta-atom model under the mutual-information objective | `svd_shape_sweep.py`, `shape_sweep_table.py` |
| Fig. 5, Table III: super-pixel spectrometer and its crosstalk | `spectra_e2e.py`, `superpixel_crosstalk.py`, `superpixel_seed_table.py` |

All scripts are in `experiments/`; data helpers are in `experiments/data/`.

## Setup

Python 3.12, from the repository root:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

This installs fouriax (editable) and the script dependencies. Tested on Linux
with Python 3.12.7, jax 0.12.1 (CUDA 12), flax 0.12.12, numpy 2.5.5, scipy 1.18.1,
scikit-learn 1.9.1, Pillow 13.0.0 and matplotlib 3.11.2. On a CUDA machine
install the matching JAX build afterwards, e.g.
`.venv/bin/python -m pip install "jax[cuda12]==<installed jax version>"`.
Every script takes `--help`; its defaults are the paper's settings, so the
commands below pass only what differs between runs. Run them from the
repository root. Outputs go to `experiments/artifacts/` unless a folder is given.

## Data

DIV2K and Indian Pines are downloaded, not included; the meta-atom library is
included. Sources, terms and checksums are in [DATA.md](DATA.md).

```bash
.venv/bin/python experiments/data/download_data.py --dataset div2k
.venv/bin/python experiments/data/download_data.py --dataset indian_pines
.venv/bin/python experiments/process_rgb_dataset.py           # 128 px DIV2K shards
.venv/bin/python experiments/make_div2k_palette.py            # cartoonized variants, about 1 min
.venv/bin/python experiments/data/indian_pines/preprocess_indian_pines.py
```

Shards made with a recent Pillow differ from the paper's in 2 of the 800
training images (resampling of images 24 and 349, by at most 0.0275); the
validation shards are identical.

## Paper runs

Runtimes and memory are those of the paper's runs unless noted.

### Fig. 3(a,b): proxy designs and LASSO reconstructions

32 px sensor, $z = 200$ µm. The paper optimizes seeds 1–5 of each objective
and decodes each design; Fig. 3 shows the best objective of each, average
coherence seed 2 and mutual information (`d_opt`) seed 4 (the seed defaults).

```bash
P=experiments/artifacts/proxy
for obj in average_coherence d_opt; do
  for seed in 1 2 3 4 5; do
    .venv/bin/python experiments/rgb_incoherent_imager.py --objective $obj --seed $seed --artifacts-dir $P/$obj/seed$seed
    .venv/bin/python experiments/rgb_incoherent_imager_l1_decode.py --artifact-dir $P/$obj/seed$seed/${obj}_* \
      --device gpu --output-dir $P/decode_${obj}_seed$seed
  done
done
```

Each design goes in a time-stamped folder (`$P/$obj/seed$seed/${obj}_<date>_<time>`);
its decode goes in a folder of the same name under `decode_${obj}_seed$seed`. The ten
designs and their decodes took 13 min in all on an A100; on an RTX 3060, about 100 s (average
coherence) and 30 s (mutual information) per design, and 10 s per decode.

### Fig. 3(c,d) and Table I: end-to-end designs

128 px DIV2K, $z = 2000$ µm, 200 epochs. Five seeds on each of the natural and
the cartoonized (`c16_l4`: 16 colours, 4 intensity levels) shards; Fig. 3 shows
the seed with the highest validation PSNR (4 natural, 2 cartoonized), and Table I
gives the mean ± standard deviation over the five, as the evaluation script
prints them (`--from-json <table_i.json>` prints the table again without evaluating).

```bash
D=experiments/data/DIV2K
for set in div2k_nx128_shards div2k_c16_l4_nx128_shards; do
  for seed in 0 1 2 3 4; do
    .venv/bin/python experiments/rgb_e2e_cnn.py --train-npz $D/$set --valid-npz $D/$set \
      --seed $seed --artifacts-dir experiments/artifacts/rgb_e2e/${set%_nx128_shards}_seed$seed
  done
done
.venv/bin/python experiments/evaluate_rgb_e2e.py --runs experiments/artifacts/rgb_e2e/* \
  --out experiments/artifacts/tables/table_i.json
```

About 1 h per training run on an A100 (32 GB peak GPU memory); the evaluation
takes 20–75 s per run on a CPU (2.7 GB of RAM). Table I reports PSNR at 0.5, 2
and 5 % test noise, colour recovery and sensor-PSF overlaps.

### Fig. 4 and Table II: shape sweep

Pillar (`meta_atom`), unconstrained (`complex_full`) and Decker-form resonator
(`lorentzian`) models at $\chi = 1, 16, 256$, $z = 50$ µm, seed 42, at detector
binning $C = 1$ and $C = 4$ (`--sensor-bin 2 --prior-variance 25`). Each command
sweeps the three $\chi$:

```bash
OUT=experiments/artifacts/svd_shape_sweep/paper
for model in meta_atom complex_full lorentzian; do
  .venv/bin/python experiments/svd_shape_sweep.py --parametrization $model --no-plot --artifacts-dir $OUT/C1/runs
  .venv/bin/python experiments/svd_shape_sweep.py --parametrization $model --sensor-bin 2 --prior-variance 25 \
    --no-plot --artifacts-dir $OUT/C4/runs
done
.venv/bin/python experiments/shape_sweep_table.py --ladders $OUT/C1 $OUT/C4 \
  --out experiments/artifacts/tables/table_ii.json
```

The paper's runs took 9 and 12 min on one A100 for the nine designs at each
$C$, eight running at a time (16 GB peak GPU memory for the eight); the table
takes seconds. Table II reports the information score $\sum_i \log(1 + p\sigma_i^2)$
and the mean overlap between band PSFs.

### Fig. 5 and Table III: super-pixel spectrometer

Indian Pines, 94 bands in 800–1700 nm, 20×20 pillars over a 4×4 detector patch
at $z = 3$ µm, trained with a 5×5 periodic tiling and a scan-line hold-out. The
paper trains seeds 0–4 (`--seed`, default 0); Fig. 5 shows seed 1, the lowest
validation error, and Table III gives the mean ± standard deviation over the five.

```bash
for seed in 0 1 2 3 4; do
  R=experiments/artifacts/fig5/seed$seed
  .venv/bin/python experiments/spectra_e2e.py --seed $seed --artifacts-dir $R/run
  .venv/bin/python experiments/superpixel_crosstalk.py --run-dir $R/run --out $R/crosstalk --band-chunk 2 \
    --domains 3 5 7 11 --draws 10 --noise-draws 5 --table-levels 0.02 0.05 0.1 \
    --noise-sweep 0 0.005 0.01 0.02 0.05 0.1 0.2 0.5
done
```

Table III over the seeds (mean ± standard deviation, and the per-seed crosstalk
increases quoted in Sec. 4.3), from the crosstalk report of each seed, in a second:

```bash
.venv/bin/python experiments/superpixel_seed_table.py \
  --reports experiments/artifacts/fig5/seed{0,1,2,3,4}/crosstalk/crosstalk_report.json \
  --out experiments/artifacts/tables/table_iii.json
```

Training: about 23 min per seed on an A100 with this version (an earlier run
with an older fouriax took 37 min and 34 GB of peak GPU memory). This version needs 6.9 GB: 45 min on an RTX 4080 SUPER (16 GB).
On smaller GPUs, set `XLA_PYTHON_CLIENT_ALLOCATOR=platform`: with JAX's default
memory pool, setup fragments the GPU memory and runs out on a 12 GB RTX 3060 (the
16 GB run above used it too). On a CPU
(`--device cpu`), a 1+1-epoch test run on a 12-core CPU took 10 min and 9.5 GB of
RAM with `--no-plot`, and 28 min and 22 GB with the plots (measured with fouriax
v0.2.0; v0.2.2 makes each CPU training step about 40 % slower). The crosstalk
evaluation runs on a CPU: with `--band-chunk 2`, as above, it took 40–80 s and
2.1 GB of RAM per seed (the paper's reports were made this way); without it, it
needs more than 30 GB of RAM and gives the same table to $2\times10^{-6}$
(relative). It writes `crosstalk_report.json`:
Table III is `table_b`, and the validation MSE in Fig. 5(c) is
`full_validation_mse.per_pixel_mean_training_val_noise`.

## Trained outputs

The runs behind the paper's figures and tables are archived on Zenodo,
[doi:10.5281/zenodo.25132604](https://doi.org/10.5281/zenodo.25132604), as four
zip files: `e2e.zip` (318 MB), `superpixel.zip` (77 MB),
`proxy.zip` (14 MB) and `shape_sweep.zip` (4 MB). Unzip them at the root of this
repository:

```bash
for z in e2e superpixel proxy shape_sweep; do unzip -n path/to/$z.zip; done
shasum -a 256 -c path/to/SHA256SUMS      # optional: every file as archived
```

Each run then sits in `experiments/artifacts/` exactly where the commands above
write it, with the tables in `experiments/artifacts/tables/`, so every command
that reads runs (`evaluate_rgb_e2e.py`, `rgb_incoherent_imager_l1_decode.py`,
`shape_sweep_table.py`, `superpixel_crosstalk.py`, `superpixel_seed_table.py`)
works on them unchanged, without training. Paths recorded in the run files are
relative to this repository's root. To check that the archived runs reproduce the
archived tables in your installation (data downloaded and processed as above):

```bash
.venv/bin/python experiments/check_outputs.py
```

It re-evaluates the ten end-to-end runs (Table I), decodes the two Fig. 3(a,b)
designs, reruns the crosstalk analysis of seed 1 (Fig. 5(c), Table III), rebuilds
Tables II and III, writes everything to a temporary folder and prints the largest
relative difference of each against the archived values: about 4 min on a laptop
CPU (Apple M4 Pro; most of it the Table I evaluation) and under 3 GB of RAM.
