# metasurface-hsi-tradeoffs

Code for the experiments in

> L. Fitzpatrick, S. Molesky and K. Wang, "Spatial–Spectral Trade-offs in
> Metasurface-Based Snapshot Hyperspectral Imaging" (2026).

Every optimization and every table number in the paper is produced by a script
here. The optical model is [fouriax](fouriax/README.md), a differentiable
wave-optics library in JAX, included unchanged (v0.2.2, commit `19b46b4`). The
paper's runs used earlier fouriax versions with the same optics. With this copy
the scripts re-evaluate the trained outputs to within $2\times10^{-6}$ (Tables I
and III). Full reruns with this code reproduce the paper's numbers closely but
not exactly: proxy objectives within 0.3 % (mutual information) and 6 % (average
coherence, less than its spread over seeds), Table II within 0.1 % except the two
unconstrained $\chi = 1$ rows (+1.0 % and −3.6 %), Table I PSNR within 0.5 dB,
end-to-end and Fig. 5 validation losses 3–9 % lower, Table III 2–6 % lower. The
designs themselves differ in detail, because the optimizations amplify float-level
differences between library versions, and Fig. 5 training on a GPU is not bitwise repeatable
(repeated proxy runs in one installation were identical). The largest difference is in the natural-DIV2K
PSF overlaps of Table I (0.80/0.73/0.91 instead of 0.35/0.36/0.92), which depend
on the weak focused core of the defocused 1.300 µm PSF. Plotting code is not included: the scripts save
the arrays and numbers the figures show.

| Paper | Scripts |
|---|---|
| Fig. 3(a,b): average-coherence and mutual-information designs, LASSO reconstructions | `rgb_incoherent_imager.py`, `rgb_incoherent_imager_l1_decode.py` |
| Fig. 3(c,d), Table I: end-to-end designs on natural and cartoonized DIV2K | `rgb_e2e_cnn.py` (decoder in `rgb_decoder.py`), `evaluate_rgb_e2e.py` |
| Fig. 4, Table II: datacube shape and meta-atom model under the mutual-information objective | `svd_shape_sweep.py`, `shape_sweep_table.py` |
| Fig. 5, Table III: super-pixel spectrometer and its crosstalk | `spectra_e2e.py`, `superpixel_crosstalk.py` |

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

32 px sensor, $z = 200$ µm; the seed defaults to the paper's design for each
objective.

```bash
.venv/bin/python experiments/rgb_incoherent_imager.py --objective average_coherence --artifacts-dir <dir>
.venv/bin/python experiments/rgb_incoherent_imager.py --objective d_opt --artifacts-dir <dir>
.venv/bin/python experiments/rgb_incoherent_imager_l1_decode.py --artifact-dir <run dir> --device gpu --output-dir <dir>
```

About 100 s (average coherence) and 30 s (mutual information) per design, and
10 s per decode, on an RTX 3060.

### Fig. 3(c,d) and Table I: end-to-end designs

128 px DIV2K, $z = 2000$ µm, 200 epochs. Two seeds on each of the natural and
the cartoonized (`c16_l4`: 16 colours, 4 intensity levels) shards; Fig. 3 shows
seed 0, Table I averages the two seeds.

```bash
D=experiments/data/DIV2K
for set in div2k_nx128_shards div2k_c16_l4_nx128_shards; do
  for seed in 0 1; do
    .venv/bin/python experiments/rgb_e2e_cnn.py --train-npz $D/$set --valid-npz $D/$set \
      --seed $seed --artifacts-dir experiments/artifacts/rgb_e2e/${set%_nx128_shards}_seed$seed
  done
done
.venv/bin/python experiments/evaluate_rgb_e2e.py --runs experiments/artifacts/rgb_e2e/* --out table_i.json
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
  .venv/bin/python experiments/svd_shape_sweep.py --parametrization $model --no-plot --artifacts-dir $OUT/runs
  .venv/bin/python experiments/svd_shape_sweep.py --parametrization $model --sensor-bin 2 --prior-variance 25 \
    --no-plot --artifacts-dir $OUT/runs
done
.venv/bin/python experiments/shape_sweep_table.py --ladders $OUT --out table_ii.json
```

In the paper's runs each $(\text{model}, \chi)$ pair took 2–7 min with four
sharing an A100 (13.7 GB peak GPU memory for the four); the table takes
seconds. Table II reports the information score $\sum_i \log(1 + p\sigma_i^2)$
and the mean overlap between band PSFs.

### Fig. 5 and Table III: super-pixel spectrometer

Indian Pines, 94 bands in 800–1700 nm, 20×20 pillars over a 4×4 detector patch
at $z = 3$ µm, trained with a 5×5 periodic tiling and a scan-line hold-out.

```bash
.venv/bin/python experiments/spectra_e2e.py --artifacts-dir experiments/artifacts/fig5/run
.venv/bin/python experiments/superpixel_crosstalk.py --run-dir experiments/artifacts/fig5/run \
  --out experiments/artifacts/fig5/crosstalk --domains 3 5 7 11 --draws 10 --noise-draws 5 \
  --table-levels 0.02 0.05 0.1 --noise-sweep 0 0.005 0.01 0.02 0.05 0.1 0.2 0.5
```

Training: 37 min on an A100 for the paper run (34 GB peak GPU memory, with
an earlier fouriax). This version needs 6.9 GB: 45 min on an RTX 4080 SUPER (16 GB).
On smaller GPUs, set `XLA_PYTHON_CLIENT_ALLOCATOR=platform`: with JAX's default
memory pool, setup fragments the GPU memory and runs out on a 12 GB RTX 3060 (the
16 GB run above used it too). On a CPU
(`--device cpu`), a 1+1-epoch test run on a 12-core CPU took 10 min and 9.5 GB of
RAM with `--no-plot`, and 28 min and 22 GB with the plots (measured with fouriax
v0.2.0; v0.2.2 makes each CPU training step about 40 % slower). The crosstalk
evaluation runs on a CPU in about 75 s but needs more than 30 GB of RAM; with
`--band-chunk 2` it took 40 s and 2.1 GB and reproduced Table III to
$2\times10^{-6}$ (relative). It writes `crosstalk_report.json`:
Table III is `table_b`, and the validation MSE in Fig. 5(c) is
`full_validation_mse.per_pixel_mean_training_val_noise`.

## Trained outputs

The trained runs behind the paper's figures and tables are archived separately
(link to follow).
