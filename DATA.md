# Data sources and preparation

The external datasets are not redistributed. Downloads are explicit, and
`experiments/data/download_data.py` writes each archive through a temporary
file and checks it against `experiments/data/dataset_manifest.json` where a
checksum is recorded (Indian Pines; DIV2K's are not yet recorded, so its hashes
are only printed). If a source fails it tries the manifest's mirrors in turn:

```bash
python experiments/data/download_data.py --list
python experiments/data/download_data.py --dataset div2k
python experiments/data/download_data.py --dataset indian_pines
```

| Dataset | Source | Terms | Used by |
|---|---|---|---|
| DIV2K (train/valid LR bicubic ×2) | <https://data.vision.ee.ethz.ch/cvl/DIV2K/> | academic research; image copyright stays with the owners | Fig. 3, Table I |
| Indian Pines (`Indian_pines.mat`, `Indian_pines_gt.mat`) | <https://doi.org/10.4231/R7RX991C>; files from the EHU group's page, or (it returned HTTP 403 in December 2026) the identical copies at <https://huggingface.co/datasets/danaroth/indian_pines> | CC0 | Fig. 5, Table III |

## Processing

DIV2K: resize to 128 px and shard (`experiments/data/DIV2K/raw/` holds the two
zips; the shards go to `experiments/data/DIV2K/div2k_nx128_shards/`). The
cartoonized variants are made from these shards.

```bash
python experiments/process_rgb_dataset.py --size 128
python experiments/make_div2k_palette.py
```

Indian Pines: flatten the cube to `indian_pines_flat.npy` (21025 × 220, scaled
by the cube maximum) and write the 220 AVIRIS band centres to
`wavelengths.npy` (from `aviris_bands.txt`); `spectra_e2e.py` reads both and
uses the 94 bands in 800–1700 nm.

```bash
python experiments/data/indian_pines/preprocess_indian_pines.py
```

## Included data

The square-pillar meta-atom library (0.7 µm cells) used by the paper scripts:
`experiments/data/meta_atoms/square_pillar_0p7um_cell_sweep_results.npz`,
SHA-256 `e54a8a51ded9cbbcea69b86b92406638448acfa702b097e236460a52b9365aa0`.
