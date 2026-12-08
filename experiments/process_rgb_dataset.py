"""Process DIV2K into the sharded NPZ datasets the RGB experiments read.

Images are resized to ``size`` x ``size`` (Lanczos) and stored as float32 RGB in
[0, 1], one shard per ``shard_size`` images, under
``<data-root>/DIV2K/div2k_nx<size>_shards/`` with a manifest. The module does not
download anything: if the train/valid images are missing it lists the archives
to download and where to put them. The paper uses ``--size 128``; the
cartoonized variants are made from these shards by ``make_div2k_palette.py``.

Usage, from the repo root::

    python experiments/process_rgb_dataset.py [--size 128]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
import zipfile
from dataclasses import dataclass
from functools import partial
from math import ceil
from pathlib import Path

import numpy as np
from PIL import Image

DATA_ROOT = Path(__file__).resolve().parent / "data"
DATASET_NAME = "div2k"
ROOT_DIR_NAME = "DIV2K"
EXPECTED_COUNTS = {"train": 800, "valid": 100}
VALID_EXTENSIONS = (".png",)


@dataclass(frozen=True)
class Archive:
    subset_name: str
    filename: str
    url: str
    expected_count: int


ARCHIVES = (
    Archive("train", "DIV2K_train_LR_bicubic_X2.zip",
            "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_LR_bicubic_X2.zip", 800),
    Archive("valid", "DIV2K_valid_LR_bicubic_X2.zip",
            "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_LR_bicubic_X2.zip", 100),
)


def dataset_root(data_root: Path) -> Path:
    data_root = Path(data_root)
    return data_root if data_root.name == ROOT_DIR_NAME else data_root / ROOT_DIR_NAME


def processed_shard_dir(data_root: Path, *, size: int) -> Path:
    return dataset_root(data_root) / f"{DATASET_NAME}_nx{size}_shards"


def manifest_path(data_root: Path, *, size: int) -> Path:
    return processed_shard_dir(data_root, size=size) / f"{DATASET_NAME}_manifest_nx{size}.json"


def _clear_directory_contents(root: Path) -> None:
    if not root.exists():
        return
    for path in root.iterdir():
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)


def has_processed_shards(data_root: Path, *, size: int, shard_size: int) -> bool:
    """Whether a complete set of shards for this size and shard size exists."""
    shard_dir = processed_shard_dir(data_root, size=size)
    path = manifest_path(data_root, size=size)
    if not path.exists():
        return False
    try:
        manifest = json.loads(path.read_text())
    except json.JSONDecodeError:
        return False
    if manifest.get("dataset_name") != DATASET_NAME:
        return False
    if manifest.get("size") != size or manifest.get("shard_size") != shard_size:
        return False
    for subset_name, expected_count in EXPECTED_COUNTS.items():
        if manifest.get(f"{subset_name}_count") != expected_count:
            return False
        records = manifest.get(f"{subset_name}_shards", [])
        if len(records) != ceil(expected_count / shard_size):
            return False
        processed = 0
        for record in records:
            filename = record.get("filename")
            if not filename or not (shard_dir / filename).exists():
                return False
            processed += int(record.get("num_samples", 0))
        if processed != expected_count:
            return False
    return True


def scan_images(root: Path) -> list[Path]:
    return sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS
    )


def _count_images(root: Path) -> int:
    return len(scan_images(root)) if root.exists() else 0


def _missing_dataset_message(data_root: Path) -> str:
    root = dataset_root(data_root)
    lines = [
        f"missing DIV2K train/valid under {root}",
        f"expected train dir: {root / 'train'}",
        f"expected valid dir: {root / 'valid'}",
        "",
        "Provide one of the following and rerun:",
        f"1. The image files directly under {root / 'train'} and {root / 'valid'}",
        f"2. The archives in {root / 'raw'}:",
    ]
    lines += [f"   - {a.filename}: {a.url}" for a in ARCHIVES]
    return "\n".join(lines)


def ensure_raw_dataset(data_root: Path) -> tuple[Path, Path]:
    """Return the train and valid image folders, extracting the archives if needed."""
    root = dataset_root(data_root)
    raw_dir = root / "raw"
    train_dir, valid_dir = root / "train", root / "valid"
    for path in (train_dir, valid_dir, raw_dir):
        path.mkdir(parents=True, exist_ok=True)
    if all(_count_images(root / s) == n for s, n in EXPECTED_COUNTS.items()):
        return train_dir, valid_dir

    for archive in ARCHIVES:
        subset_dir = root / archive.subset_name
        current = _count_images(subset_dir)
        if current == archive.expected_count:
            continue
        if current:
            print(f"found incomplete DIV2K {archive.subset_name} split with {current} images; "
                  "clearing subset directory")
            _clear_directory_contents(subset_dir)
        archive_path = raw_dir / archive.filename
        if not archive_path.exists():
            raise FileNotFoundError(_missing_dataset_message(data_root))
        with zipfile.ZipFile(archive_path, "r") as zip_ref:
            zip_ref.extractall(root)
        source_dir = root / f"DIV2K_{archive.subset_name}_LR_bicubic" / "X2"
        if source_dir.exists():
            for png_path in source_dir.glob("*.png"):
                shutil.move(str(png_path), str(subset_dir / png_path.name))
            shutil.rmtree(source_dir.parent, ignore_errors=True)
        final = _count_images(subset_dir)
        if final != archive.expected_count:
            raise RuntimeError(f"DIV2K {archive.subset_name} extraction incomplete: found "
                               f"{final} images, expected {archive.expected_count}")
    return train_dir, valid_dir


def process_single_image(image_path: Path, *, size: int) -> np.ndarray | None:
    """RGB image resized to size x size (Lanczos), float32 in [0, 1]."""
    try:
        with Image.open(image_path) as img:
            image = np.asarray(img.convert("RGB"))
        resized = Image.fromarray(image).resize((size, size), Image.Resampling.LANCZOS)
        return np.asarray(resized, dtype=np.float32) / 255.0
    except Exception as exc:
        print(f"warning: failed to process {image_path}: {exc}")
        return None


def save_shards(image_paths: list[Path], *, subset_name: str, output_dir: Path, size: int,
                shard_size: int, num_workers: int, force: bool) -> list[dict[str, object]]:
    if not image_paths:
        print(f"no images to process for subset={subset_name}")
        return []
    output_dir.mkdir(parents=True, exist_ok=True)
    total = len(image_paths)
    num_shards = ceil(total / shard_size)
    workers = num_workers if num_workers > 0 else (mp.cpu_count() or 1)
    print(f"processing DIV2K subset={subset_name} images={total} shards={num_shards} "
          f"shard_size={shard_size} workers={workers}")
    records: list[dict[str, object]] = []
    for idx in range(num_shards):
        lo, hi = idx * shard_size, min((idx + 1) * shard_size, total)
        files = image_paths[lo:hi]
        save_path = output_dir / (
            f"{DATASET_NAME}_{subset_name}_nx{size}_nwvl3_ns{len(files)}_shard{idx:03d}.npz"
        )
        if save_path.exists() and not force:
            print(f"skipping existing shard: {save_path}")
            records.append({"subset": subset_name, "shard_index": idx, "filename": save_path.name,
                            "num_samples": len(files), "skipped": True})
            continue
        print(f"  shard {idx + 1}/{num_shards}: files {lo}:{hi}")
        with mp.Pool(processes=workers) as pool:
            results = pool.map(partial(process_single_image, size=size), files)
        valid = [r for r in results if r is not None]
        if not valid:
            continue
        images = np.stack(valid, axis=0).astype(np.float32)
        metadata = {
            "dataset_name": DATASET_NAME, "subset": subset_name,
            "image_shape": [size, size, 3], "num_samples_total": total,
            "shard_samples": int(images.shape[0]), "shard_index": idx,
            "num_shards": num_shards, "img_size": [size, size],
        }
        np.savez_compressed(save_path, images=images, params_json=np.asarray(json.dumps(metadata)))
        records.append({"subset": subset_name, "shard_index": idx, "filename": save_path.name,
                        "num_samples": int(images.shape[0]), "skipped": False})
    return records


def process_dataset(*, data_root: Path = DATA_ROOT, size: int = 128, shard_size: int = 5000,
                    num_workers: int = 0, force: bool = False) -> Path:
    """Write the shards and manifest for ``size``; return the shard folder."""
    data_root = Path(data_root)
    output_dir = processed_shard_dir(data_root, size=size)
    if force or not has_processed_shards(data_root, size=size, shard_size=shard_size):
        _clear_directory_contents(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_dir, valid_dir = ensure_raw_dataset(data_root)
    paths = {"train": scan_images(train_dir), "valid": scan_images(valid_dir)}
    print(f"DIV2K train_images={len(paths['train'])} valid_images={len(paths['valid'])}")
    if {s: len(p) for s, p in paths.items()} != EXPECTED_COUNTS:
        raise ValueError(f"DIV2K has unexpected split sizes: train={len(paths['train'])} "
                         f"valid={len(paths['valid'])} (expected 800/100)")
    records = {
        subset: save_shards(p, subset_name=subset, output_dir=output_dir, size=size,
                            shard_size=shard_size, num_workers=num_workers, force=force)
        for subset, p in paths.items()
    }
    manifest = {
        "dataset_name": DATASET_NAME, "data_root": str(data_root),
        "dataset_root": str(dataset_root(data_root)), "output_dir": str(output_dir),
        "size": size, "shard_size": shard_size,
        "train_count": len(paths["train"]), "valid_count": len(paths["valid"]),
        "train_shards": records["train"], "valid_shards": records["valid"],
    }
    path = manifest_path(data_root, size=size)
    path.write_text(json.dumps(manifest, indent=2))
    print(f"saved manifest: {path}")
    return output_dir


def ensure_processed_dataset(*, data_root: Path = DATA_ROOT, size: int = 128,
                             shard_size: int = 5000, num_workers: int = 0) -> Path:
    """The shard folder for ``size``, processing DIV2K first if it is missing."""
    if has_processed_shards(data_root, size=size, shard_size=shard_size):
        return processed_shard_dir(data_root, size=size)
    return process_dataset(data_root=data_root, size=size, shard_size=shard_size,
                           num_workers=num_workers)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--size", type=int, default=128, help="image size in pixels (paper: 128)")
    parser.add_argument("--shard-size", type=int, default=5000)
    parser.add_argument("--num-workers", type=int, default=0, help="0: one per CPU")
    parser.add_argument("--force", action="store_true", help="rewrite existing shards")
    args = parser.parse_args()
    try:
        process_dataset(data_root=args.data_root, size=args.size, shard_size=args.shard_size,
                        num_workers=args.num_workers, force=args.force)
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
