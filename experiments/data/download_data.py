"""Explicitly download the external datasets used by the experiments.

This script never runs during installation or experiment import. It downloads
only when invoked by the user, writes through a temporary file, and verifies a
manifest checksum when one is available. The upstream sources currently do not
publish stable checksums for every archive, so the resulting SHA-256 is printed
for local provenance when the manifest value is null.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from urllib.request import Request, urlopen


HERE = Path(__file__).resolve().parent
MANIFEST_PATH = HERE / "dataset_manifest.json"


def load_manifest() -> dict[str, dict[str, object]]:
    with MANIFEST_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(
    *, urls: list[str], destination: Path, expected_sha256: str | None, force: bool
) -> None:
    """Fetch ``destination`` from the first of ``urls`` that answers (mirrors last)."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        observed = sha256(destination)
        if expected_sha256 and observed != expected_sha256:
            raise RuntimeError(
                f"checksum mismatch for existing file {destination}: "
                f"expected {expected_sha256}, got {observed}; use --force to replace it"
            )
        print(f"exists: {destination} (sha256={observed})")
        return

    temporary = destination.with_name(destination.name + ".part")
    if temporary.exists():
        temporary.unlink()

    failures = []
    for url in urls:
        request = Request(url, headers={"User-Agent": "dataset-download/1.0"})
        print(f"downloading: {url}")
        try:
            with urlopen(request, timeout=60) as response, temporary.open("wb") as handle:
                shutil.copyfileobj(response, handle, length=1024 * 1024)
            observed = sha256(temporary)
            if expected_sha256 and observed != expected_sha256:
                raise RuntimeError(f"checksum mismatch: expected {expected_sha256}, got {observed}")
        except (OSError, RuntimeError) as error:
            temporary.unlink(missing_ok=True)
            print(f"  failed: {error}")
            failures.append(f"{url}: {error}")
            continue
        temporary.replace(destination)
        print(f"saved: {destination} (sha256={observed})")
        return
    raise RuntimeError(f"could not download {destination.name}:\n  " + "\n  ".join(failures))


def main() -> None:
    manifest = load_manifest()
    parser = argparse.ArgumentParser(
        description="Explicitly download external experiment datasets into experiments/data."
    )
    parser.add_argument("--dataset", choices=("all", *sorted(manifest)), default="all")
    parser.add_argument("--data-root", type=Path, default=HERE)
    parser.add_argument("--force", action="store_true", help="replace existing files")
    parser.add_argument("--list", action="store_true", help="list sources without downloading")
    args = parser.parse_args()

    selected = sorted(manifest) if args.dataset == "all" else [args.dataset]
    if args.list:
        for name in selected:
            dataset = manifest[name]
            print(f"{name}: {dataset['source_url']}")
            for item in dataset["files"]:
                print(f"  {item['filename']}: {item['url']}")
                for mirror in item.get("mirror_urls", []):
                    print(f"    mirror: {mirror}")
        return

    for name in selected:
        dataset = manifest[name]
        raw_subdirectory = Path(str(dataset["raw_subdirectory"]))
        for item in dataset["files"]:
            filename = str(item["filename"])
            urls = [str(item["url"]), *map(str, item.get("mirror_urls", []))]
            expected = item.get("sha256")
            download_file(
                urls=urls,
                destination=args.data_root / raw_subdirectory / filename,
                expected_sha256=str(expected) if expected else None,
                force=args.force,
            )


if __name__ == "__main__":
    main()
