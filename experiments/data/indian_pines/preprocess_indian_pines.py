"""Flatten the Indian Pines hyperspectral cube into a 2-D NumPy array.

Writes ``indian_pines_flat.npy`` (21025 x 220, scaled by the cube maximum) and
``wavelengths.npy`` (the 220 AVIRIS band centres in nm, column 3 of
``aviris_bands.txt``), the two files ``spectra_e2e.py`` reads.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Flatten Indian_pines.mat from (145, 145, 220) to (21025, 220).",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=str(root / "Indian_pines.mat"),
        help="Path to the raw Indian Pines MATLAB file.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(root / "indian_pines_flat.npy"),
        help="Path for the flattened NumPy array.",
    )
    parser.add_argument(
        "--bands",
        type=str,
        default=str(root / "aviris_bands.txt"),
        help="AVIRIS band table (band, index, centre nm, FWHM nm, ...).",
    )
    parser.add_argument(
        "--wavelengths-output",
        type=str,
        default=str(root / "wavelengths.npy"),
        help="Path for the band-centre wavelengths in nm.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(f"input file not found: {input_path}")

    data = loadmat(input_path)
    if "indian_pines" not in data:
        raise KeyError("expected key 'indian_pines' in Indian_pines.mat")

    cube = np.asarray(data["indian_pines"], dtype=np.float32)
    expected_shape = (145, 145, 220)
    if cube.shape != expected_shape:
        raise ValueError(f"expected cube shape {expected_shape}, got {cube.shape}")

    flat = cube.reshape(expected_shape[0] * expected_shape[1], expected_shape[2])
    max_value = float(np.max(flat))
    if max_value <= 0.0:
        raise ValueError(f"expected positive max value for normalization, got {max_value}")
    flat = flat / max_value
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, flat.astype(np.float32))

    wavelengths_nm = np.loadtxt(args.bands)[:, 2]
    if wavelengths_nm.shape != (expected_shape[2],):
        raise ValueError(f"expected {expected_shape[2]} band centres, got {wavelengths_nm.shape}")
    wavelengths_path = Path(args.wavelengths_output)
    wavelengths_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(wavelengths_path, wavelengths_nm)

    print(f"input={input_path}")
    print("key=indian_pines")
    print(f"input_shape={cube.shape}")
    print(f"output_shape={flat.shape}")
    print(f"normalization_max={max_value}")
    print(f"output={output_path}")
    print(f"wavelengths={wavelengths_path} ({wavelengths_nm[0]:.2f}-{wavelengths_nm[-1]:.2f} nm)")


if __name__ == "__main__":
    main()
