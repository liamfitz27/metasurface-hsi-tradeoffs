# Optics Core Guide

## Read first

- repo root `AGENTS.md`

Changes in this tree should preserve the explicit optics model and invariants
listed below. Read `README.md` or `docs/guides/user_guide.md` when public usage
is relevant.

## Invariants

- `Field` carries domain, grid, spectrum, and polarization state explicitly.
- Spatial-domain layers must reject k-space input; k-space layers must reject spatial input. Never add hidden spatial/k-space conversion.
- Jones support should broadcast or mix channels intentionally, never by accidental reshape.
- Propagation method selection belongs in planning utilities, not hidden inside unrelated layers.
- Keep validation errors specific; many tests assert exact failure modes.

## Physical power convention

- Raw `Field` and `Intensity` values keep the amplitude and power supplied by the caller; layers do not renormalize them.
- `Field.power()` / `Intensity.power()` integrate over pixel area in the spatial domain and apply Parseval scaling in k-space, so both representations agree.
- Passive optical paths and detector readout are contractive: they never increase power. Quantum efficiency is in `[0, 1]` and filter transmission magnitude is at most one.
- `DetectorArray` returns integrated power per detector pixel, weighted by source/detector pixel overlap area.
- `PSFImager.build_psf(...)` is the only normalization boundary (per-wavelength calibration-source power). Research-specific normalizations, such as HSI L2-isometric operators, belong in experiment code, not library defaults.

## Working style

- Before editing a module, find its tests with `grep -l <ModuleOrClassName> tests/*.py` and read the closest ones.
- Changes touching power, normalization, imaging, sensors, or readouts must also pass `tests/test_energy_conservation.py`, `tests/test_normalization.py`, `tests/test_readouts.py`, `tests/test_camera_sensor.py`, and `tests/test_psf_imager.py`.
- Prefer small, local changes over introducing new abstractions unless there is repeated pressure in at least two modules.
- If public behavior changes, update `README.md` or `docs/guides/user_guide.md`.

## Validation

- Fastest loop: `PYTHONPATH=src .venv/bin/python -m pytest -q tests/<target>.py`
- Broader optics checks: combine the nearest related test files before running the repo gate.
