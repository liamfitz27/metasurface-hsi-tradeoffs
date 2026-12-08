# fouriax

Differentiable free-space propagation and Fourier optics in JAX for meta-optics inverse design.

**fouriax** is a JAX library for simulating and optimizing Fourier-optics systems with automatic differentiation. It provides composable layers for wave propagation, phase/amplitude modulation, polarization (Jones calculus), meta-atom lookup tables, PSF imaging, and sensor readout — all fully traceable through JAX for meta-optics inverse design.

Documentation: <https://liamfitz27.github.io/fouriax/>

> [!NOTE]
> This project was developed with assistance from large language models (LLMs). The authors review and maintain the code, tests, and documentation.

## Features

- **Composable optical stack** — build coherent systems from `OpticalLayer` transforms composed in an `OpticalModule`, with explicit spatial ↔ k-space domain transitions via `FourierTransform` / `InverseFourierTransform`.
- **Propagation** — Angular Spectrum Method (`ASMPropagator`), Rayleigh–Sommerfeld (`RSPropagator`), and k-space transfer function (`KSpacePropagator`). `plan_propagation()` is the recommended high-level entry point: it selects the propagator, plans the working grid, precomputes reusable transfer data, and binds the plan to its grid, spectrum, and distance.
- **Modulation layers** — `PhaseMask`, `AmplitudeMask`, `ComplexMask`, `ThinLens`, plus k-space equivalents (`KSpacePhaseMask`, `KSpaceAmplitudeMask`, `KSpaceComplexMask`).
- **Jones polarization** — full 2×2 Jones matrix layers (`JonesMatrixLayer`, `KJonesMatrixLayer`) and per-channel field diagnostics.
- **Meta-atom libraries** — wavelength- and geometry-parameterized lookup tables with multilinear interpolation (`MetaAtomLibrary`, `MetaAtomInterpolationLayer`).
- **PSF imaging** — explicit `Intensity` data model and shift-invariant PSF/OTF filtering via `PSFImager`.
- **Deterministic readout** — `integrate_intensity(...)` for regional power, `Field.power()` / `Intensity.power()` for spatial power, and `DetectorArray` for overlap-integrated detector power.
- **NA-limited propagation** — k-space `na_limit` support in `plan_propagation()` and `KSpacePropagator`.
- **End-to-end differentiable** — every layer traces through JAX for gradient-based optimization with Optax.

## Installation

```bash
git clone <repo-url>
cd fouriax
pip install -e ".[dev,examples]"
```

Requires Python ≥ 3.12. Core dependencies: JAX, NumPy, and Optax. Plotting,
experiment, CUDA, and development dependencies are available through optional
extras.

## Quickstart

For most workflows, start with `plan_propagation(...)` rather than constructing
`ASMPropagator` or `RSPropagator` directly. It is the intended entry point when
the simulation setup is fixed across repeated forward passes, especially in
optimization loops.

```python
import jax
import fouriax as fx

# Define grid, spectrum, and input field
grid = fx.Grid.from_extent(nx=64, ny=64, dx_um=1.0, dy_um=1.0)
spectrum = fx.Spectrum.from_scalar(0.532)  # 532 nm
field = fx.Field.plane_wave(grid=grid, spectrum=spectrum)

# Build an optical system: random phase mask → propagate 1 mm
key = jax.random.PRNGKey(0)
phase = jax.random.uniform(key, (1, 64, 64)) * 2 * 3.14159
propagator = fx.plan_propagation(
    mode="auto", grid=grid, spectrum=spectrum, distance_um=1000.0,
)
module = fx.OpticalModule(
    layers=(fx.PhaseMask(phase_map_rad=phase), propagator)
)

# Forward pass — fully differentiable
output = module.forward(field)
intensity = output.intensity()  # unbatched: (num_wavelengths, ny, nx)
```

Why `plan_propagation(...)`:

- It chooses between ASM and RS from the sampling regime when `mode="auto"`.
- It applies the propagation-grid planning needed for stable sampled propagation; pixelated masks are sampled exactly onto the finer grid (`input_sampling="cell"`), and `output_grid="propagation"` returns the fine field for detector integration.
- For ASM and k-space propagation, it precomputes the diagonal transfer stack once and reuses it across repeated calls.

So even when you know you want ASM, prefer:

```python
propagator = fx.plan_propagation(
    mode="asm",
    grid=grid,
    spectrum=spectrum,
    distance_um=1000.0,
)
```

and reach for `ASMPropagator(...)` or `RSPropagator(...)` directly only when
you specifically need manual low-level control.

Raw field and intensity amplitudes are never normalized implicitly. The
PSF builder explicitly normalizes each wavelength by calibration
source input power; passive PSFs therefore have integrated throughput at most
one. HSI and other research workflows can apply their own operator-level L2
normalization when needed.

## Examples

Tutorial source scripts live in `examples/scripts/`. They use `#%%` markers and
can be run interactively in notebook-aware editors or converted to temporary
Jupyter notebooks with [Jupytext](https://jupytext.readthedocs.io/). Generated
notebooks are not tracked.

Recommended example order:

```text
basic_propagation

lens_optimization

4f_correlator
or
hologram_coherent_logo
or
psf_camera

then the family extensions and more specialized examples
```

Example families:

```text
lens_optimization
├── sensitivity_analysis
└── metaatom_optimization

4f_correlator
└── 4f_edge_optimization

hologram_coherent_logo
└── holography_polarized_dual

psf_camera
onn_mnist
```

Suggested progression:

- Start with `basic_propagation` to learn the core objects: `Grid`, `Spectrum`, `Field`, `OpticalModule`, `DetectorArray`, and `plan_propagation()`.
- Move to `lens_optimization` for the main differentiable-optics workflow used across the library.
- Then choose a direction: `4f_correlator` for Fourier optics, `hologram_coherent_logo` for phase-only design, or `psf_camera` for PSF imaging.
- After that, use the family extensions and more specialized examples.

| Example | Script | Description |
|---|---|---|
| Basic Propagation | [`basic_propagation.py`](examples/scripts/basic_propagation.py) | Minimal optical stack using `Grid`, `Field`, `ThinLens`, and `plan_propagation()` |
| Lens Optimization | [`lens_optimization.py`](examples/scripts/lens_optimization.py) | Learn a phase mask to focus a plane wave |
| 4f Correlator | [`4f_correlator.py`](examples/scripts/4f_correlator.py) | Matched-filter cross-correlation in a 4f system |
| 4f Edge Optimization | [`4f_edge_optimization.py`](examples/scripts/4f_edge_optimization.py) | Optimize a spiral phase filter for edge detection |
| Coherent Hologram | [`hologram_coherent_logo.py`](examples/scripts/hologram_coherent_logo.py) | Phase-only hologram via GS-style optimization |
| Polarized Holography | [`holography_polarized_dual.py`](examples/scripts/holography_polarized_dual.py) | Dual-pattern holography with Jones polarization |
| PSF Camera | [`psf_camera.py`](examples/scripts/psf_camera.py) | Shift-invariant PSF imaging simulation |
| Meta-Atom Optimization | [`metaatom_optimization.py`](examples/scripts/metaatom_optimization.py) | Optimize meta-atom geometries for focusing |
| ONN MNIST | [`onn_mnist.py`](examples/scripts/onn_mnist.py) | Optical neural network for MNIST classification |

## Project Structure

```
src/fouriax/
  fft.py           # FFT convolution utilities
  analysis.py      # Fisher information, sensitivity analysis, design optimality
  optim.py         # Optimization loops, batching, and loss helpers for examples
  optics/          # Core optics types and layers: grid, field, propagation, polarization, imaging, readouts, meta-atoms
examples/
  scripts/         # Runnable Python scripts
cluster/           # Alliance cluster venv setup and its pinned lock file
tests/             # pytest suite (propagation, layers, polarization, meta-atoms, …)
docs/              # User and contributor documentation
```

## Development

```bash
scripts/dev_setup.sh      # create .venv, install deps, set up pre-commit hooks
scripts/tests_local.sh    # run ruff + mypy + pytest
pip install -e ".[dev,docs]"
python -m sphinx -b html docs docs/_build/html
```

See `docs/development/DEVELOPMENT_WORKFLOW.md` for the full git flow and CI expectations.
