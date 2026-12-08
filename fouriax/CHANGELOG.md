# Changelog

## 0.2.2

- Rayleigh–Sommerfeld propagation convolves the wavelengths with `lax.map`
  instead of an unrolled Python loop. Results are unchanged (identical on CPU
  in the tests). The gradient of each per-wavelength slice in the old loop was
  a zero-padded copy of the whole wavelength stack, and on the GPU XLA kept
  one such copy per wavelength alive: a 94-wavelength 1024² model needed
  69 GiB per training step. Each wavelength is also checkpointed, so the
  backward pass recomputes its padded FFT rather than storing one per
  wavelength: 2.6 GiB per step for that model.

## 0.2.1

- Removed the `experiments` optional-dependency group (flax, scikit-learn and
  friends). It served research scripts that no longer live in this
  repository; projects that use fouriax list their own dependencies.

## 0.2.0

Changes that alter numerical results are marked **(numerics)**.

### Propagation

- **(numerics)** Inputs are moved onto a finer propagation grid by exact cell
  sampling (`input_sampling="cell"`, the new default on `RSPropagator`,
  `ASMPropagator` and `plan_propagation`): each input sample becomes a constant
  block of `samples_per_cell × samples_per_cell` propagation samples, centred
  on the propagation grid. This is the right model for pixelated masks
  (metasurface pillars, SLM pixels) and conserves power exactly. The previous
  bilinear interpolation smeared neighbouring cells together and lost 17–29 %
  of the power of a random pillar mask; it stays available as
  `input_sampling="bilinear"` for smooth inputs.
- The planner (`recommend_nyquist_grid`) chooses an odd number of samples per
  cell for cell sampling, which puts a propagation sample at every cell centre,
  and pads to a size with the parity needed for exact centring (a power of two
  for even inputs, a 3,5,7-smooth size for odd ones). `samples_per_cell=`
  overrides the automatic choice; a value coarser than Nyquist warns.
- New `output_grid` option. `"input"` (default) returns the field on the input
  grid, sampled at the cell centres, as before. `"propagation"` returns it on
  the fine propagation grid, cropped to the input extent, so a detector can
  integrate the fine field instead of point samples (e.g. for detector
  pixels much larger than the cells). The padded margin is not returned: the RS
  kernel is truncated and ASM wraps around there.
- **(numerics)** The Rayleigh–Sommerfeld kernel includes the near-field factor
  `(1 + i / (k r))` (exactly `-2 dG/dz`); the change is below 1 % for
  $z \ge 50$ µm in the near infrared and several percent at a few micrometres.
- **(numerics)** RS kernels are sampled at zero displacement on even grids; the
  propagated field was shifted by half a sample before.

### PSF imaging

- `IncoherentImager` is renamed `PSFImager` (no alias).
- **(numerics)** PSF convolution kernels are centred on the calibration source on
  every grid. On even grids `forward` shifted images by about one pixel with
  `calibration_source="impulse"` and half a pixel with `"plane_wave_focus"`.
  The PSF is now binned onto windows centred on whole-pixel displacements from
  the source position (`PSFImager.calibration_origin_um`); where those windows
  coincide with PSF pixels the kernel is an exact shift. Odd grids are
  unchanged. `linear_operator` uses the same kernels as `forward`, with or
  without `conv_grid`.
- `PSFImager.output_distance_um` must match the propagator's `distance_um` when
  the propagator has one.
- Removed `enforce_nonnegative_psf`: a PSF built from intensities is
  nonnegative already, and the clamp could only hide errors.

### Power, sensors and binning

- **(numerics)** `Field.power()` of a k-space field applies Parseval's identity, so
  `field.to_kspace().power() == field.to_spatial().power()`.
- Area binning (detectors and PSF kernels) is separable, one overlap matrix per
  axis, instead of a dense four-dimensional overlap tensor (about 27 GB for a
  640 → 128 grid).
- `DetectorArray` rejects negative quantum efficiencies.

### Optimisation

- `optimize` and `optimize_minibatches` include the final post-update state in
  best-state selection.

### Removed

- `aperture_diameter_um` on `KSpacePhaseMask`, `KSpaceAmplitudeMask`,
  `KSpaceComplexMask` and `KJonesMatrixLayer`: it was stored but never applied.
  Use `na_limit` or an explicit k-space amplitude mask. `ThinLens` keeps its
  aperture, which is applied.
- `enforce_nonnegative_psf` on `PSFImager`.
