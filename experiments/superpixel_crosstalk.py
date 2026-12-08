"""Crosstalk between neighbouring super-pixels in the Fig. 5 scalar model.

An isolated-super-pixel model propagates a single 20x20 super-pixel and crops
the result back to its own 14 um patch, so light leaving the patch is lost and
light from neighbours never arrives. This script

1. rebuilds that forward model from the saved geometry and checks it against
   ``optimized_field_psf``/``optimized_sensor_psf`` and the saved noise-free
   preview reconstructions;
2. embeds the super-pixel's transmitted field in an opaque NxN-super-pixel
   domain, propagates it, and reports per band the fraction of transmitted
   power landing on its own detector patch and on each neighbour;
3. evaluates the trained decoder on the centre patch of a tiled array (incoherent
   sum over super-pixels) with neighbours that are isolated (zero), identical,
   random validation spectra, or the real Indian Pines image neighbours.

The detector calibration is the trained one (incident-power normalization: one
gain for all bands, from the run's config.json); neighbour light enters as
extra signal. The defaults are the propagation settings of the paper's Fig. 5
run.

Run with the repo venv (vendored fouriax); the decoder, data loading and library come
from ``spectra_e2e.py``:
    .venv/bin/python experiments/superpixel_crosstalk.py --run-dir <artifact> --out <dir>
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True, help="Fig. 5 artifact folder")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=EXPERIMENTS / "data",
                    help="folder with indian_pines/ and meta_atoms/ (default experiments/data)")
    ap.add_argument("--domains", type=int, nargs="+", default=[3, 5, 7],
                    help="embedding domain sizes in super-pixels (odd)")
    ap.add_argument("--draws", type=int, default=10, help="random-neighbour draws")
    ap.add_argument("--noise-draws", type=int, default=5, help="noise realisations per case")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--table-levels", type=float, nargs="+", default=None, metavar="LEVEL",
                    help="Table B: MSE with same-spectrum and real image neighbours (5x5), real "
                         "neighbours split into interior/edge pixels by the class map, at these noise levels")
    ap.add_argument("--noise-sweep", type=float, nargs="+", default=None, metavar="LEVEL",
                    help="also evaluate the trained decoder (no retraining) at these noise levels "
                         "(fraction of each sample's mean |y|), using the trained forward model")
    ap.add_argument("--propagation-mode", choices=("asm", "rs"), default="rs")
    ap.add_argument("--nyquist-factor", type=float, default=4.0)
    ap.add_argument("--min-padding-factor", type=float, default=1.0)
    ap.add_argument("--mask-scheme", choices=("bilinear", "cell"), default="cell",
                    help="how the 0.7 um field is put on the propagation grid (fouriax input_sampling): "
                         "bilinear interpolation between cell centres (default, the earlier trained "
                         "models) or one uniform value per cell")
    ap.add_argument("--readout", choices=("coarse", "fine"), default="coarse",
                    help="coarse: propagated field sampled back at the 0.7 um cell centres before the "
                         "detector (fouriax output_grid='input', the trained model); fine: the detector "
                         "integrates the intensity on the propagation grid (output_grid='propagation')")
    ap.add_argument("--samples-per-cell", type=int, default=None,
                    help="propagation samples per 0.7 um cell (overrides the planner's Nyquist "
                         "refinement; padding still from --min-padding-factor)")
    ap.add_argument("--band-chunk", type=int, default=None,
                    help="propagate this many bands at a time (memory); results are unchanged")
    args = ap.parse_args()

    import jax
    import jax.numpy as jnp
    import spectra_e2e as exp
    from flax import serialization

    import fouriax as fx

    t0 = time.time()
    cfg_json = json.loads((args.run_dir / "config.json").read_text())
    if cfg_json.get("periodic_fold"):  # the trained model's own fold is always needed
        args.domains = sorted(set(args.domains) | {int(cfg_json["periodic_fold"])})
    for key in ("spectra_path", "wavelengths_path", "meta_atom_npz"):
        # Runs made on another machine record absolute paths; map them into --data-dir.
        path = Path(cfg_json[key])
        if not path.exists() and "data" in path.parts:
            cfg_json[key] = str(args.data_dir.joinpath(*path.parts[path.parts.index("data") + 1:]))
    res = dict(np.load(args.run_dir / "result.npz"))
    params = serialization.msgpack_restore((args.run_dir / "model_params.msgpack").read_bytes())
    raw_optical = jnp.asarray(params["best_params"]["optical"])
    decoder_params = params["best_params"]["decoder"]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {"run_dir": str(args.run_dir), "fouriax_src": str(Path(fx.__file__).resolve().parent)}

    # ---- library, as in training (|t| <= 1 clip) ----
    library = exp.load_pillar_library(cfg_json["meta_atom_npz"], speed_of_light_m_per_s=cfg_json["speed_of_light"])
    side = library.parameter_axes[0]
    min_b = jnp.array([side[0]], dtype=jnp.float32)
    max_b = jnp.array([side[-1]], dtype=jnp.float32)

    wl_um = jnp.asarray(np.asarray(cfg_json["wavelengths_nm"], dtype=np.float32) * 1e-3, dtype=jnp.float32)
    spectrum = fx.Spectrum.from_array(wl_um)
    nb = int(spectrum.size)
    n_meta, dx = cfg_json["meta_size_px"], cfg_json["meta_dx_um"]
    n_sens, dsx = cfg_json["sensor_size_px"], cfg_json["sensor_dx_um"]
    z = cfg_json["distance_um"]
    optical_grid = fx.Grid.from_extent(nx=n_meta, ny=n_meta, dx_um=dx, dy_um=dx)
    sensor_grid = fx.Grid.from_extent(nx=n_sens, ny=n_sens, dx_um=dsx, dy_um=dsx)
    meta = fx.MetaAtomInterpolationLayer(
        library=library, raw_geometry_params=raw_optical, min_geometry_params=min_b, max_geometry_params=max_b
    )

    from fouriax.optics import propagation as fx_prop  # only to free its transfer-stack caches
    import warnings
    from jax.scipy import ndimage as jndimage

    output_grid = "input" if args.readout == "coarse" else "propagation"
    prop_info: dict = {}

    def planned_grid(grid):
        """Propagation grid for all bands at once (fouriax planner, shortest wavelength)."""
        return fx.recommend_nyquist_grid(
            grid, spectrum, args.nyquist_factor, args.min_padding_factor,
            samples_per_cell=args.samples_per_cell, input_sampling=args.mask_scheme,
        )

    def propagate_intensity(field: "fx.Field") -> "fx.Intensity":
        """Propagate a field on a 0.7 um grid with the selected method, grid, mask scheme and readout."""
        grid = field.grid
        planned = planned_grid(grid)
        m = int(round(grid.dx_um / planned.dx_um))
        caught: list = []
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            recommended = fx.select_propagator_method(planned, spectrum, z)
        caught += w
        prop_info[f"{grid.nx}px"] = {
            "method": args.propagation_mode, "recommended_method": recommended,
            "planned_grid": [planned.nx, planned.ny], "planned_dx_um": planned.dx_um, "samples_per_cell": m,
            "z_crit_um": fx.critical_distance_um(planned, spectrum),
            "mask_scheme": args.mask_scheme, "readout": args.readout,
        }
        data = np.asarray(field.data)
        chunk = args.band_chunk or nb
        wl_all = np.asarray(spectrum.wavelengths_um)
        pieces = []
        out_grid = None
        for s0 in range(0, nb, chunk):
            sp = fx.Spectrum.from_array(jnp.asarray(wl_all[s0:s0 + chunk]))
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                # the full-spectrum sample count for every chunk, so the chunk's longer
                # wavelengths do not coarsen the grid
                p = fx.plan_propagation(mode=args.propagation_mode, grid=grid, spectrum=sp, distance_um=z,
                                        samples_per_cell=m, min_padding_factor=args.min_padding_factor,
                                        input_sampling=args.mask_scheme, output_grid=output_grid)
                f_out = p.forward(fx.Field(data=jnp.asarray(data[s0:s0 + chunk]), grid=grid, spectrum=sp))
            caught += w
            out_grid = f_out.grid
            pieces.append(np.asarray(f_out.to_intensity().data))
            del p, f_out
            fx_prop._cached_transfer_stack.cache_clear()
            fx_prop._cached_rs_transfer_stack.cache_clear()
        prop_info[f"{grid.nx}px"]["warnings"] = sorted(
            {str(w.message).split("(")[0].strip() for w in caught})
        return fx.Intensity(data=jnp.asarray(np.concatenate(pieces)), grid=out_grid, spectrum=spectrum)

    def mask_power(field: "fx.Field") -> np.ndarray:
        """Power of the field as represented on the propagation grid, per band (um^2 units)."""
        grid = field.grid
        data = np.asarray(field.data)
        if args.mask_scheme == "cell":  # exact: each cell becomes a uniform block
            return float(grid.dx_um * grid.dy_um) * np.sum(np.abs(data) ** 2, axis=(-2, -1))
        # bilinear interpolation between cell centres onto the n*m fine samples of the extent
        planned = planned_grid(grid)
        m = int(round(grid.dx_um / planned.dx_um))
        fine = fx.Grid.from_extent(nx=grid.nx * m, ny=grid.ny * m, dx_um=planned.dx_um, dy_um=planned.dy_um)
        x_f, y_f = fine.spatial_grid()
        coords = [y_f / grid.dy_um + (grid.ny - 1) / 2.0, x_f / grid.dx_um + (grid.nx - 1) / 2.0]

        def resample(b):
            b = jnp.asarray(b)
            re = jndimage.map_coordinates(b.real, coords, order=1, mode="constant", cval=0.0)
            im = jndimage.map_coordinates(b.imag, coords, order=1, mode="constant", cval=0.0)
            return np.sum(np.abs(np.asarray(re + 1j * im)) ** 2)

        return float(planned.dx_um * planned.dy_um) * np.array([resample(b) for b in data])

    # ---- step 1: reproduce the isolated model ----
    det = fx.DetectorArray(detector_grid=sensor_grid, qe_curve=1.0, sum_wavelengths=False)
    field0 = meta.forward(fx.Field.plane_wave(grid=optical_grid, spectrum=spectrum))
    inten = propagate_intensity(field0)
    field_psf = np.asarray(inten.data, dtype=np.float32)
    d_iso = np.asarray(det.read(inten), dtype=np.float64)  # (94,4,4) unnormalised power
    # ---- step 2: embed in an opaque NxN super-pixel domain ----
    total_in = float(dx * dx) * np.sum(np.abs(np.asarray(field0.data)) ** 2, axis=(-2, -1))  # (94,) transmitted
    report["transmitted_power_fraction_mean"] = float(np.mean(total_in / (n_meta * dx) ** 2))
    kernels = {}
    frac = {}
    for N in args.domains:
        big = fx.Grid.from_extent(nx=N * n_meta, ny=N * n_meta, dx_um=dx, dy_um=dx)
        big_sens = fx.Grid.from_extent(nx=N * n_sens, ny=N * n_sens, dx_um=dsx, dy_um=dsx)
        c = (N // 2) * n_meta
        data = jnp.zeros((nb, N * n_meta, N * n_meta), dtype=field0.data.dtype)
        data = data.at[:, c:c + n_meta, c:c + n_meta].set(field0.data)
        f_big = fx.Field(data=data, grid=big, spectrum=spectrum)
        det_big = fx.DetectorArray(detector_grid=big_sens, qe_curve=1.0, sum_wavelengths=False)
        inten_big = propagate_intensity(f_big)
        if N == cfg_json.get("periodic_fold") and inten_big.grid.nx == N * n_meta:
            folded_field_psf = np.asarray(inten_big.data, dtype=np.float32).reshape(
                nb, N, n_meta, N, n_meta).sum(axis=(1, 3))
        r = np.asarray(det_big.read(inten_big), dtype=np.float64)
        k = r.reshape(nb, N, n_sens, N, n_sens).transpose(0, 1, 3, 2, 4)  # (94, N, N, 4, 4) patch (row, col)
        kernels[N] = k
        pp = k.sum(axis=(-2, -1)) / total_in[:, None, None]  # fraction of transmitted power per patch
        frac[N] = pp
        m = N // 2
        own = pp[:, m, m]
        ring1 = pp[:, m - 1:m + 2, m - 1:m + 2].sum(axis=(1, 2)) - own
        ring2 = (pp[:, m - 2:m + 3, m - 2:m + 3].sum(axis=(1, 2)) - own - ring1) if N >= 5 else np.full(nb, np.nan)
        inside = pp.sum(axis=(1, 2))
        own_vs_iso = np.max(np.abs(k[:, m, m] - d_iso)) / np.max(d_iso)
        report[f"domain_{N}"] = {
            "own_patch_vs_isolated_max_rel_diff": float(own_vs_iso),
            "own": _stats(own), "ring1_total": _stats(ring1), "ring2_total": _stats(ring2),
            "all_patches_in_domain": _stats(inside),
            "ring1_over_own": _stats(ring1 / own),
            "nearest4_each_over_own": _stats(np.stack([pp[:, m - 1, m], pp[:, m + 1, m], pp[:, m, m - 1], pp[:, m, m + 1]], 1).mean(1) / own),
            "diag4_each_over_own": _stats(np.stack([pp[:, m - 1, m - 1], pp[:, m - 1, m + 1], pp[:, m + 1, m - 1], pp[:, m + 1, m + 1]], 1).mean(1) / own),
        }
        print(f"domain {N}x{N}: {time.time() - t0:.0f}s", json.dumps(report[f"domain_{N}"]), flush=True)
    # ---- step 1 (cont.): reproduce the trained forward model ----
    # Trained model: isolated super-pixel (paper), or periodic incoherent tiling
    # with an F x F fold (``--periodic-fold`` of spectra_e2e.py).
    fold = cfg_json.get("periodic_fold")
    if fold:
        d_train = kernels[fold].sum(axis=(1, 2))
        field_psf = folded_field_psf if args.readout == "coarse" else res["optimized_field_psf"]
    else:
        d_train = d_iso
    report["trained_forward_model"] = "isolated" if not fold else f"periodic_incoherent_fold_{fold}"
    report["propagation"] = prop_info
    import re, subprocess
    vendored = Path(fx.__file__).resolve().parents[2] / "VENDORED.md"
    match = re.search(r"fouriax `([^`]+)` \(commit `([0-9a-f]{7})", vendored.read_text()) if vendored.exists() else None
    if match:
        report["fouriax"] = f"{match.group(1)} ({match.group(2)})"
    else:
        from importlib.metadata import PackageNotFoundError, version
        try:
            report["fouriax"] = f"v{version('fouriax')}"
        except PackageNotFoundError:
            report["fouriax"] = "unknown"
    # fouriax >= 0.2: full first RS kernel with (1 + i/(k r)), sampled at zero displacement
    report["fouriax_rs_kernel"] = "near_field_fixed"
    report["fouriax_rs_kernel_centering"] = "zero_displacement"
    report["code_commit"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                          capture_output=True, text=True).stdout.strip()
    report["mask_power_over_incident_band"] = (mask_power(field0) / (n_meta * dx) ** 2).tolist()
    if cfg_json.get("operator_normalization") != "incident_power_v1":
        raise ValueError(f"{args.run_dir}: expected an incident_power_v1 run, got "
                         f"{cfg_json.get('operator_normalization')!r}")
    # one factor for all bands: fraction of the incident power times the common gain
    calib = np.full(nb, cfg_json["sensor_gain"] / cfg_json["incident_power_um2"])
    report["operator_normalization"] = cfg_json.get("operator_normalization")
    a_train = d_train * calib[:, None, None]

    def relerr(a, b):
        return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))

    repro = {
        "field_psf_max_rel_err": relerr(field_psf, res["optimized_field_psf"]),
        "sensor_psf_max_rel_err": relerr(a_train, res["optimized_sensor_psf"]),
        "side_lengths_max_abs_err_um": None,
    }
    try:
        sl = np.asarray(meta.bounded_geometry_params())
        if sl.size:
            sl_um = sl.reshape(res["optimized_side_lengths_um"].shape)
            repro["side_lengths_max_abs_err_um"] = float(np.max(np.abs(sl_um - res["optimized_side_lengths_um"])))
    except Exception as e:  # noqa: BLE001
        repro["side_lengths_note"] = repr(e)

    # decoder, as built in training
    cfg = exp.SpectraE2EConfig(**{k: cfg_json[k] for k in exp.SpectraE2EConfig.__dataclass_fields__ if k in cfg_json})
    decoder = exp.build_decoder(cfg, nb)
    apply = jax.jit(lambda m: decoder.apply(decoder_params, m))

    def decode(mono):  # mono (B,4,4)
        return np.asarray(apply(jnp.asarray(mono, dtype=jnp.float32)))

    prev_mono = np.einsum("pb,bij->pij", res["preview_target"], a_train)
    repro["preview_measurement_max_rel_err"] = relerr(prev_mono, res["preview_measurement"])
    repro["preview_recon_max_abs_err"] = float(np.max(np.abs(decode(prev_mono) - res["preview_reconstruction"])))
    report["reproduction"] = repro
    print("reproduction", json.dumps(repro, indent=1), flush=True)

    np.savez_compressed(out / "crosstalk_fractions.npz", wavelengths_nm=np.asarray(cfg_json["wavelengths_nm"]),
                        transmitted_power=total_in, d_iso=d_iso, calib=calib,
                        **{f"patch_fraction_{N}": frac[N] for N in frac},
                        **{f"patch_power_{N}": kernels[N] for N in kernels})

    # ---- step 3: tiled scene, decoder on the centre patch ----
    Nk = max(args.domains)
    k = kernels[Nk]
    mk = Nk // 2
    T = min(5, Nk)  # tile T x T super-pixels around the centre (ring 2 included)
    h = T // 2
    # contribution of the super-pixel at offset (dy,dx) to the centre patch = kernel at patch (-dy,-dx)
    contrib = np.stack([[k[:, mk - dy, mk - dxx] for dxx in range(-h, h + 1)] for dy in range(-h, h + 1)])  # (T,T,94,4,4)
    contrib = contrib * calib[None, None, :, None, None]
    mask3 = np.zeros((T, T), bool)
    mask3[h - 1:h + 2, h - 1:h + 2] = True

    if cfg_json.get("split") != "holdout_rows":
        raise ValueError(f"{args.run_dir}: expected a scan-line hold-out run, got split "
                         f"{cfg_json.get('split')!r}")
    spectra = exp.load_spectra(cfg)[0].astype(np.float64)
    W = exp.INDIAN_PINES_WIDTH
    cube = spectra.reshape(W, W, nb)
    # validation = every pixel in the held-out rows (as in training)
    train, val, train_idx, val_idx = exp.split_rows(spectra, cfg_json["holdout_rows"], cfg_json["guard_rows"])
    report["split"] = cfg_json["split"]
    vr, vc = np.divmod(val_idx, W)
    target = val.astype(np.float64)
    rng = np.random.default_rng(args.seed)

    def measure(scene, use):  # scene (B,T,T,94); use (T,T) mask of tiles included
        return np.einsum("btsl,tslij->bij", scene * use[None, :, :, None], contrib)

    def mse_cases(scene, use):
        mono = measure(scene, use)
        clean = float(np.mean((decode(mono) - target) ** 2))
        noisy = []
        for i in range(args.noise_draws):
            key = jax.random.PRNGKey(1000 + i)
            scale = cfg.noise_level * np.mean(np.abs(mono), axis=(-2, -1), keepdims=True)
            noise = np.asarray(jax.random.normal(key, mono.shape)) * scale
            noisy.append(float(np.mean((decode(mono + noise) - target) ** 2)))
        own = measure(scene, _centre(T))
        sig_c = np.sum(own**2)
        sig_n = np.sum((mono - own) ** 2)
        return {"mse_noise_free": clean, "mse_noisy_mean": float(np.mean(noisy)), "mse_noisy_std": float(np.std(noisy)),
                "neighbour_to_own_signal_energy": float(sig_n / sig_c)}

    B = target.shape[0]
    # Full-validation MSE of the trained model under its own training-time validation noise:
    # keys as in spectra_e2e.run_experiment (PRNGKey(seed) -> split 4 -> k_val_noise ->
    # split per validation sample), noise = noise_level * mean|mono| * N(0, 1) per sample.
    _, _, _, k_val = jax.random.split(jax.random.PRNGKey(cfg.seed), 4)
    val_keys = jax.random.split(k_val, B)
    mono_v = np.einsum("pb,bij->pij", target, a_train)
    scale_v = cfg.noise_level * np.mean(np.abs(mono_v), axis=(-2, -1), keepdims=True)
    noise_v = np.asarray(jax.vmap(lambda k: jax.random.normal(k, mono_v.shape[1:], dtype=jnp.float32))(val_keys))
    err_v = np.mean((decode(mono_v + scale_v * noise_v) - target) ** 2, axis=1)
    batch_means = [float(np.mean(err_v[i:i + cfg.batch_size])) for i in range(0, B, cfg.batch_size)]
    report["full_validation_mse"] = {
        "per_pixel_mean_training_val_noise": float(np.mean(err_v)),
        "batch_mean_of_means_training_val_noise": float(np.mean(batch_means)),
        "noise_free": float(np.mean((decode(mono_v) - target) ** 2)),
        "saved_best_val_loss": float(res["best_val_loss"]),
        "n_validation": int(B),
        "note": "batch_mean_of_means reproduces spectra_e2e's validation_fn (mean of per-batch means)",
    }
    print("full_validation_mse", json.dumps(report["full_validation_mse"]), flush=True)
    if args.noise_sweep:
        report["noise_sweep"] = noise_sweep(args, cfg, res, a_train, mono_v, target, train, decode, out)
        print("noise_sweep", json.dumps(report["noise_sweep"]["levels"]), flush=True)
    cases = {}
    cases["reference_predict_train_mean"] = {
        "mse_noise_free": float(np.mean((train.astype(np.float64).mean(0)[None] - target) ** 2))
    }
    centre_only = _centre(T)
    same = np.repeat(np.repeat(target[:, None, None, :], T, 1), T, 2)
    cases["own_only_dark_neighbours"] = mse_cases(same, centre_only)
    cases["uniform_3x3"] = mse_cases(same, mask3)
    cases["uniform_5x5"] = mse_cases(same, np.ones((T, T), bool))
    rand3, rand5 = [], []
    for d in range(args.draws):
        scene = val[rng.integers(0, B, size=(B, T, T))].astype(np.float64)
        scene[:, h, h] = target
        rand3.append(mse_cases(scene, mask3))
        rand5.append(mse_cases(scene, np.ones((T, T), bool)))
    cases["random_val_3x3"] = _agg(rand3)
    cases["random_val_5x5"] = _agg(rand5)
    # real image neighbours (reflect at the image border)
    pad = np.pad(cube, ((h, h), (h, h), (0, 0)), mode="reflect")
    img = np.stack([pad[vr + dy, vc + dxx] for dy in range(T) for dxx in range(T)], 1).reshape(B, T, T, nb)
    assert np.allclose(img[:, h, h], target)
    cases["image_neighbours_3x3"] = mse_cases(img, mask3)
    cases["image_neighbours_5x5"] = mse_cases(img, np.ones((T, T), bool))
    report["decoder_cases"] = cases
    if args.table_levels:
        report["table_b"] = table_b(args, cfg, exp, measure, decode, same, img, target, val_idx, contrib, T, out)
        print("table_b", json.dumps(report["table_b"], indent=1), flush=True)
    report["decoder_cases_note"] = (
        f"{B} validation spectra ({report['split']} split of the run); noise = noise_level*mean|mono| per sample, "
        f"{args.noise_draws} draws; {args.draws} random-neighbour draws; kernels from the {Nk}x{Nk} domain"
    )
    report["saved_best_val_loss"] = float(res["best_val_loss"])
    report["wall_time_s"] = time.time() - t0
    (out / "crosstalk_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(cases, indent=1))
    print(f"wall {report['wall_time_s']:.0f}s  saved {out}")


def table_b(args, cfg, exp, measure, decode, same, img, target, val_idx, contrib, T, out):
    """Validation MSE vs noise level for same-spectrum and real-image neighbours (T x T block).

    Real-neighbour pixels are split by the Indian Pines class map: *edge* if any of the 8
    nearest neighbours has a different label (background 0 counts as a class), else
    *interior*. One set of noise draws (keys 3000 + i) is shared by all rows; per-pixel
    errors are averaged over draws before averaging over pixels.
    """
    import jax

    W = 145
    labels = np.asarray(exp.load_indian_pines_labels(
        args.data_dir / "indian_pines" / "Indian_pines_gt.mat")).reshape(W, W)
    lab_pad = np.pad(labels, 1, mode="reflect")
    r, c = np.divmod(np.asarray(val_idx), W)
    neigh = np.stack([lab_pad[r + 1 + dy, c + 1 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                      if (dy, dx) != (0, 0)], 1)
    edge = np.any(neigh != labels[r, c][:, None], axis=1)
    full = np.ones((T, T), bool)
    monos = {"same_spectrum": measure(same, full), "image_neighbours": measure(img, full)}
    # crosstalk-weighted neighbour difference, for checking the label split against the spectra
    h = T // 2
    w = contrib.sum(axis=(-2, -1)).mean(axis=-1)  # (T, T) band-mean power onto the centre patch
    w[h, h] = 0.0
    dev = np.einsum("ts,btsl->bl", w, img - img[:, h:h + 1, h:h + 1]) / np.sum(w)
    neighbour_dev = np.linalg.norm(dev, axis=1) / np.linalg.norm(target, axis=1)
    rows = {}
    per_pixel_train: dict = {}
    per_pixel_all: dict = {}
    for level in args.table_levels:
        for name, mono in monos.items():
            scale = level * np.mean(np.abs(mono), axis=(-2, -1), keepdims=True)
            err = np.zeros(target.shape[0])
            for i in range(args.noise_draws):
                noise = np.asarray(jax.random.normal(jax.random.PRNGKey(3000 + i), mono.shape))
                err += np.mean((decode(mono + scale * noise) - target) ** 2, axis=1)
            err /= args.noise_draws
            rows.setdefault(name, {})[f"{level:g}"] = float(err.mean())
            if name == "image_neighbours":
                rows.setdefault("image_interior", {})[f"{level:g}"] = float(err[~edge].mean())
                rows.setdefault("image_edge", {})[f"{level:g}"] = float(err[edge].mean())
                rows.setdefault("image_edge_p95", {})[f"{level:g}"] = float(np.percentile(err[edge], 95))
                rows.setdefault("image_interior_p95", {})[f"{level:g}"] = float(np.percentile(err[~edge], 95))
            per_pixel_all[(name, level)] = err
            if abs(level - cfg.noise_level) < 1e-12:
                per_pixel_train[name] = err
    from scipy.stats import spearmanr
    e_img, e_same = per_pixel_train["image_neighbours"], per_pixel_train["same_spectrum"]
    rho = spearmanr(neighbour_dev, e_img).correlation
    # spectral edges: pixels whose (crosstalk-weighted) neighbours differ most from them
    spectral = {}
    for top in (10, 5, 1):
        m = neighbour_dev >= np.percentile(neighbour_dev, 100 - top)
        spectral[f"top{top}pct"] = {
            "n": int(m.sum()), "min_neighbour_dev": float(neighbour_dev[m].min()),
            "mse_image_neighbours": float(e_img[m].mean()), "mse_same_spectrum": float(e_same[m].mean()),
            "label_edge_share": float(edge[m].mean()),
        }
    # Table rows for spectral edges at every level: top 5% of pixels by neighbour difference
    top5 = neighbour_dev >= np.percentile(neighbour_dev, 95)
    for level in args.table_levels:
        key = f"{level:g}"
        e_i, e_s = per_pixel_all[("image_neighbours", level)], per_pixel_all[("same_spectrum", level)]
        rows.setdefault("spectral_edge_top5_image", {})[key] = float(e_i[top5].mean())
        rows.setdefault("spectral_edge_top5_same_spectrum", {})[key] = float(e_s[top5].mean())
        rows.setdefault("spectral_rest95_image", {})[key] = float(e_i[~top5].mean())
        rows.setdefault("spectral_rest95_same_spectrum", {})[key] = float(e_s[~top5].mean())
    np.savez_compressed(out / "table_b_per_pixel.npz", top5_spectral_edge=top5, val_idx=np.asarray(val_idx), edge=edge,
                        labels=labels[r, c], neighbour_dev=neighbour_dev,
                        err_image_train_noise=e_img, err_same_train_noise=e_same)
    return {
        "mse": rows,
        "n_validation": int(target.shape[0]),
        "n_edge": int(edge.sum()), "n_interior": int((~edge).sum()),
        "edge_share": float(edge.mean()),
        "neighbourhood": f"{T}x{T} super-pixels",
        "noise_draws": int(args.noise_draws),
        "neighbour_dev_median_edge": float(np.median(neighbour_dev[edge])),
        "neighbour_dev_median_interior": float(np.median(neighbour_dev[~edge])),
        "spearman_neighbour_dev_vs_err_at_train_noise": float(rho),
        "spectral_edges_at_train_noise": spectral,
        "neighbour_dev_definition": "|| sum_d w_d (s_d - s_0) || / sum_d w_d / ||s_0||, w_d = band-mean power "
                                    "that the super-pixel at offset d puts on the centre patch",
        "edge_definition": "any of the 8 nearest neighbours has a different ground-truth label (0 = background counts)",
    }


def noise_sweep(args, cfg, res, a_train, mono, target, train, decode, out):
    """Trained decoder vs evaluation noise level, plus decoder-free optical measures.

    Noise convention as in training: per sample, sigma = level * mean_i |y_i| over the
    16 noise-free detector values. MSE is the per-pixel mean over the validation set.
    """
    import jax

    a = a_train.reshape(a_train.shape[0], -1).T  # (16, 94)
    u = np.asarray(res["pca_basis"], dtype=np.float64)
    lam = np.asarray(res["pca_explained_variance"], dtype=np.float64)
    s_raw = np.linalg.svd(a, compute_uv=False)
    s_w = np.linalg.svd(a @ u @ np.diag(np.sqrt(lam)), compute_uv=False)
    mean_abs = np.mean(np.abs(mono), axis=(-2, -1))  # per sample
    y = mono.reshape(mono.shape[0], -1)
    # how much the readings vary across the validation spectra, relative to their mean
    rel_std_per_pixel = np.std(y, axis=0) / np.mean(np.abs(y), axis=0)
    rel_total = np.sqrt(np.mean(np.var(y, axis=0))) / np.mean(np.abs(y))
    prior_only = float(np.mean((train.astype(np.float64).mean(0)[None] - target) ** 2))
    rows = []
    for level in args.noise_sweep:
        scale = level * mean_abs[:, None, None]
        mses = []
        for i in range(args.noise_draws if level > 0 else 1):
            noise = np.asarray(jax.random.normal(jax.random.PRNGKey(2000 + i), mono.shape))
            mses.append(float(np.mean((decode(mono + scale * noise) - target) ** 2)))
        sigma = float(level * np.mean(mean_abs))
        rows.append({
            "level": level, "sigma_mean": sigma,
            "mse_mean": float(np.mean(mses)), "mse_std": float(np.std(mses)),
            "n_sv_above_noise": int(np.sum(s_raw > sigma)),
            "n_weighted_sv_above_noise": int(np.sum(s_w > sigma)),
            "variation_snr": float(rel_total / level) if level > 0 else None,
        })
    result = {
        "levels": rows,
        "trained_noise_level": float(cfg.noise_level),
        "prior_only_mse": prior_only,
        "singular_values": s_raw.tolist(),
        "weighted_singular_values": s_w.tolist(),
        "weighted_sv_cross_noise_level": (s_w / np.mean(mean_abs)).tolist(),
        "mean_abs_y": float(np.mean(mean_abs)),
        "relative_std_per_pixel": {"mean": float(rel_std_per_pixel.mean()),
                                   "min": float(rel_std_per_pixel.min()),
                                   "max": float(rel_std_per_pixel.max())},
        "relative_std_total": float(rel_total),
        "note": "decoder trained at trained_noise_level only; other levels are mismatched",
    }
    _plot_noise_sweep(result, out / "noise_sweep.png")
    return result


def _plot_noise_sweep(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in result["levels"] if r["level"] > 0]
    lv = np.array([r["level"] for r in rows])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    a1.errorbar(lv, [r["mse_mean"] for r in rows], yerr=[r["mse_std"] for r in rows], fmt="o-", ms=3)
    zero = [r for r in result["levels"] if r["level"] == 0]
    if zero:
        a1.axhline(zero[0]["mse_mean"], color="C2", ls="--", lw=1, label="noise-free")
    a1.axhline(result["prior_only_mse"], color="k", ls=":", lw=1, label="prior only (train mean)")
    a1.axvline(result["trained_noise_level"], color="0.6", lw=1, label="training noise level")
    a1.set_xscale("log"); a1.set_yscale("log")
    a1.set_xlabel("noise level (fraction of mean |y_i|)"); a1.set_ylabel("validation MSE")
    a1.legend(fontsize=7); a1.grid(alpha=0.3, which="both")
    a2.step(lv, [r["n_weighted_sv_above_noise"] for r in rows], where="mid", label="variance-weighted")
    a2.step(lv, [r["n_sv_above_noise"] for r in rows], where="mid", label="raw A")
    a2.set_xscale("log"); a2.set_xlabel("noise level"); a2.set_ylabel("singular values above noise")
    a2.axvline(result["trained_noise_level"], color="0.6", lw=1)
    a2.legend(fontsize=7); a2.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def _centre(T):
    m = np.zeros((T, T), bool)
    m[T // 2, T // 2] = True
    return m


def _stats(x):
    x = np.asarray(x, dtype=np.float64)
    if np.all(np.isnan(x)):
        return None
    return {"mean": float(np.mean(x)), "min": float(np.min(x)), "max": float(np.max(x))}


def _agg(rows):
    keys = rows[0].keys()
    return {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows]))} for k in keys}


if __name__ == "__main__":
    main()
