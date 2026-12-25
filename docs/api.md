# API

The Python entry points of `jwst_tool`, in the order of a run. The package declares one export list, `forward.__all__`.
This page lists the functions a script calls to run the model and score its result. Names that start with `_` are
internal. The method behind each function is on the page named in its section. Settings, units and ranges of the
request are on [settings.md](settings.md). Module roles are on [architecture.md](architecture.md).

Rules that hold for every function below:

- A bad input raises `ValueError` (or `RuntimeError` for a failed run or a missing install). The message names the
  value and the remedy. No input is clipped, dropped or defaulted silently.
- A result dict from the heavy path carries arrays. Shapes are written `[n_bins]`.
- Engine data paths resolve on access, so the package imports on a machine without engine data. `instruments`
  resolves the data and output roots at import. It raises when it finds no checkout and no `JWST_TOOL_DATA_DIR` or
  `JWST_TOOL_OUTPUT_DIR`.

## Run a forward model

Method: [forward_model.md](forward_model.md).

| Function | Arguments | Returns |
|---|---|---|
| `run_params.canonical_params(params)` | `params`: request dict ([settings.md](settings.md)) | The canonical dict: every default filled, values rounded, inert settings zeroed, `version` added. It maps to itself. Raises on an unknown key, a value out of range, or a conflict. |
| `run_params.tint_caveat(cp)` | `cp`: canonical dict | The caveat sentence of a run that read `Tint` without the request stating it, else `None`. |
| `forward.run_model(params, log=print)` | `params`: request dict. `log`: callable that takes one line. | `Path` of the written npz. Every gate raises before the file is written. |
| `model_cache.params_key(params)` | request dict | 16-character hash of the canonical dict. |
| `model_cache.cache_path(params)` | request dict | Path of the spectrum entry. |
| `model_cache.chem_key(params)`, `chem_cache_path(params)` | request dict | Key and path of the chemistry-column entry (VULCAN only). |
| `model_cache.load_result(params)` | request dict | Dict of arrays, or `None` on a miss. The key list is in the function's docstring. |
| `model_cache.load_cached_npz(p)` | `Path` | Dict of arrays, or `None`. An unreadable file is moved aside. |

`forward.__all__` also exports `EXTRA_MOLECULES`, `EXTRA_MOLECULES_DEFAULT`, `MOLECULES`, `MODEL_CACHE` and `_VERSION`.
`forward` is also the worker: `python -m jwst_tool.forward params.json`.

Related lookups:

| Function | Returns |
|---|---|
| `model_defs.elemental_abundances(met_x_solar, co_ratio)` | `dict` O/H, C/H, N/H, S/H (number ratios to H). |
| `model_defs.co_bounds(network, use_photo)` | `(min, max)` C/O, inclusive. |
| `model_defs.active_molecules(cp)` | The RT molecule list of a canonical dict. |
| `model_defs.chem_p_span_dyn(cp)` | `(top, bottom)` of the chemistry grid, dyn cm^-2. |
| `model_defs.fd_stencil(name, value, co_max, met_max=None)` | `(step multiples, step)` a composition row solves at. |
| `planets.PLANETS`, `planets.SFLUX_CHOICES`, `planets.CUSTOM_FIELD_RANGES` | Registry, UV-spectrum menu, custom-field ranges. |
| `planets.default_tint(planet)`, `planets.default_tirr(planet, system=None, science_mode="transmission")` | Default `Tint` and `Tirr`, K. |
| `planets.system_teq(star_teff, rstar_rsun, orbit_au)` | Equilibrium temperature, K (zero albedo, full redistribution). |
| `planets.check_tirr(tirr_k, derived)` | Raises when `Tirr` is outside its range. |
| `planets.gray_cloud_log_kappa(p_top_bar, gs_cgs, rp_rjup, t_eq_k)` | log10 cloud opacity (cm^2 g^-1) whose slant optical depth reaches 1 at `p_top_bar`. |
| `tp_tables.read_tp_table(path, span=None, extends_top=False)` | `dict(P_dyn, T, Kzz or None)`; raises on a table that does not cover the run. |

## Noise

Method: [noise_and_binning.md](noise_and_binning.md).

| Function | Arguments | Returns |
|---|---|---|
| `noise.run_modes(star, mode_keys, sat_limit=0.80, progress=None, launch=True, ngroups=None)` | `star`: `dict(teff K, log_g, metallicity dex, ks_mag)`. `mode_keys`: keys of `instruments.MODES`. `ngroups`: groups per integration by mode key, for a ramp set by the user. | `{mode_key: worker result, "__provenance__": ...}`. One worker batch for every miss. `None` when `launch=False` and a mode is not cached. |
| `noise.missing_modes(star, mode_keys, sat_limit=0.80)` | as above | The modes with no readable cache entry. |
| `noise.noise_job(star, mode_keys, sat_limit=0.80)`, `noise.job_key(job)` | as above | The worker job dict, and its hash. |
| `noise.run_pandeia(job, progress=None)` | a whole job | The worker result, cached per whole job. |
| `noise.backend_fingerprint()` | none | The Pandeia backend identity that joins every noise key. |
| `noise.make_bins(wl_lo, wl_hi, R)` | edges in um, resolving power | Log-spaced bin edges `[n_bins + 1]`, um. |
| `noise.resolve_floor(wl_um, floor_spec)` | bin wavelengths `[n_bins]` um; `floor_spec`: `None`, a constant in ppm, or rows `[n, 2]` of (um, ppm) | The floor `[n_bins]` as fractional depth. |
| `noise.n_transits_int(n_transits)` | count | The same count as an `int`, or a raise. |
| `noise.pixel_depth_variance(mode_result, t_in_s, t_out_s, n_transits)` | one mode result; times in s | Depth variance per pixel `[n_pix]`. |
| `noise.depth_error_bins(mode_result, edges, t_in_s, t_out_s, n_transits, floor_spec, op=None, noise_inflation=1.0)` | `floor_spec` has no default | `dict(wl_center, sigma, n_pix, var_phot, floor, n_transits)`; `sigma` and `floor` are fractional depth. |

The mode registry is `instruments.MODES`. Helpers: `instruments.config_label(mode_key)`,
`instruments.lsf_r(key, wl, r_native)`, `instruments.ngroup_advisory`, `instruments.sat_limit_advisory(mode_key,
sat_limit)` and `instruments.nircam_data_excess_gb(mode_key, ngroup, exposure_hours)`.

## Binning and detection

Method: [forecast_statistics.md](forecast_statistics.md) and [noise_and_binning.md](noise_and_binning.md), section
`binning`.

| Function | Arguments | Returns |
|---|---|---|
| `binning.build_operator(wl_pix, w_pix, edges, wl_lo=-inf, wl_hi=inf, valid=None)` | pixel wavelengths um `[n_pix]`, count rates e-/s `[n_pix]`, bin edges um `[n_bins + 1]` | The operator dict (`keep`, `wl_center`, `n_pix`, `pix_idx`, `pix_w`, `cell_lo`, `cell_hi`, `pix_bin`). |
| `binning.bin_model(op, wl_model, y_model)` | model wavelengths um (ascending), model values | Binned values `[n_keep]`. Linear in `y_model`. |
| `binning.bin_values(op, v_pix)`, `binning.bin_variance(op, var_pix)` | per-pixel values | Count-weighted mean and variance per kept bin. |
| `binning.smooth_to_native_r(wl_model, y, wl_r, r_curve, band_lo, band_hi, weight=None)` | grids in um, resolving power table | The blurred copy of `y`. |
| `detect.evaluate_mode(mode_key, mode_result, model, target_mol, R_bin, t_in_s, t_out_s, n_transits, floor_spec, noise_inflation=1.0, radius_prior_pct=3.0, offset_prior_ppm=1000.0)` | `model`: `model_cache.load_result` output; `target_mol` may be `None` | One dict per mode: binned `depth`, `depth_wo`, `sigma`, `floor`, `var_phot`, `jac_bins`, `seg`, `sigma_detect`, `sigma_detect_proj`, `sigma_detect_limited`, `warnings`, `saturated`. Raises `detect.ModeUnusable` when the data cannot support the measurement. |
| `detect.detection_significance(signal, sigma, nuisance=None, marginalize_offset=True)` | `[n_bins]` fractional depth | Profiled sqrt of the chi-square gain. |
| `detect.detection_metric(r)`, `detect.metric_label(r)` | an `evaluate_mode` result | The reportable score with a flag that says if physical rows were projected, and its label. |
| `detect.detection_score(result, sigma=None, *, projected=False)` | result | The score under one explicit metric. |
| `detect.limited_score(result, radius_prior_pct, offset_prior_ppm)` | result, prior widths in percent of the radius and in ppm | The score with Gaussian priors on the radius and the offsets. |
| `detect.sigma_at_transits(result, n_transits)` | result, count | Per-bin sigma re-scaled to `n_transits`. |
| `detect.transits_to_target(result, target_sig, *, projected=False)` | result, sigma level | `dict(n, reachable, sig_inf)`. The scan stops at `detect.N_TRANSITS_CAP`. |

## Fisher forecast and mock draw

Method: [forecast_statistics.md](forecast_statistics.md), sections `fisher` and `posteriors`.

| Function | Arguments | Returns |
|---|---|---|
| `fisher.mode_forecast(result, free_names, diag=None, conditional=None, prior_sigma=None)` | one `evaluate_mode` result with Jacobians; rows `[free..., lnR0]` | `{name: marginalized sigma}` in internal units: ln for `lnZ`, `dlnCO` and `lnKzz`, the parameter's own unit for the rest. `inf` on a null direction. `prior_sigma`, here and below: `{name: sigma}` of a Gaussian prior in the same units, or `None` for no priors. |
| `fisher.combined_forecast(results, free_names, diag=None, conditional=None, prior_sigma=None)` | list of results | As above, modes fitted jointly with a shared `lnR0` and one offset per detector segment. |
| `fisher.transits_to_target(result, free_names, gp, target_display, co_eval=None, prior_sigma=None)` | `target_display` in display units | `dict(n, reachable, sig_inf)`. |
| `fisher.uniform_prior_sigma(widths)` | full width of each prior range, in `fisher.PRIOR_UNITS` | The `prior_sigma` of those uniform ranges: width over sqrt(12), internal units. |
| `fisher.display_sigma(name, sigma, co_eval=None)` | internal sigma | Display-unit sigma. `dlnCO` needs `co_eval`. |
| `fisher.format_pm(center, width)`, `fisher.format_co_width(center, sigma_ln)` | | Plain-text strings. |
| `fisher.param_axis(name)` | | Axis label with unit. |
| `posteriors.marginalized_posteriors(results, free_names, centers, params=None, co_eval=None, prior_sigma=None)` | `centers`: display units | `dict(kind, label, n_modes, co_eval, sigma_marginalized, sigma_conditional, params)`. |
| `posteriors.combo_forecast(name, mode_keys, results_by_mode, free_names, co_eval=None, prior_sigma=None)` | | The forecast of one named combination. Saturated modes are excluded and listed. |
| `posteriors.gaussian_curve(center, sigma)`, `posteriors.ln_gaussian_curve(center, sigma_ln, bounds=None)` | | `dict(theta, pdf)`. |
| `posteriors.mock_realization(results, seed)` | `seed`: integer, 0 or more | `dict(kind, label, seed, modes, seed_scheme, numpy_version)`; the draw per mode is N(0, sigma) at the mode's own sigma. |
| `posteriors.mock_recovery(results, free_names, realization, co_eval=None, prior_sigma=None)` | | The linearized parameter shift for one draw. |
| `posteriors.param_center(name, cpj)` | canonical dict | The input value in display units, or `None`. |

## Other entry points

| Function | Returns |
|---|---|
| `adjoint_diag.run_adjoint(params, species, log=print)` | `Path` of the adjoint npz. VULCAN only. Refused for condensation. See [forward_model.md](forward_model.md), section `adjoint_diag`. |
| `adjoint_diag.load_result(params, species)`, `adjoint_key(params, species)`, `cache_path(params, species)` | The light cache API (no JAX): the cached npz dict or `None`, its key, its path. |
| `stellar.phoenix_surface_flux(nu_edges, teff, logg, feh, log=print)` | Stellar surface flux per band, erg s^-1 cm^-2 per cm^-1. `nu_edges` in cm^-1. |
| `share_config.build_share(canon, goal, observation, tp_table_path=None, floor_table=None, cloud_top_bar=None)` | The configuration dict (format `share_config.SHARE_FORMAT`). |
| `share_config.widget_state(cfg, key)` | The widget session-state mapping of a configuration, or a raise. Nothing is applied partly. |
| `provenance.snapshot(random_seed=None)` | Path-free code and data identity. |
| `datacheck.full_report(base_mols=None, extra_mols=None, deep=False)`, `format_report(report)`, `required_ok(report)` | The data report behind `jwst-tool data`. |
| `plotting` builders, `summary_figure.compose_summary_figure` | Figures. See [gui_and_sharing.md](gui_and_sharing.md). |

## Example

```python
from jwst_tool import detect, fisher, model_cache, noise
from jwst_tool.forward import run_model

params = {"planet": "wasp39b", "wo_mols": ["SO2"], "fisher_params": ["lnZ", "dlnCO"]}
run_model(params)                                  # solve and cache (minutes)
model = model_cache.load_result(params)
star = {"teff": 5485.0, "log_g": 4.5, "metallicity": 0.0, "ks_mag": 10.20}
etc = noise.run_modes(star, ["nirspec_g395h"])
r = detect.evaluate_mode(
    "nirspec_g395h", etc["nirspec_g395h"], model, "SO2",
    R_bin=100, t_in_s=2.8 * 3600, t_out_s=2.8 * 3600, n_transits=1, floor_spec=15.0,
)
print(r["sigma_detect"])
free = r["jac_names"][:-1]                         # rows are in sorted order, lnR0 last
print(fisher.mode_forecast(r, free))
```

The WASP-39 b star values are the registry's (`planets.PLANETS["wasp39b"]`). The floor of 15 ppm is the suggested
value of `instruments.MODES["nirspec_g395h"]`. `canonical_params` sorts `fisher_params`, so the Jacobian rows follow
that order. Read the names from `jac_names`, as above. This example was written from the code and was not run.
