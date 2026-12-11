# Architecture

This page maps the modules of `jwst_tool` and follows one run through them. The method of each stage is on the pages
named in the tables. This page does not repeat it.

## Processes

The chemistry, the RT and the ETC run in worker processes, never in the Streamlit process. Binning, scoring and the
forecast run in the Streamlit process.

| Process | Started by | Runs | Talks through |
|---|---|---|---|
| GUI | `cli.main` (`python -m streamlit run app.py`) | `app` and the `gui_*` modules | session state |
| Forward worker | `gui_run` (`python forward.py params.json`) | `forward.run_model`: chemistry, radiative transfer (RT), Jacobian | `[fwd] PROG <frac> <label>` lines on stdout; one npz in `model_cache` |
| Pandeia worker | `noise._run_worker` | `pandeia_worker.py`, in the interpreter `JWST_TOOL_PANDEIA_PYTHON` | one job JSON in, one result JSON out; the host kills it after `noise.PANDEIA_WALL_CAP_S` (3600 s) |
| PICASO worker | `picaso_engine.solve` | `picaso_worker.py`, in the interpreter `JWST_TOOL_PICASO_PYTHON` | one job JSON in, one npz out; wall cap `picaso_engine.WALL_CAP_S` (4 h) |

The two worker scripts import nothing from the rest of the tool. Each runs in its own environment. The host
(`noise`, `picaso_engine`) builds the request, caches the result and certifies it.

`runlimit` caps the heavy launches of one instance. One Run holds one slot from its first heavy launch to its end.
`runlimit.MAX_CONCURRENT` is 3. A fully cached Run holds none. When every slot is busy, `gui_run` declines the
launch and does not queue it.

## Data flow of one Run

1. **Request.** The sidebar steps return the records in `gui_inputs` (`Target`, `Atmosphere`, `Goal`, `Observation`,
   `Solver`). `gui_run.build_request` turns them into a parameter dict, validates it with
   `run_params.canonical_params`, and builds the goal and observation records. The staleness signature `run_sig` is
   the goal and observation records minus `show_noise`, `seed` and `combos`.
2. **Forward model.** `model_cache.load_result` reads the spectrum entry. On a miss `gui_run` writes the canonical
   parameters to a JSON file and starts the forward worker. The stages are in
   [forward_model.md](forward_model.md), section "The stages". `forward.run_model` runs them in this order:
   `canonical_params`; assembly (`chem_build.assemble_chem` or `picaso_engine.assemble`); chemistry build;
   temperature-window check; `spectrum.build_rt_setup`; the baseline column (chem cache, else a certified cold solve);
   the unmodeled-absorber gate; the rate-range advisory; the transmission or eclipse spectra; `jacobian.build_jacobian`
   when `fisher_params` is not empty; one atomic npz write.
3. **Noise.** `noise.missing_modes` and `noise.run_modes` read one cached JSON per selected mode. All misses go to one
   Pandeia worker batch. The worker returns per-pixel flux, one-integration noise, saturation counts and the native
   resolving power ([noise_and_binning.md](noise_and_binning.md), section `pandeia_worker`).
4. **Evaluation.** `gui_run._evaluate_modes` calls `detect.evaluate_mode` once per mode. It blurs the model to the
   mode's response, builds one measurement operator (`binning.build_operator`), bins model, removed-molecule model
   and Jacobian rows through it, takes the noise from `noise.depth_error_bins`, and scores the mode
   ([forecast_statistics.md](forecast_statistics.md), section `detect`). A mode that cannot support the measurement
   raises `detect.ModeUnusable` and is reported, not ranked. Any other failure in one mode is reported and the other
   modes still run.
5. **Forecast.** `fisher.combined_forecast` and `posteriors` turn the binned Jacobians and sigmas into the
   constraint table and curves. `posteriors.mock_realization` draws the optional mock points. The draw is
   display-only and enters no score, cache or CSV.
6. **Page.** `gui_results`, `gui_forecast`, `gui_summary` and `gui_sources` draw the result from the stored run. Every
   figure comes from `plotting` or `summary_figure` under `plotting.render_lock`
   ([gui_and_sharing.md](gui_and_sharing.md)).

The API path is steps 1 to 4 without the GUI: `canonical_params`, `run_model`, `noise.run_modes`,
`detect.evaluate_mode`, then `fisher` and `posteriors`. See [api.md](api.md).

## Module map

### Entry and shared

| Module | Job |
|---|---|
| `cli` | The `jwst-tool` console script: GUI launch with preflight checks, and the `data`, `fetch` and `archive-refresh` subcommands. |
| `app` | The Streamlit script. See [gui_and_sharing.md](gui_and_sharing.md), section `app`. |
| `tool_types` | Type aliases for signatures (`Log`, `KeyFn`, `AnyArray`, `Slot`). |

### Request, settings and registry

| Module | Job |
|---|---|
| `run_params` | `canonical_params`: fills defaults, refuses bad requests, zeroes inert settings, rounds. |
| `param_checks` | The refusals `canonical_params` runs, in order. |
| `model_defs` | What the model offers: networks, molecules, ranges, defaults, FD steps, cache version. |
| `planets` | The planet registry, custom-planet ranges, UV spectra, default `Tirr` and `Tint`. See [forward_model.md](forward_model.md), section `planets`. |
| `tp_tables` | Shipped and uploaded T-P/Kzz tables: parse, validate, content-address. |
| `instruments` | The instrument-mode registry, data and cache paths, the response widths, advisories. |
| `engine_config` | The tool's view of the `vulcan-forward` engine: shared constants, base RT band, lazy data paths. |
| `model_cache` | Cache keys and reads of the forward model's npz files. |

### Forward model (heavy path)

| Module | Job |
|---|---|
| `forward` | `run_model`, the worker `main`, the progress protocol. |
| `chem_build` | VULCAN chemistry assembly, gravity anchor, RT profile keys, network selection. |
| `picaso_engine` | PICASO host side: requests, cache, certificate, VULCAN-shaped column. See [picaso_engine.md](picaso_engine.md). |
| `picaso_worker` | PICASO physics, in the PICASO environment. |
| `certify` | The gates a column or spectrum passes: convergence, elements, unmodeled absorbers, emission bottom, T window. |
| `spectrum` | `RtSetup`, `ColumnSpectrum`, `transmission_spectra`, `emission_spectra`. |
| `jacobian` | `Baseline`, `Rows`, `build_jacobian`: FD, AD and RT-only rows. |
| `stellar` | PHOENIX surface flux per RT band, for eclipse depths. |
| `adjoint_diag` | Reverse-mode sensitivities. API only. |

### Noise and statistics

| Module | Job |
|---|---|
| `noise` | Host side of the Pandeia worker, floor, bins, transit-depth error. |
| `pandeia_worker` | The ETC calls, in the Pandeia environment. |
| `binning` | The one measurement operator and the response blur. |
| `detect` | `evaluate_mode`, the conditional template S/N, transits to target. |
| `fisher` | Rank-aware Fisher forecast, display units, transits to target. |
| `posteriors` | Forecast curves, mode combinations, mock draw and recovery. |

### GUI and sharing

| Module | Job |
|---|---|
| `gui_inputs` | The records each sidebar step returns. |
| `gui_sidebar`, `gui_atmosphere` | The sidebar steps. |
| `gui_run` | Request building, the Run button, worker launches, mode evaluation. |
| `gui_results`, `gui_forecast`, `gui_summary`, `gui_sources` | The result page. |
| `gui_common` | Widget keys (`K`), figure export, axis widgets, CSV. |
| `plotting`, `summary_figure` | Figure builders. |
| `share_config` | The configuration download and its restore. |
| `runlimit` | The run-slot limiter and the optional refusal alert. |
| `proc` | Worker lifetime guard and the user-facing sentence of a failed worker. |

### Data and provenance

| Module | Job |
|---|---|
| `datacheck` | Detects every external dataset; the report behind `jwst-tool data`. |
| `fetch` | Downloads missing data (`jwst-tool fetch`). |
| `archive` | The shipped NASA Exoplanet Archive snapshot for the custom-planet form. |
| `provenance` | Code and data identity written into configurations and exports. |

Package data shipped with the code: `science.mplstyle`, `exoplanet_archive_pscomppars.csv` and `stellar_flux/*.txt`.

## Caches

All generated files sit under `instruments.OUTPUT_DIR`. Writers use `instruments.atomic_write`, so a reader never sees
a partial file. A file that does not read back is renamed to `<name>.corrupt-<time>` and counts as a miss.

| Cache | Path | Key | Busted by |
|---|---|---|---|
| Spectrum | `model_cache/<params_key>.npz` | `model_cache.params_key`: SHA-1 (16 hex characters) of the canonical parameters | `model_defs._VERSION`, which is a canonical key |
| Chemistry column (VULCAN only) | `model_cache/chem-<chem_key>.npz` | `model_cache.chem_key`: the canonical parameters without `model_cache.CHEM_IRRELEVANT_PARAMS` | the same version |
| Uploaded T-P table | `uploads/<sha1>.txt` | content hash of the table | not applicable |
| Noise | `noise_cache/<job_key>.json` | `noise.job_key` of the single-mode job: star, mode configuration, saturation limit, backend identity | `noise.WORKER_VERSION` |
| PICASO column | `picaso_cache/<request_key>.npz` | `picaso_engine.request_key` | `picaso_engine.WORKER_VERSION` and the stack versions |
| Adjoint | `adjoint_cache/` | `adjoint_diag.adjoint_key` | `adjoint_diag._ADJ_VERSION` |

`JWST_TOOL_DATA_REVISION`, when set, joins the canonical parameters as `data_revision`. Data changed under a fixed
file name must change it. Other files in `OUTPUT_DIR`: `datacheck_report.json` (the data report, reused for
`datacheck.REPORT_CACHE_MAX_AGE_S`, 3600 s), `refusals.log` and `alert_last_sent`. The run slots and the PICASO locks sit in
the system temporary directory (`runlimit.SLOT_DIR`, `picaso_engine.LOCK_DIR`).

## Import order and state

- The chemistry engine must load before JAX and ExoJAX. `forward.run_model` and `chem_build.assemble_chem` import
  JAX only after the assembler has run. `chem_build._select_network` names the network to `vulcan_forward.vulcan_chem`
  before vulcan3 loads, because vulcan3 freezes its network at its first import.
- Light modules import no JAX or engine: `model_cache`, `tp_tables`, `planets`, `model_defs`, `posteriors`, the
  cache API of `adjoint_diag`. `stellar` is never imported by the GUI.
- `instruments` resolves paths at import and raises when no data root can be found. `engine_config` resolves the
  engine's data paths on first access.
- Streamlit sessions run in threads of one process. `plotting.render_lock` serializes figure work, and widget keys
  come from `gui_common.K`, which namespaces them under the session's reset nonce.
