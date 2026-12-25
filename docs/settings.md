# Settings

Every user setting, where it is set, its unit, and what the code accepts. A value outside its range is refused with
the value and the remedy. It is never clipped. A key the code does not know is refused by name.

Where a setting is set:

- **Environment**: a process environment variable.
- **Model parameter**: a key of the request dict. `run_params.canonical_params` validates it, and the GUI sidebar
  builds the same dict (`gui_run._model_params`).
- **Goal and observation**: arguments of the `detect`, `noise` and `fisher` functions, and the `goal` and
  `observation` blocks of a saved configuration ([gui_and_sharing.md](gui_and_sharing.md), section `share_config`).
- **Command line**: arguments of `jwst-tool`.

Ranges that a sidebar widget also offers have one definition in `model_defs`, `planets` or
`share_config.WIDGET_RANGES`. The API and the GUI therefore refuse the same values.

## Environment

| Name | Meaning | Default | Read by |
|---|---|---|---|
| `JWST_TOOL_DATA_DIR` | Input data root: the `cdbs/` tree and the default Pandeia and PICASO data folders. | `data/` of an editable checkout. A site-packages install has no default and raises. | `instruments` |
| `JWST_TOOL_OUTPUT_DIR` | Root of the generated caches ([architecture.md](architecture.md), section "Caches"). | `output/` of an editable checkout. A site-packages install raises. | `instruments` |
| `JWST_TOOL_PANDEIA_PYTHON` | Interpreter of the Pandeia environment. | None. A noise run raises without it. `jwst-tool` warns at start. | `instruments`, `noise` |
| `JWST_TOOL_PANDEIA_REFDATA` | Pandeia reference data. | `<data dir>/pandeia_data-2026.7-jwst` | `instruments` |
| `JWST_TOOL_PANDEIA_PSF_DIR` | Pandeia PSF library. | `<data dir>/pandeia_psfs-2026.7-jwst` | `instruments` |
| `JWST_TOOL_PICASO_PYTHON` | Interpreter of the PICASO environment. | None. A PICASO run stops with an error. | `instruments`, `picaso_engine` |
| `JWST_TOOL_PICASO_REFDATA` | PICASO reference data. | `<data dir>/picaso_refdata-4.1` | `instruments` |
| `JWST_TOOL_DATA_REVISION` | Free text that identifies the science data. Joins the cache key as `data_revision`. Change it when data change under a fixed file name. | Unset. A blank value counts as unset. | `run_params`, `picaso_engine` |
| `VULCAN_FORWARD_DATA` | Data root of the `vulcan-forward` engine: k-tables and collision-induced absorption (CIA). | None. Access without it raises. | the engine, through `engine_config` |
| `ALERT_SMTP_USER`, `ALERT_SMTP_PASS`, `ALERT_TO` | Mail account and recipient for the alert on a refused visitor. All three must be set. Mail goes out at most once per hour. | Unset: no mail. | `runlimit` |
| `TMPDIR` | Where the run slots and PICASO locks live. Must support `flock`. | System default. | `runlimit`, `picaso_engine` |
| `JWST_TOOL_RUN_SLOW` | Set to `1` to run the slow tests. | Unset. | tests |

`SPACE_ID` is set by the hosting service. The tool only reads it: it scales the progress-bar time prior by 2.5 and
changes the wording of missing-data messages. `PYSYN_CDBS` is set by the tool from the data root. Do not set it.

## Command line

| Command | Arguments | Meaning |
|---|---|---|
| `jwst-tool` | Any other argument goes to `streamlit run`. | Run the preflight checks and start the GUI. |
| `jwst-tool data` | `--deep` | Print the data report. `--deep` also probes the Pandeia and PICASO environments for versions. Exit 0 when every required item is present, 1 when not, 2 for an unknown argument. |
| `jwst-tool fetch` | `--picaso` | Download missing data. `--picaso` adds the PICASO reference data and climate tables. |
| `jwst-tool archive-refresh` | `--dest PATH` | Write a fresh archive snapshot to `PATH` (default: the shipped snapshot). Exit 0, 1 on failure, 2 for an unknown argument. |
| `python -m jwst_tool.forward` | `params.json` | Run the forward worker. |
| `python -m jwst_tool.adjoint_diag` | `params.json SPECIES` | Run one adjoint analysis. |

## Model parameters

Defaults are the ones `canonical_params` fills. Pressures are in bar, temperatures in K, Kzz in cm^2 s^-1. A setting
that the chosen modes do not use is set to a neutral value in the canonical payload ("inert"), so one physics has one
cache key. Under PICASO the VULCAN-only settings are refused unless they hold the value a PICASO payload carries.

### System

| Key | Meaning | Unit | Allowed | Default |
|---|---|---|---|---|
| `planet` | Registry key (`planets.PLANETS`) or `custom`. | | `wasp39b`, `hd189733b`, `hd209458b`, `wasp107b`, `custom` | `wasp39b` |
| `science_mode` | Observable. | | `transmission`, `emission` | `transmission` |
| `rp_rjup` | Planet radius at `p_ref_bar`. | R_jup | 0.1 to 2.5 | registry |
| `gs_cgs` | Surface gravity at `p_ref_bar`. | cm s^-2 | 100 to 10000 | registry |
| `rstar_rsun` | Stellar radius. | R_sun | 0.2 to 3.0 | registry |
| `orbit_au` | Semi-major axis. | au | 0.005 to 1.0 | registry |
| `star_teff` | Stellar effective temperature. | K | 3000 to 7000 | registry |
| `star_logg` | Stellar surface gravity. | log10 cm s^-2 | 3.5 to 5.5 | registry |
| `star_feh` | Stellar [Fe/H]. | dex | -2.0 to 0.5 | registry (0.0) |
| `sflux` | Stellar UV spectrum file, one of `planets.SFLUX_CHOICES`. | | file names of that table | registry |

A custom planet must state `run_params.CUSTOM_REQUIRED_KEYS`: the eight keys above plus `tp_mode` and `Tint`. Under
PICASO `sflux` may be left out. Nothing is taken from another planet. The star keys are checked in emission, under the
PICASO climate, and for a custom planet in every mode. In transmission the canonical payload stores them as 0.

### Chemistry engine, network and composition

| Key | Meaning | Unit | Allowed | Default |
|---|---|---|---|---|
| `chem_provider` | Chemistry engine. | | `vulcan`, `picaso` | `vulcan` |
| `network` | Kinetics network. Empty under PICASO. | | `sncho2025`, `sncho`, `ncho` | `sncho2025` |
| `met_x_solar` | Metallicity. | x solar | 0.1 to 100 (VULCAN), 0.1 to 10 (PICASO) | 10 |
| `co_ratio` | Carbon-to-oxygen number ratio. | | 0.1 up to 0.99 (`sncho`, photolysis on) or 10 (everything else) | 0.55 |
| `use_photo` | Photolysis on. Off under PICASO. | | bool | True (VULCAN) |
| `sl_angle_deg` | Photolysis zenith angle. | deg | 0 to 89 | 83 transmission, 58 emission |
| `f_diurnal` | Diurnal photolysis factor. | | 0.1 to 1.0 | 1.0 |
| `use_moldiff` | Molecular diffusion. | | bool | True (VULCAN) |
| `use_vm_mol` | Upwind advection of the molecular-diffusion flux. Needs `use_moldiff`. | | bool | False |
| `use_condense` | Sulfur condensation. Detection only. Needs `sncho`, photolysis on, `use_moldiff`, and no Fisher rows. | | bool | False |
| `nz` | Layers in each of the chemistry and RT grids. | count | integer, 60 to 150 | 100 |
| `yconv_cri` | Steady-state tolerance of the tight branch. | | 1e-4 to 1e-2 | 1e-2 |
| `yconv_min` | Tolerance of the loose branch. Not below `yconv_cri`. | | 1e-4 to 0.1 | 0.1 |

`co_ratio` bounds come from `model_defs.co_bounds(network, use_photo)`. Photolysis, `sl_angle_deg` and `f_diurnal` are
inert when photolysis is off.

### Structure

| Key | Meaning | Unit | Allowed | Default |
|---|---|---|---|---|
| `tp_mode` | Temperature-pressure profile. | | `guillot`, `file`, `picaso_climate` (PICASO only) | `picaso_climate` under PICASO. `guillot` in emission. Else `file` where the planet's shipped table is verified as default (`tp_tables.shipped_tp_table_is_default`), else `guillot`. |
| `tp_file` | Table source in `file` mode. | | `shipped`, `upload` | `shipped` |
| `tp_file_path` | Path of the uploaded table. `tp_file_sha1` can stand in for an archived upload. | | file with columns `Pressure` (dyn cm^-2), `Temp` (K), optional `Kzz` (cm^2 s^-1; every row 1e6 to 1e12 when `kzz_mode` is `file`) | none |
| `Tirr` | Guillot irradiation temperature. Guillot mode only. | K | 800 to 2500 | sqrt(2) T_eq of the request's `star_teff`, `rstar_rsun` and `orbit_au`, on a 20 K grid; T_eq is 2^0.25 higher in emission |
| `Tint` | Interior temperature. Guillot and PICASO climate. | K | 40 to 700 | registry value, else 300 |
| `tint_from_default` | Records that `Tint` was not stated. A saved payload carries it. | | bool | derived |
| `log_kappa` | Guillot infrared opacity. Guillot mode only. | log10 cm^2 g^-1 | -4 to 0 | -2 |
| `log_gamma` | Guillot ratio of visible to infrared opacity. Guillot mode only. | log10 | -2 to 0.3 | -1 |
| `rfacv` | PICASO heat redistribution. Climate mode only. | | 0.05 to 1.0 | 0.5 transmission, 1.0 emission |
| `picaso_quench` | Quench the PICASO column at one constant Kzz. | | bool | False |
| `p_btm_bar` | Bottom of the chemistry and RT column. | bar | 1 to 300 (PICASO: at most 100) | 7.6 in `file` mode, else 10 |
| `rt_ptop_bar` | Model top. A table must reach it. | bar | 1e-9 to 1e-6 | 1e-7 |
| `p_ref_bar` | Pressure at which `rp_rjup` and `gs_cgs` apply. Must lie inside the RT grid. | bar | 1e-9 up to 276 (300 x 7 / 7.6) | 1e-3 |
| `kzz_mode` | Kzz profile. | | `const`, `Pfunc`, `JM16`, `file` (needs a `file` table with a `Kzz` column) | `file` (VULCAN, `file` profile whose table has `Kzz`), else `const` |
| `kzz_const` | Constant Kzz. | cm^2 s^-1 | 1e6 to 1e12 | 1e9 |
| `kzz_kmax` | `Pfunc` deep Kzz. | cm^2 s^-1 | 1e4 to 1e11 | 1e5 |
| `kzz_plev` | `Pfunc` transition pressure. | bar | 1e-5 to 1e2 | 0.1 |
| `kzz_kdeep` | `JM16` deep floor. | cm^2 s^-1 | 1e4 to 1e11 | 1e5 |
| `kzz_x` | Multiplier on the whole Kzz profile. | | 0.1 to 10 | 1 |

The 7 / 7.6 is `model_defs.ART_PBTM_FRACTION`. The RT column bottom is `p_btm_bar` times that fraction.
Only the active Kzz mode's numbers are kept. The others are stored as 0. The Guillot and climate temperatures must
stay inside the modelable window `model_defs.T_WINDOW`. A profile outside it is refused.

### Opacity and clouds

| Key | Meaning | Unit | Allowed | Default |
|---|---|---|---|---|
| `extra_mols` | Optional RT molecules on top of the always-on set. | | subset of `model_defs.EXTRA_MOLECULES` | none |
| `wo_mols` | Molecules for which a removed-molecule spectrum is computed. `None` means every RT molecule. | | subset of the RT set | `None` |
| `use_rayleigh` | Rayleigh scattering. Transmission only. | | bool | True |
| `rt_integration` | Chord integration. Transmission only. | | `simpson`, `trapezoid` | `simpson` |
| `cloud_on` | Power-law cloud deck. | | bool | False |
| `log_kappa_cloud` | Deck opacity at 3.5 um. Needs `cloud_on`. | log10 cm^2 g^-1 | -7 to 2 | -1 |
| `alpha_cloud` | Deck slope. Needs `cloud_on`. | | 0 to 4 | 0 |

The always-on set is `model_defs.MOLECULES` (H2O, CO2, CO, CH4, SO2, NH3). Under `ncho` the sulfur species are not in
it. A molecule with no k-table, a sulfur extra under `ncho`, and N2O under PICASO are refused.

### Fisher rows and Jacobian

| Key | Meaning | Allowed | Default |
|---|---|---|---|
| `fisher_params` | Free parameters whose Jacobian rows are built. | `lnZ`, `dlnCO`, `lnKzz` (not PICASO); `Tirr`, `Tint`, `log_kappa`, `log_gamma` in Guillot mode; `log_kappa_cloud`, `alpha_cloud` with `cloud_on` | empty |
| `jac_method` | Row method. `ad` is VULCAN only and needs photolysis for chemistry rows. | `fd`, `ad` | `fd` (the sidebar starts from `ad`) |

Finite-difference steps (`model_defs.FD_STEPS`) are fixed, not settings.

### Keys written by the tool

`version` (`model_defs._VERSION`), `data_revision` and `picaso_stack` are output keys. `canonical_params` accepts them
back so that a saved payload validates. `version` marks a payload as canonical.

### Refused keys

The removed line-by-line and Mie keys (`run_params._REMOVED_PARAM_KEYS`) and the removed settling, escape and
boundary-flux keys (`run_params._REMOVED_TRANSPORT_KEYS`) are refused by name.

## Goal and observation

These settings do not enter the model cache key. They are the arguments of `detect.evaluate_mode` and
`fisher.transits_to_target`, and the `goal` and `observation` blocks of a configuration file. "GUI range" is
`share_config.WIDGET_RANGES`. "API check" is what the function refuses.

### Goal

| Key | Meaning | Unit | GUI range | Default |
|---|---|---|---|---|
| `goal` | Science goal. | | `detect`, `constrain` | `detect` |
| `target_mol` | Molecule to detect. Must be in `wo_mols`. | | the run's RT set | SO2 (VULCAN) if offered, else H2O |
| `target_sig` | Significance to reach. Also the half-width level of the constraint table. | sigma | 1 to 10, step 0.5 | 3 |
| `goal_param` | Parameter to constrain. | | the free-parameter menu | first entry |
| `target_prec` | Uncertainty to reach, in display units. | dex, K, or absolute C/O | 5 to 500 K for `Tirr` and `Tint`, else 0.01 to 3 | per parameter, below |
| `marginalize` | Marginalize over the other free parameters. | | bool | True |
| `do_fisher` | Also compute constraints under a detect goal. | | bool | True |
| `fisher_params`, `jac_method` | As in the table above. | | | `lnZ`, `dlnCO` preselected |
| `prior_widths` | Full width of a prior range on every free parameter, by name; empty for no priors. | dex (`lnZ`, `dlnCO` in log10(C/O), `lnKzz`, opacities), K, none (`alpha_cloud`) | 10 to 3000 K for `Tirr` and `Tint`, else 0.1 to 20 | empty |

`target_prec` defaults: `lnZ` 0.10 dex, `dlnCO` 0.10, `lnKzz` 0.30 dex, `Tirr` and `Tint` 50 K, `log_kappa`,
`log_gamma` and `log_kappa_cloud` 0.30 dex, `alpha_cloud` 0.50.

When the prior ranges are switched on, each width starts at the widest range the tool accepts for that parameter
(`model_defs.PRIOR_WIDTH_DEFAULT`; one network or engine may accept less): `lnZ` 3 dex, `dlnCO` 2 dex, `lnKzz` 6 dex,
`Tirr` 1700 K, `Tint` 660 K, `log_kappa` 4 dex, `log_gamma` 2.3 dex, `log_kappa_cloud` 9 dex, `alpha_cloud` 4.

### Observation

| Key | Meaning | Unit | GUI range | API check | Default |
|---|---|---|---|---|---|
| `modes` | Instrument modes, keys of `instruments.MODES`. | | any subset | known key | `instruments.DEFAULT_MODES` |
| `n_transits` | Events per mode. | count | 1 to 10 | integer at least 1 (`noise.n_transits_int`) | 1 |
| `t14` | In-transit time per event. | h | 0.5 to 10 | greater than 0, and at least one integration cycle | registry |
| `t_base` | Out-of-event time per visit. | h | 0.5 to 20 | as `t14` | `t14` |
| `ks_mag` | 2MASS Ks magnitude (Vega system) of the star. | mag | 4 to 16 | | registry |
| `star_teff`, `star_logg`, `star_feh` | Star for the noise SED. | K, log10 cm s^-2, dex | as the system table | | registry |
| `sat_limit` | Fraction of Pandeia's per-mode saturation level a ramp may reach. | | 0.5 to 0.95 | the noise API refuses a value outside (0, 1] and a star with a non-finite value | 0.80 |
| `ngroups` | Groups per integration, set by the user, per mode. Unset: the longest ramp under `sat_limit`. | count | the mode's `ngroup_min` to `ngroup_max` | whole number in the same range (`noise.noise_job`) | unset |
| `radius_prior_pct` | Width of the radius prior of the limited score. | % of the radius | 0.1 to 20 | finite, above 0 | `model_defs.RADIUS_PRIOR_PCT_DEFAULT` (3) |
| `offset_prior_ppm` | Width of each segment's offset prior of the limited score. | ppm | 10 to 10000 | finite, above 0 | `model_defs.OFFSET_PRIOR_PPM_DEFAULT` (1000) |
| `r_bin` | Resolving power of the analysis bins. | | 25 to 500, step 25 | finite, above 0, at most the model's own R | 100 |
| `floor_mode` | Kind of minimum noise floor. | | `constant`, `none`, `file` | | `constant` |
| `floors` | Floor per mode (`constant`), or one table (`file`). | ppm | 0 to 200 | at least 0 (`noise.resolve_floor`) | `instruments.MODES[mode]["floor_ppm_suggested"]` |
| `floor_table` | Rows of wavelength (um) and floor (ppm), at least two, no repeated wavelength. | um, ppm | | `noise.resolve_floor` | none |
| `noise_infl` | Random-noise multiplier per mode. | | 1 to 3 | finite, above 0 | 1 |
| `noise_scale` | Global random-noise multiplier. It multiplies each per-mode value. | | 0.5 to 3 | finite, above 0 | 1 |
| `show_noise` | Draw the mock noise realization. Display only. | | bool | | True |
| `seed` | Seed of the mock draw. Display only. | | 0 to 9999 | at least 0 | 0 |
| `combos` | Named mode combinations. Display only. A name may not repeat a mode label or "All usable modes". | | | | none |

`show_noise`, `seed` and `combos` recompute nothing. They are left out of the staleness signature.
`floor_mode` has no default in the API: `noise.depth_error_bins` and `detect.evaluate_mode` take `floor_spec` as a
required argument (a constant in ppm, a table, or `None` for no floor).

Gray cloud deck (GUI only, transmission only): `cloud_top_bar`, the pressure the deck blocks down to, is entered as
log10(P / bar) from -6 to 1 (default -3). It maps to `log_kappa_cloud` through `planets.gray_cloud_log_kappa`.
A configuration file records it as `cloud_top_bar`.

## Fixed numbers

These are constants with a unit and a reason beside them in the code, not settings: `model_defs.T_WINDOW`,
`model_defs.FD_STEPS`, `model_defs.ANCHOR_TOL`, `model_defs.ANCHOR_MIN_PASSES`, `model_defs.ANCHOR_MAX_PASSES`,
`jacobian.FD_CONSISTENCY_TOL`, `certify.ELEMENT_TOL`, `certify.UNMODELED_VMR_WARN`, `certify.UNMODELED_VMR_REFUSE`,
`certify.PHOTOSPHERE_BAR`, `detect.N_TRANSITS_CAP`, `noise.PANDEIA_WALL_CAP_S`, `runlimit.MAX_CONCURRENT`.
