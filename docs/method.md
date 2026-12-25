# Method

How a request becomes a detection score and a parameter forecast, step by step. Each section says what is computed, the
equation where there is one, and its source, then links the page that holds the detail. The code path of one run is in
[architecture.md](architecture.md), section "Data flow of one Run". Citations are author and year; their DOIs are in
[glossary.md](glossary.md), section "References". Where this repository records no source for a method, the section
says so.

## The request

A request is a dict of model settings ([settings.md](settings.md)). `run_params.canonical_params` fills every default,
refuses an unknown key, a value out of range or a conflict, and sets a setting the chosen modes do not use to a neutral
value. A refusal costs no solve. The canonical dict is the cache key of the spectrum.

The composition is two numbers: metallicity Z (`met_x_solar`) and C/O (`co_ratio`). `model_defs.elemental_abundances`
scales the metals of a 10x solar base set (`model_defs.CFG_ABUNDANCES`, from the solar values of Lodders 2020) and sets
carbon from C/O at the scaled oxygen:

$$\mathrm{O/H} = \mathrm{O/H}_{10\times} \frac{Z}{10}, \qquad \mathrm{C/H} = (\mathrm{C/O})\,\mathrm{O/H}$$

N and S scale like O. The C/O range is `model_defs.co_bounds`. Detail: [forward_model.md](forward_model.md), section
"The stages".

## The chemistry column

The column is the abundance of every species on a pressure grid. One of two engines computes it.

**VULCAN (the default).** Photochemical kinetics with vertical mixing, solved to steady state by vulcan3, the JAX port
of VULCAN (Tsai et al. 2017, 2021), through vulcan-forward. The temperature profile is a shipped or uploaded table, or
the Guillot (2010) profile. Kzz is one of `model_defs.KZZ_MODES`. The catalogue radius and gravity are moved to the
chemistry's anchor level by a fixed-point iteration (`chem_build.assemble_chem`). It stops when a pass moves g by at
most `model_defs.ANCHOR_TOL`, and a run still moving after `model_defs.ANCHOR_MAX_PASSES` passes is refused.

**PICASO.** PICASO's radiative-convective climate (Mukherjee et al. 2023) supplies T(P), or the run's Guillot or
tabulated profile does. photochem (Wogan et al. 2025) solves the equilibrium chemistry in every layer at the requested
element ratios. An optional quench holds the abundances at one constant Kzz, with Zahnle & Marley (2014) timescales.
The climate uses PICASO's own correlated-k tables and the spectrum uses ExoMolOP, so the coupling is one-way. Detail:
[picaso_engine.md](picaso_engine.md).

### Certificates

A column is used only after it passes every gate. The same gates run on every column a Jacobian row solves. A failure
raises and names the failing value.

- Convergence (`certify.check_converged`): the solver's steady-state test, recomputed at exit. The record names the
  branch, the change per step and the controlling `species@z` cell. A stall raises `certify.NotCertified`. Only that
  failure may re-solve with photolysis refreshed every step (`certify.certified_solve`).
- Element budget (`certify.check_elements`): the layer-median X/H of the solved column must lie within
  `certify.ELEMENT_TOL` of the requested composition. A PICASO column passes `picaso_engine.certify` instead, which
  also checks the climate solve.
- Unmodeled absorbers (`certify.check_unmodeled`): a species with no k-table whose mixing ratio over the photosphere
  exceeds `certify.UNMODELED_VMR_REFUSE` is refused before any spectrum. Above `certify.UNMODELED_VMR_WARN` the run
  warns. The photosphere is `certify.PHOTOSPHERE_BAR` in a transit, and the flux-weighted tau = 2/3 range in an
  eclipse (`spectrum.emission_photosphere_bar`).
- Temperature window (`certify.check_t_window`): the profile must stay inside `model_defs.T_WINDOW`.

These gates are the tool's own acceptance tests. No published source is recorded for them. Detail:
[forward_model.md](forward_model.md), section "The stages".

## Radiative transfer

The column is interpolated in log pressure onto the RT grid. The RT is ExoJAX (Kawahara et al. 2022, 2025), run by
vulcan-forward. Opacity is correlated-k over the published ExoMolOP k-tables (Chubb et al. 2021). It is the only
opacity path, and a species with no table is not offered (`model_defs.NO_EXOMOLOP_TABLE`). Collision-induced
absorption, Rayleigh scattering in transmission, and an optional power-law cloud deck are added. The k-table mixing
across species and the emission solver are described, with their sources, in vulcan-forward's own method page
(sections "Opacity" and "Emission solver"). This repository records no source for them.

**Transmission.** The transit depth is

$$d(\lambda) = \left(\frac{R_p(\lambda)}{R_\star}\right)^2$$

The chord integral uses Simpson's rule or the trapezoid rule (`rt_integration`). A removed-molecule spectrum sets one
molecule's mixing ratio to zero in the RT only, with T and the mean molecular weight held. It is the nested model the
detection score compares against. A GUI gray deck is given as the pressure it blocks down to.
`planets.gray_cloud_log_kappa` maps it to an opacity by the slant optical depth (Heng & Kitzmann 2017).

**Eclipse.** The eclipse depth is

$$d_\mathrm{ec}(\nu) = \frac{F_p(\nu)}{F_\star(\nu)} \left(\frac{R_p}{R_\star}\right)^2$$

$F_p$ is the planet's emergent surface flux from the engine's `eclipse_flux_tau`. It carries each wavelength's own
tau = 2/3 radius relative to the single anchor radius of `emission_radius` (Fortney et al. 2019). $F_\star$ is the
PHOENIX surface flux averaged over each band (`stellar.phoenix_surface_flux`). The default profile is Guillot. The
column bottom must be opaque: a spectrum with more than `certify.EMIS_THIN_FLUX_FRAC` of its flux from wavelengths
where the bottom is thin is refused (`certify.check_emission_thin`). Detail: [forward_model.md](forward_model.md),
section `stellar`.

## Noise

Pandeia (Pontoppidan et al. 2016) runs in its own process. Per instrument mode it returns the extracted stellar count
rate and its one-integration noise per native pixel, the native resolving power and the saturation counts. The star
is a PHOENIX spectrum normalized to its 2MASS Ks magnitude. The group count is the largest one whose measured
saturation fraction stays under `sat_limit`, or the count the user sets for the mode. Band edges come from published sources; for NIRSpec, Birkmann et al.
(2022).

The transit is a box. The depth variance of pixel $i$ is (`noise.pixel_depth_variance`)

$$\mathrm{Var}(d)_i = \left(\frac{\sigma_{1,i}}{F_i}\right)^2 \left(\frac{1}{n_\mathrm{in}} + \frac{1}{n_\mathrm{out}}\right) \frac{1}{N}$$

with $n_\mathrm{in}$ and $n_\mathrm{out}$ the integrations in and out of transit and $N$ the number of transits.
Ingress, egress, limb darkening and time-correlated systematics are left out. Detail:
[noise_and_binning.md](noise_and_binning.md), sections `noise` and `pandeia_worker`.

## The measurement operator

One operator per mode (`binning.build_operator`) bins the noise, the model, the removed-molecule model and every
Jacobian row. So the model point is the expectation of the statistic whose variance is quoted. Bins are log-spaced at
the chosen resolving power (`noise.make_bins`). The weights $w_i$ are the extracted count rates:

$$d_b = \frac{\sum_i w_i d_i}{\sum_i w_i}, \qquad \mathrm{Var}_b = \frac{\sum_i w_i^2\, \mathrm{Var}(d)_i}{\left(\sum_i w_i\right)^2}$$

A pixel's model value is the exact average of the piecewise-linear model over the pixel's wavelength cell, not a point
sample. Before that, the model is blurred by a Gaussian line-spread function at resolving power R_refdata / width,
where the width is fitted per mode to a Pandeia impulse (`instruments.lsf_r`, `binning.smooth_to_native_r`). On the
high-resolution gratings the blur does nothing. Fully saturated pixels are left out.

The noise floor is a hard minimum on each final bin, the PandExo convention (Batalha et al. 2017):

$$\sigma_b = \max\left(\sqrt{\mathrm{Var}_b},\ \sigma_\mathrm{floor}\right)$$

It is never added in quadrature and never averaged down by transits. `noise.depth_error_bins` takes the floor as a
required argument. The suggested floor of each mode is informed by Greene et al. (2016). No published source is
recorded for the count-space weights or the Gaussian response. Detail: [noise_and_binning.md](noise_and_binning.md),
sections `binning` and `instruments`.

## Detection score

`sigma_detect` is a conditional matched-template S/N. It is the chi-square distance between the full spectrum and the
spectrum without the target molecule, at the given atmosphere, with the calibration nuisances profiled out
(`detect.detection_significance`):

$$\Delta\chi^2 = s^T W s - b^T A^{-1} b, \qquad s_b = d_\mathrm{full} - d_{\mathrm{without}\,X}, \quad W = \mathrm{diag}(1/\sigma_b^2), \quad b = U W s, \quad A = U W U^T$$

The rows of $U$ are a constant depth offset and one offset per extra detector segment. The score is
$\sqrt{\Delta\chi^2}$. It is not a retrieval detection significance, because the atmosphere is held fixed. When
Jacobian rows exist, `sigma_detect_proj` also profiles out the T-P, `lnR0` and cloud directions the run built. With
more transits the random variance falls as $1/N$ and the floor does not, so the score reaches a ceiling
(`detect.transits_to_target`). No published source is recorded for this score. Detail:
[forecast_statistics.md](forecast_statistics.md), section `detect`.

A second score, `sigma_detect_limited`, keeps the radius and the offsets near their expected values (`detect.limited_score`).
With Gaussian prior widths $p_k$ on those rows,

$$A \rightarrow A + \mathrm{diag}(1/p_k^2)$$

and the free score is its limit for wide priors. The widths are settings: `radius_prior_pct` and `offset_prior_ppm`.

## Fisher forecast

### Jacobians

The forecast needs the derivative of the spectrum with respect to each free parameter (`fisher_params`).
`jacobian.build_jacobian` builds one row per parameter around the certified baseline, by one of two methods.

- Finite differences, the default. The stencil is central at $\pm h, \pm 2h$, with $h$ from `model_defs.FD_STEPS`.
  Near a composition bound it is one-sided toward lower values (`model_defs.fd_stencil`). Each stencil point is a
  fresh certified solve. The estimates at $h$ and $2h$ must agree within `jacobian.FD_CONSISTENCY_TOL`, and combine by
  Richardson extrapolation, $J = (4 J_h - J_{2h})/3$.
- Forward-mode differentiation, VULCAN with photolysis only. One warm-started tangent per row through the engine's
  `converged_y_jvp`, certified like a column.

Cloud-deck rows and `lnR0` are RT-only. `lnR0` is a radius change at fixed planet mass. No published source is
recorded for the stencil or its gate. Detail: [forward_model.md](forward_model.md), section `jacobian`.

### Inversion

For one mode, with binned Jacobian $J$ and per-bin $\sigma_b$,

$$F_{ij} = \sum_b \frac{J_{ib} J_{jb}}{\sigma_b^2}$$

$F$ is augmented with nuisances: a shared `lnR0` and one depth offset per detector segment, segment 0 included. Modes
combine by summing their Fisher matrices (`fisher.combined_forecast`). The marginalized width of parameter $i$ is
$\sqrt{(F^{-1})_{ii}}$, computed rank-aware (`fisher._marg_sigmas`). $F$ is whitened to unit diagonal, an
eigendirection below `fisher.REL_EIG_TOL` of the largest is null, and a parameter loaded on a null direction reads
unconstrained. The widths are local Cramér-Rao bounds under the quoted noise: best cases, not posterior widths
(Vallisneri 2008). No published source is recorded for the whitened rank test.

A run may give each free parameter a prior range of full width $W_i$ (off by default). It enters as a Gaussian of the
uniform distribution's variance,

$$F_{ii} \rightarrow F_{ii} + \frac{12}{W_i^2}$$

(`fisher.uniform_prior_sigma`), inverted without a null-direction cutoff (`fisher._invert_with_priors`). The widths are
then those of a Gaussian approximation to the posterior, not Cramér-Rao bounds. Detail:
[forecast_statistics.md](forecast_statistics.md), section `fisher`.

### The C/O curve

C/O enters as `dlnCO`, a step in ln(C/O). Its forecast curve is a Gaussian density per d ln(C/O) on a log C/O axis,
with no 1/(C/O) Jacobian (`posteriors.ln_gaussian_curve`). Its width is quoted in dex of log10(C/O)
(`fisher.format_co_width`), the convention of Batalha & Line (2017). Metallicity and Kzz widths are quoted in dex too.
Detail: [forecast_statistics.md](forecast_statistics.md), section `posteriors`.
