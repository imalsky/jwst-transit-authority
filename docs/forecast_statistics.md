# Detection scores and Fisher forecasts

## `detect`

Detection-significance math.

Bin the model per instrument THROUGH THE SAME count-space measurement operator as the noise, combine with the per-bin
depth uncertainty, and score the science goal.

Model, removed-molecule model, Jacobians, and noise all go through one
operator (binning.build_operator, flux-weighted). Fully saturated pixels are
excluded from the operator; partially saturated ones are kept (the worker's
native-grid census reports both). For modes whose final bins approach the
native resolving power (MIRI LRS, NIRSpec PRISM, SOSS) the model is first
blurred to the instrument's measured response, R(lambda) / instruments.LSF_WIDTH
(binning.smooth_to_native_r); a no-op for high-R gratings.

sigma_detect is a CONDITIONAL MATCHED-TEMPLATE S/N at the specified
atmospheric state: the nested-model chi-square distance between the full
spectrum and the spectrum with one molecule's opacity removed, with the
calibration nuisances profiled out --

$$\chi^2 = s^T W s - b^T A^{-1} b, \quad W = \mathrm{diag}(1/\sigma^2), \quad b = U W s, \quad A = U W U^T, \quad s_b = d_\mathrm{full} - d_{\mathrm{without}\,X}$$

The rows of U are one constant depth offset and one step per extra detector
segment (NRS1|NRS2 -- real G395H fits float such offsets). It is NOT a
retrieval detection significance: the atmosphere
is held at the specified state, and a retrieval that frees more parameters
under the same model and noise assumptions will usually report a lower
significance (a best-case comparison under those conditions, not a universal
bound). When a Fisher Jacobian is available, ``sigma_detect_proj``
additionally projects out whichever of the T-P, lnR0 and cloud derivative
directions the run actually built (`detect._NUISANCE_JAC`; still conditional) and
is the number to prefer for narrow margins -- any caption describing it must
name the rows that were present, which metric_label does.

The free offsets and radius cost a broad feature on a one-segment mode most of its score: a smooth SO2 band under
MIRI LRS looks much like an offset. ``sigma_detect_limited`` (`detect.limited_score`) is the same score with Gaussian
priors on lnR0 (`radius_prior_pct`, percent of the radius) and on each segment's offset (`offset_prior_ppm`). Each prior
is one extra zero datum of that width. T-P and cloud rows stay free. The radius width defaults to WASP-39 b's published
radius uncertainty (Mancini et al. 2018); the offset width is a round number with no published basis. The results page
shows both scores. The verdict, the ranking and the transits to a target use the free one.

Multi-transit extrapolation: the random variance scales as 1/N; the minimum
floor is a hard lower bound at every N, so with a floor in every bin the
score reaches a ceiling (``sig_inf`` in transits_to_target) instead of
growing as sqrt(N) without bound.

## `fisher`

Fisher-information parameter forecast from the spectrum Jacobian.

Given each mode's binned Jacobian J (n_par, n_bins) and per-bin depth sigma,

$$F_{ij} = \sum_b \frac{J_{ib} J_{jb}}{\sigma_b^2}$$

and the marginalized 1-sigma forecast on parameter i is sqrt((F^-1)_ii).

Nuisances, jointly fit and marginalized out of the report:
  * per mode: lnR0 (reference radius) + one constant depth OFFSET per detector
    SEGMENT (NRS1/NRS2 separately for the two-detector gratings -- a
    detector-to-detector step of tens of ppm is common in real fits and can
    otherwise masquerade as atmospheric structure).
  * combined: one SHARED lnR0 + one offset per SEGMENT across all modes.

A parameter with no spectral response or loaded on a numerically null
Fisher direction comes back inf ("unconstrained" in the GUI). A finite width
is always reported, however wide. The inversion is
ALWAYS rank-aware and unit-invariant: rank detection happens on the
Jacobi-whitened (unit-diagonal) Fisher matrix (see _whitened_eig).
np.linalg.inv returns misleading finite numbers on ill-conditioned matrices,
so it is never used. Forecast sigmas are local Cramer-Rao lower bounds under
the quoted noise model -- best cases, not posterior widths (Vallisneri 2008).

Priors are optional and off by default. With them, each free parameter gets a uniform range of full width W, which
enters as a Gaussian of the same standard deviation centred on the input model (`uniform_prior_sigma`), which adds
12 / W^2 to F_ii. lnR0 and the offsets stay free. The widths are then those of a Gaussian approximation to the
posterior, not Cramer-Rao bounds. `_invert_with_priors` marginalizes the nuisances first and inverts in units of the
prior, where no direction is null, so a parameter the data say nothing about returns its prior; the constraint table
adds a column of the prior alone to show it. Every surface of a run (table, curves, combinations, mock recovery,
verdict, transit scan) takes the same priors. A caveat on the page and in the CSV files names the ranges, and the figure
downloads say that priors are on. In the transit scan the priors stay fixed while the data grow with N.

## `posteriors`

Marginalized Fisher-Gaussian forecast densities + named mode combos.

Pure numpy, GUI-independent. Everything here is a LINEARIZED forecast read off
the same nuisance-augmented Fisher matrices as the constraint table
(``fisher.mode_forecast`` / ``fisher.combined_forecast``): each 1D curve is
the Gaussian N(theta_input, sigma_marg) with sigma_marg the marginalized
Cramer-Rao bound in the fitted coordinate. Curves are rendered in DISPLAY
units (the fisher-table convention:
dex for lnZ/lnKzz, K for temperatures; a parameter unknown to
``fisher.PARAM_UNITS`` is already in display units and reports unit "").
The dlnCO curve is the forecast density in ln(C/O) on a log C/O axis
(ln_gaussian_curve); its width is quoted in dex via fisher.format_co_width, never
as an absolute C/O range. ``fisher.display_sigma``'s absolute dlnCO value is what a
stored target precision is compared against, and is not for display. The constraint
verdict (``gui_results._constrain_verdict``) still prints it (notes.md, "Known and deliberately untracked").

`marginalized_posteriors` returns `dict(kind, label, n_modes, co_eval, sigma_marginalized, sigma_conditional, params)`,
where `params[name]` holds center, sigma_display, sigma_conditional_display, unit, constrained, theta and pdf.

Labeling (every returned record carries ``kind`` and ``label``): these
are linearized Fisher/Cramer-Rao forecasts around the input model under the
quoted noise model -- Gaussian by construction, local, best-case. They are
NOT sampled posteriors, and a retrieval freeing more parameters under the
same model and noise assumptions usually reports lower significance. Never
present a curve from this module as a retrieval result.

Rank-deficient directions: a parameter on a numerically null Fisher direction
comes back from ``fisher._marg_sigmas`` as inf; here it is an explicit
``constrained=False`` record with NO curve (theta/pdf None) -- never a fake
finite Gaussian. Non-finite inputs raise (house style: fail fast and loud).

Named combinations (``combo_forecast``): a combo is a user-facing name plus
a list of registry mode keys, evaluated against the per-mode result dicts of
a run through ``fisher.combined_forecast`` (``mode_forecast`` is its
single-mode case). Saturated modes are excluded with the same policy as the
"All usable modes" row (a saturated mode is unusable data) and the
exclusion is disclosed per combo; a combo with zero usable modes raises.
