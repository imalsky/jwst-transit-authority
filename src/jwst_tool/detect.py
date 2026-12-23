"""Detection-significance math.

Method and contract: docs/forecast_statistics.md, section `detect`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from . import binning, certify, instruments as ins, model_defs, noise as noise_mod

if TYPE_CHECKING:
    from collections.abc import Callable

# transits-to-target scan cap: beyond this, effectively unreachable anyway
N_TRANSITS_CAP = 500

# Relative eigenvalue cutoff of the nuisance projection, near float64 round-off on a correlation-form matrix: a
# direction below it is a null direction, and a chi^2 left below it of the raw value is round-off, reported as 0.
RANK_RTOL = 1.0e-12

# Nuisance directions for sigma_detect_proj: T-P parameters, the reference
# radius, and the cloud deck (an uncertain deck absorbs broadband signal
# like an offset). Never add the chemistry rows (lnZ, dlnCO, lnKzz) -- they
# ARE the signal being scored.
_NUISANCE_JAC = frozenset(
    {"lnR0", *model_defs.CLOUD_FISHER_PARAMS, *(p for names in model_defs.TP_PARAM_NAMES.values() for p in names)}
)


def _segment_rows(seg: np.ndarray) -> list[np.ndarray]:
    """Return indicator rows (one per segment beyond the first).

    With the constant offset they span the per-segment offset space.
    """
    seg = np.asarray(seg, int)
    return [(seg == s).astype(float) for s in range(1, int(seg.max()) + 1)]


def detection_significance(
    signal: np.ndarray, sigma: np.ndarray, nuisance: list[np.ndarray] | None = None, marginalize_offset: bool = True
) -> float:
    """sqrt(Delta chi^2) of a binned signal against noise, with linear nuisance directions profiled out (rank-aware).

    ``marginalize_offset=True`` (default) includes a constant depth offset;
    ``nuisance`` adds arbitrary extra rows. The result depends only on the
    SPAN of the nuisance rows, never on their amplitudes: the normal matrix
    is Jacobi-normalized (correlation form) before the rank-revealing
    eigen-threshold -- never threshold raw eigenvalues of a mixed-unit
    matrix. Numerically null directions are dropped rather than inverted;
    zero-norm rows are excluded outright. A profiled chi^2 below 1e-12 of
    the raw chi^2 is the projection's own rounding noise and returns
    exactly 0.

    The metric is the exact diagonal W = diag(1/sigma^2).

    Parameters
    ----------
    signal : ndarray [n_bins]
        Binned depth difference, fractional depth; finite.
    sigma : ndarray [n_bins]
        Per-bin depth sigma, fractional depth; finite and > 0.
    nuisance : list of ndarray [n_bins] or None
        Extra nuisance rows to profile out.
    marginalize_offset : bool
        Also profile a constant depth offset.

    Returns
    -------
    float
        The profiled score, sqrt(Delta chi^2).

    Raises
    ------
    ValueError
        An input is non-finite or misshapen, or a sigma is not positive.
    """
    signal = np.asarray(signal, float)
    if signal.ndim != 1 or signal.size == 0 or not np.all(np.isfinite(signal)):
        raise ValueError("detection_significance: signal must be a non-empty 1-D finite array")
    for i, r in enumerate(nuisance or []):
        if not np.all(np.isfinite(r)):
            raise ValueError(f"detection_significance: nuisance row {i} must contain only finite values")
        if np.asarray(r).shape != signal.shape:
            raise ValueError(
                f"detection_significance: nuisance row {i} has shape {np.asarray(r).shape}, expected {signal.shape}"
            )
    sig = np.asarray(sigma, float)
    if sig.shape != signal.shape or not np.all(np.isfinite(sig)) or np.any(sig <= 0.0):
        raise ValueError("detection_significance: sigma must match signal's shape and be finite and > 0")
    # keep the constant row even for a single bin: one bin + free offset =
    # zero shape information, so the score is 0 (never |s|/sigma)
    rows = [np.ones_like(signal)] if marginalize_offset else []
    rows += [np.asarray(r, float) for r in (nuisance or [])]
    w = 1.0 / np.asarray(sigma, float) ** 2
    chi2 = chi2_raw = float(np.sum(w * signal**2))
    if rows:
        U = np.stack(rows)
        A = (U * w) @ U.T
        b = (U * w) @ signal
        # normalize to correlation form so the rank decision depends on the
        # nuisance SPAN, not on row amplitudes/units
        d = np.sqrt(np.clip(np.diag(A), 0.0, None))
        keep = d > 0.0
        if keep.any():
            An = A[np.ix_(keep, keep)] / np.outer(d[keep], d[keep])
            bn = b[keep] / d[keep]
            ew, ev = np.linalg.eigh(0.5 * (An + An.T))
            good = ew > RANK_RTOL * max(float(ew[-1]), 1e-300)
            if good.any():
                proj = ev[:, good].T @ bn
                chi2 -= float(np.sum(proj**2 / ew[good]))
    if chi2 <= RANK_RTOL * chi2_raw:
        # below the eigen-threshold's own resolution: the projection's
        # rounding noise, not shape information -- report exactly 0
        chi2 = 0.0
    return float(np.sqrt(max(chi2, 0.0)))


# Which statistic a reported template S/N actually is. They are not
# interchangeable: the projected one additionally profiles whichever of the
# T-P / cloud / lnR0 directions the run BUILT, so it answers "after those are
# fitted away", and a bare number that could be either is not a reportable
# quantity.
def metric_label(r: dict) -> str:
    """Name the nuisance directions the reported score actually profiled.

    The rows actually PRESENT, never the rows the statistic could use.
    """
    if not np.isfinite(float(r.get("sigma_detect_proj", float("nan")))):
        return "calibration profiled"
    cloud = frozenset(model_defs.CLOUD_FISHER_PARAMS)
    have = {str(n) for n in r.get("jac_names", [])}
    parts = ["calibration"] + [
        lab
        for lab, grp in (("T-P", _NUISANCE_JAC - cloud - {"lnR0"}), ("cloud", cloud), ("R0", frozenset({"lnR0"})))
        if have & grp
    ]
    return " + ".join(parts) + " projected"


def detection_metric(r: dict) -> tuple[float, bool]:
    """Return the reportable score of one evaluated mode, and whether physical nuisance rows were projected out."""
    projected = float(r.get("sigma_detect_proj", float("nan")))
    if np.isfinite(projected):
        return projected, True
    return float(r["sigma_detect"]), False


def limited_metric(r: dict) -> float | None:
    """Return the score with the radius and the offsets held near their expected values; None without a signal."""
    limited = float(r.get("sigma_detect_limited", float("nan")))
    return limited if np.isfinite(limited) else None


def has_floor(result: dict) -> bool:
    """Return whether this mode result carries a systematic noise floor anywhere."""
    return bool(np.any(np.asarray(result["floor"]) > 0.0))


def sigma_at_transits(result: dict, n_transits: int) -> np.ndarray:
    """Per-bin depth sigma of an evaluated mode re-scaled to ``n_transits``.

    Photon/detector variance (inflation included) scales as 1/N from the
    evaluated count; the minimum floor is a hard lower bound at every N
    (PandExo semantics): sigma_N = max(sigma_random_N, floor).
    """
    n0 = int(result["n_transits_eval"])
    scale = n0 / float(noise_mod.n_transits_int(n_transits))
    return np.maximum(np.sqrt(np.asarray(result["var_phot"]) * scale), np.asarray(result["floor"]))


def _detection_nuisance(result: dict, projected: bool) -> list[np.ndarray]:
    """Calibration rows (per-segment offset steps), plus local physical nuisance rows when requested."""
    rows = _segment_rows(result["seg"])
    if not projected:
        return rows
    names = [str(x) for x in result.get("jac_names", [])]
    jac = result.get("jac_bins")
    if jac is None or not names:
        raise ValueError("projected detection score requires jac_bins and jac_names")
    jac = np.asarray(jac, float)
    if jac.ndim != 2 or jac.shape[0] != len(names):
        raise ValueError("projected detection score: jac_bins rows must match jac_names")
    return rows + [jac[i] for i, name in enumerate(names) if name in _NUISANCE_JAC]


def detection_score(result: dict, sigma: np.ndarray | None = None, *, projected: bool = False) -> float:
    """Recompute a result's matched-template score with one explicit metric.

    ``projected=False`` is the calibration-profiled score.
    ``projected=True`` additionally profiles the available local T-P,
    reference-radius, and cloud Jacobian directions. The latter is the
    reported score (detection_metric) whenever those Jacobians are available.
    """
    if result.get("depth_wo") is None:
        return float("nan")
    signal = np.asarray(result["depth"]) - np.asarray(result["depth_wo"])
    use_sigma = np.asarray(result["sigma"] if sigma is None else sigma)
    return detection_significance(signal, use_sigma, nuisance=_detection_nuisance(result, projected=projected))


def limited_score(result: dict, radius_prior_pct: float, offset_prior_ppm: float) -> float:
    """Return the matched-template score with Gaussian priors on the radius and on each segment's depth offset.

    The other nuisance rows (T-P, cloud) stay free, as in the projected score. A prior enters as one extra datum per
    row, zero signal with the prior's width, so the free score is the limit of wide priors.

    Parameters
    ----------
    result : dict
        An ``evaluate_mode`` result: ``depth``, ``depth_wo``, ``sigma``, ``seg`` and, if built, the Jacobian rows.
    radius_prior_pct : float
        1-sigma width of the planet radius, percent.
    offset_prior_ppm : float
        1-sigma width of the depth offset of each detector segment, ppm.

    Returns
    -------
    float
        The score, sigma; NaN without a removed-molecule spectrum.

    Raises
    ------
    ValueError
        A prior width is not finite and positive.
    """
    for name, width in (("radius_prior_pct", radius_prior_pct), ("offset_prior_ppm", offset_prior_ppm)):
        if not (np.isfinite(width) and width > 0.0):
            raise ValueError(f"{name}={width!r} must be finite and > 0: it is the 1-sigma width of a prior")
    if result.get("depth_wo") is None:
        return float("nan")
    seg = np.asarray(result["seg"], int)
    held = [((seg == s).astype(float), float(offset_prior_ppm) * 1e-6) for s in np.unique(seg)]
    free = []
    for name, row in zip(result["jac_names"], result["jac_bins"] if result["jac_names"] else [], strict=True):
        if name == "lnR0":
            held.append((np.asarray(row, float), float(radius_prior_pct) / 100.0))
        elif name in _NUISANCE_JAC:
            free.append(np.asarray(row, float))
    pad = np.zeros(len(held))
    rows = [np.concatenate([row, pad]) for row in free]
    for i, (row, width) in enumerate(held):
        datum = pad.copy()
        datum[i] = 1.0 / width
        rows.append(np.concatenate([row, datum]))
    signal = np.asarray(result["depth"], float) - np.asarray(result["depth_wo"], float)
    return detection_significance(
        np.concatenate([signal, pad]),
        np.concatenate([np.asarray(result["sigma"], float), np.ones(len(held))]),
        nuisance=rows,
        marginalize_offset=False,
    )


def transits_to_target(result: dict, target_sig: float, *, projected: bool = False) -> dict:
    """Return the smallest transit count reaching ``target_sig`` for the detect goal.

    Returns dict(n=int|None, reachable=bool, sig_inf=float). ``sig_inf`` is
    the infinite-transit (floor-only) limit; the score is monotone in N
    (diagonal noise; sigma_N = max(sigma_random_N, floor)), so when every
    bin carries a positive floor sig_inf is an exact ceiling and a target
    above it is unreachable. With no floor set anywhere ``sig_inf`` is inf,
    or 0 when the signal lies entirely in the profiled nuisance span
    (unreachable at every N); with a mixed floor (some bins at 0 ppm) it is
    nan and only the N_TRANSITS_CAP scan decides. Unreachable without a
    finite sig_inf means "needs more than the scan limit", not a systematic
    ceiling.
    """
    if result.get("depth_wo") is None:
        return dict(n=None, reachable=False, sig_inf=float("nan"))
    floor = np.asarray(result["floor"])
    if not has_floor(result):
        # no floor: the score grows as sqrt(N) without bound, so the limit
        # is inf -- unless the signal lies in the nuisance span, where it is
        # 0 at every N (exactly 0: detection_significance snaps it)
        sig_inf = (
            float("inf") if detection_score(result, sigma_at_transits(result, 1), projected=projected) > 0.0 else 0.0
        )
    elif np.all(floor > 0.0):
        sig_inf = detection_score(result, floor, projected=projected)
    else:
        # mixed floor (some bins at 0 ppm): a clipped zero bin would weigh
        # 1e60 and is not a limit; report nan and let the bounded scan decide
        sig_inf = float("nan")
    if target_sig > sig_inf:
        return dict(n=None, reachable=False, sig_inf=sig_inf)
    for n in range(1, N_TRANSITS_CAP + 1):
        if detection_score(result, sigma_at_transits(result, n), projected=projected) >= target_sig:
            return dict(n=n, reachable=True, sig_inf=sig_inf)
    return dict(n=None, reachable=False, sig_inf=sig_inf)


def _removed_spectrum(model: dict, mols: list[str], target_mol: str | None, order: np.ndarray) -> np.ndarray | None:
    if target_mol is None:
        return None
    if target_mol not in mols:
        raise ValueError(
            f"target molecule {target_mol!r} is not in the cached model's RT "
            f"set {mols} -- re-run the forward model with it enabled "
            "(extra_mols)"
        )
    # depth_wo rows (and the emis_*_wo certificates) align with the model's
    # wo_mols set, not with mols. wo_mols is a REQUIRED key: model_defs._VERSION
    # rides in the cache key, so a missing one is a malformed payload.
    wo = [str(m) for m in np.asarray(model["wo_mols"])]
    if target_mol not in wo:
        raise ValueError(
            f"this cached model computed removed-molecule spectra only for "
            f"{wo or 'no molecules'} (wo_mols), not for {target_mol!r} -- it "
            "was a constrain-goal run. Re-run the forward model with the "
            "detect goal (or wo_mols including the target)."
        )
    index = wo.index(target_mol)
    if str(model["science_mode"]) == "emission":
        # FLUX-WEIGHTED, never a min-tau test: a narrow blue-edge notch
        # carrying a thousandth of the emitted flux must not refuse a target.
        # run_model writes this key with every emission model, and _VERSION
        # rides in the cache key, so a readable model always carries it.
        cert = _emis_evidence(model, "emis_thin_flux_frac_wo", (len(wo),))
        if np.any(cert > 1.0):
            raise ValueError("cached emission model has a malformed 'emis_thin_flux_frac_wo' (a fraction above 1)")
        frac = float(cert[index])
        if frac > certify.EMIS_THIN_FLUX_FRAC:
            raise ModeUnusable(
                f"{target_mol} emission detection is not supported for "
                f"this atmosphere: with {target_mol} removed, "
                f"{100.0 * frac:.1f}% of the emitted flux comes from "
                "wavelengths where the RT column bottom is optically thin, "
                "so its eclipse detection contrast would be overstated. "
                "Detect a molecule with deeper opacity, or use "
                "transmission."
            )
        return _emis_evidence(model, "depth_wo", (len(wo), order.size))[index][order]
    return np.asarray(model["depth_wo"])[index][order]


class ModeUnusable(ValueError):
    """The mode's data cannot support the requested measurement.

    Distinct from a calculation failure: the caller reports it with the mode's
    CONFIGURATION and drops the mode from every ranking and forecast, rather
    than showing a traceback for something that is a property of the target.
    """


# Band margin for the LSF blur and the emission band certificate. The
# certificate checks the padded band AND the measured cells separately:
# thick flux in gaps or margins can dilute a fraction, so a wider band is
# not conservative. The margin is a support approximation; the smoother
# internally extends its working grid further to evaluate its kernels.
_LSF_BAND_MARGIN = (0.97, 1.03)


def _emis_evidence(model: dict, key: str, shape: tuple) -> np.ndarray:
    """Return a cached emission-evidence array, validated.

    A missing or malformed one refuses; it never defaults to safe.
    """
    if key not in model:
        raise ValueError(f"cached emission model is missing {key!r}")
    try:
        a = np.asarray(model[key], dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"cached emission model has a malformed {key!r}") from exc
    if a.shape != shape or not np.all(np.isfinite(a)) or np.any(a < 0.0):
        raise ValueError(f"cached emission model has a malformed {key!r}")
    return a


def _certify_emission_band(
    model: dict,
    order: np.ndarray,
    wl_model: np.ndarray,
    cell_lo: np.ndarray,
    cell_hi: np.ndarray,
    mode_key: str,
    target_mol: str | None,
) -> None:
    """Re-evaluate the thin-bottom gate over the wavelengths THIS mode measures.

    The band-global certificate cannot certify a narrower band: a mode
    measuring a small share of the emitted energy amplifies a local leak by the
    inverse of that share (5.9x for MIRI LRS on the shipped columns), so a
    spectrum can pass at 1% globally while the
    band actually being measured is far thinner. Same gate, same threshold,
    restricted support. Raises so the mode is excluded from every ranking and
    forecast rather than reporting a contrast the column cannot support.
    """
    n = wl_model.size
    tau = _emis_evidence(model, "emis_tau_bottom", (n,))[order]
    flux = _emis_evidence(model, "fp_flux", (n,))[order]
    lo, hi = float(np.min(cell_lo)), float(np.max(cell_hi))
    measured = np.zeros(n, dtype=bool)
    for a, b in zip(cell_lo, cell_hi, strict=True):
        measured |= (wl_model >= a) & (wl_model <= b)
    lo, hi = lo * _LSF_BAND_MARGIN[0], hi * _LSF_BAND_MARGIN[1]
    m = (wl_model >= lo) & (wl_model <= hi)
    if int(measured.sum()) < 2:
        raise ValueError(
            f"{mode_key}: fewer than two model bands inside its measured "
            f"support {lo:.3f}-{hi:.3f} um; the emission certificate cannot "
            "be evaluated"
        )
    nu = 1.0e4 / wl_model
    stages = [("baseline", tau, flux)]
    if target_mol is not None:
        wo = [str(x) for x in np.asarray(model["wo_mols"])]
        i = wo.index(target_mol)
        norm = float(_emis_evidence(model, "emis_depth_norm", (1,))[0])
        if norm <= 0.0:
            raise ValueError("cached emission model has a malformed emis_depth_norm: must be positive")
        fs = _emis_evidence(model, "fs_flux", (n,))[order]
        d_wo = _emis_evidence(model, "depth_wo", (len(wo), n))
        stages.append(
            (
                f"with {target_mol} removed",
                _emis_evidence(model, "emis_tau_bottom_wo", (len(wo), n))[i][order],
                d_wo[i][order] * fs / norm,
            )
        )
    for stage, tau_s, flux_s in stages:
        frac = certify.thin_flux_fraction(tau_s[m], flux_s[m], nu[m])
        # Retain the contiguous grid for bandwidths: slicing out gaps would
        # make gradient(nu) assign the missing bandwidth to their neighbours.
        core_frac = certify.thin_flux_fraction(tau_s[m], np.where(measured[m], flux_s[m], 0.0), nu[m])
        frac = max(frac, core_frac)
        if frac > certify.EMIS_THIN_FLUX_FRAC:
            # one line: this goes into the GUI's exclusion warning beside the
            # other excluded modes, so it states what and where, not what to do
            raise ModeUnusable(
                f"over the {lo:.2f}-{hi:.2f} um it measures, "
                f"{100.0 * frac:.1f}% of the emitted flux ({stage}) comes "
                "from wavelengths where the RT column bottom is optically "
                f"thin (tau < {certify.EMIS_TAU_THIN:g}), above the "
                f"{100.0 * certify.EMIS_THIN_FLUX_FRAC:g}% tolerance"
            )


def _usable_pixels(mode_key: str, mode_result: dict) -> tuple:
    wl = binning._validate_wl(mode_result["wl"], f"{mode_key}: wl")
    flux = np.asarray(mode_result["flux"], dtype=float)
    full = np.asarray(mode_result["n_full_sat"])
    partial = np.asarray(mode_result["n_part_sat"])
    if wl.size < 2 or flux.shape != wl.shape:
        raise ValueError(f"{mode_key}: pixel wavelength and flux must be aligned 1-D arrays")
    if not np.all(np.isfinite(flux)) or np.any(flux < 0.0):
        raise ValueError(f"{mode_key}: pixel flux must be finite and non-negative")
    if full.shape != wl.shape or partial.shape != wl.shape:
        raise ValueError(f"{mode_key}: saturation arrays must match the pixel grid")
    degenerate = binning.degenerate_wl_mask(wl)
    usable = (full == 0) & ~degenerate
    if not usable.any():
        raise ValueError(
            f"{mode_key}: no usable pixels -- all {wl.size} are fully "
            f"saturated ({int((full > 0).sum())}) or wavelength-degenerate "
            f"({int(degenerate.sum())}). Choose a mode with a larger "
            "saturation margin or a different target, or check the "
            "worker's wavelength grid"
        )
    return wl, flux, degenerate, usable


def _response_blur(
    mode_key: str,
    r_native: np.ndarray,
    wl_pix: np.ndarray,
    flux_pix: np.ndarray,
    degen: np.ndarray,
    wl_model: np.ndarray,
    band: tuple,
) -> Callable[[np.ndarray], np.ndarray]:
    """Return the blur to the mode's response R(lambda), for depth, removed-molecule and Jacobian rows alike.

    Pixel cells extend at most one native pixel past the bin span, hence the margin. Stellar flux weights the LSF so it
    forms the observed count ratio L[F d]/L[F], never the flat depth blur L[d], and the operator stays linear in depth.
    Degenerate (duplicate-wavelength) pixels are masked out of the operator and the R(lambda) table.
    """
    b_lo = max(float(wl_model.min()), band[0] * _LSF_BAND_MARGIN[0])
    b_hi = min(float(wl_model.max()), band[1] * _LSF_BAND_MARGIN[1])
    po = np.flatnonzero(~degen)[np.argsort(wl_pix[~degen])]
    # count DENSITY per d ln(lambda): pandeia's flux is counts per pixel
    # COLUMN, whose widths vary across a band, and smooth_to_native_r
    # integrates on a uniform ln-lambda grid
    dens = flux_pix[po] / np.gradient(np.log(wl_pix[po]))
    flux_model = np.maximum(np.interp(wl_model, wl_pix[po], dens), 0.0)
    # R(lambda) must go in ASCENDING wavelength order: the pandeia pixel
    # grid is dispersion order (MIRI LRS ships it 13.86 -> 5.02 um) and
    # smooth_to_native_r refuses an out-of-order curve, so this sort is
    # the contract, not a convenience. The kernel width is the MEASURED
    # response, R_refdata / the mode's impulse-fitted width
    # (instruments.LSF_WIDTH): on the slitless modes the PSF, not the
    # dispersion, sets it.
    wl_r = wl_pix[po]
    r_curve = ins.lsf_r(mode_key, wl_r, np.asarray(r_native, float)[po])
    return lambda y: binning.smooth_to_native_r(wl_model, y, wl_r, r_curve, b_lo, b_hi, weight=flux_model)


def _mode_warnings(mode_key: str, mode_result: dict, t_in_s: float, t_out_s: float) -> dict:
    """Return the per-mode advisories: reported, never ranked on or applied."""
    # CURATED, never passed through (ins.REPORTED_WARNINGS).
    warnings = {k: str(v) for k, v in mode_result["warnings"].items() if k in ins.REPORTED_WARNINGS}
    _adv = ins.ngroup_advisory(mode_key, mode_result["ngroup"], mode_result.get("sat_ngroups"))
    if _adv:
        warnings["ngroup"] = _adv
    # per VISIT (one event plus its baseline): APT's data allocation is per
    # visit, and so is PandExo's estimate this reproduces
    _gb = ins.nircam_data_excess_gb(mode_key, mode_result["ngroup"], (t_in_s + t_out_s) / 3600.0)
    if _gb >= ins.NIRCAM_DATA_EXCESS_GB[0]:
        _lim = ins.NIRCAM_DATA_EXCESS_GB[1]
        warnings["data_excess"] = (
            f"estimated data excess {_gb:.1f} GB per visit, "
            f"{'above' if _gb > _lim else 'within'} the {_lim:g} GB APT "
            "recommendation (PandExo's estimate of what APT computes; verify "
            "there)"
        )
    return warnings


def _model_grid(mode_key: str, model: dict, R_bin: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the model's wavelengths (um) and depth ascending, and that order; refuse a grid coarser than R_bin."""
    wl_model = binning._validate_wl(model["wl_um"], f"{mode_key}: wl_model")
    depth_raw = np.asarray(model["depth"], dtype=float)
    if wl_model.size < 3 or depth_raw.shape != wl_model.shape:
        raise ValueError("model wavelength and depth must be aligned 1-D arrays with >=3 points")
    if not np.all(np.isfinite(depth_raw)):
        raise ValueError("model depth must be finite")
    order = np.argsort(wl_model)
    wl_model = wl_model[order]
    # The model's own resolving power, measured from its grid (correlated-k
    # is fixed at the published k-tables' R = 1000 band grid).
    r_model = 1.0 / float(np.median(np.diff(np.log(wl_model))))
    if float(R_bin) > r_model:
        raise ValueError(
            f"{mode_key}: analysis resolving power R_bin={float(R_bin):g} is "
            f"finer than the model spectrum's own resolving power "
            f"(R = {r_model:.0f}). Bins narrower than the model grid would "
            "report interpolated structure the model does not contain. Lower "
            "R_bin to at most the model resolving power: the grid is the "
            "published k-tables' R = 1000 band grid and cannot be raised."
        )
    return wl_model, depth_raw[order], order


def evaluate_mode(
    mode_key: str,
    mode_result: dict,
    model: dict,
    target_mol: str | None,
    R_bin: float,
    t_in_s: float,
    t_out_s: float,
    n_transits: int,
    floor_spec: float | np.ndarray | None,
    noise_inflation: float = model_defs.NOISE_INFLATION_DEFAULT,
    radius_prior_pct: float = model_defs.RADIUS_PRIOR_PCT_DEFAULT,
    offset_prior_ppm: float = model_defs.OFFSET_PRIOR_PPM_DEFAULT,
) -> dict:
    """Bin one instrument mode's model and noise and score it: the conditional template S/N.

    Bins cover the intersection of the mode's science band, the model's coverage, and the pixels pandeia returned;
    model, Jacobians, and noise share one count-space operator (docs/forecast_statistics.md).

    Parameters
    ----------
    mode_key : str
        Registry key (instruments.MODES).
    mode_result : dict
        The worker's result for this mode.
    model : dict
        A cached forward-model result (model_cache.load_result).
    target_mol : str or None
        Molecule to detect; None (the constraint goal) skips the removed-molecule comparison, so ``sigma_detect``
        comes back NaN and ``depth_wo`` None.
    R_bin : float
        Resolving power of the final bins; at most the model's own.
    t_in_s : float
        In-transit time per event, s.
    t_out_s : float
        Out-of-transit time per event, s.
    n_transits : int
        Number of events.
    floor_spec : float, ndarray [n, 2] or None
        The minimum noise floor (noise.resolve_floor).
    noise_inflation : float
        Factor on the random sigma.
    radius_prior_pct : float
        1-sigma width of the planet radius in ``sigma_detect_limited``, percent.
    offset_prior_ppm : float
        1-sigma width of each segment's depth offset in ``sigma_detect_limited``, ppm.

    Returns
    -------
    dict
        Per kept bin ``wl``, ``wl_eff`` (um), ``depth``, ``depth_wo``, ``sigma``, ``floor`` (fractional), ``seg``
        and ``jac_bins`` [n_par, n_keep]; ``sigma_detect``, ``sigma_detect_proj``, ``sigma_detect_limited``, the
        two prior widths, saturation record, ``warnings``.

    Raises
    ------
    ValueError
        An invalid grid, ``R_bin`` above the model's resolving power, or no band overlap.
    """
    m = ins.MODES[mode_key]
    wl_model, depth, order = _model_grid(mode_key, model, R_bin)
    mols = [str(x) for x in model["mols"]]
    depth_wo = _removed_spectrum(model, mols, target_mol, order)

    wl_pix, flux_pix, degen, usable = _usable_pixels(mode_key, mode_result)

    lo = max(m["wl_min"], float(wl_model.min()), float(wl_pix[usable].min()))
    hi = min(m["wl_max"], float(wl_model.max()), float(wl_pix[usable].max()))
    if hi <= lo:
        raise ValueError(f"{mode_key}: no overlap between instrument band and model")
    # the model at the native R(lambda), always (a no-op for high-R modes)
    blur = _response_blur(mode_key, mode_result["r_native"], wl_pix, flux_pix, degen, wl_model, (lo, hi))
    depth = blur(depth)
    if depth_wo is not None:
        depth_wo = blur(depth_wo)
    jac_rows = [blur(np.asarray(row)[order]) for row in model["jac"]] if "jac" in model else None
    edges = noise_mod.make_bins(lo, hi, R_bin)
    op = binning.build_operator(
        wl_pix, flux_pix, edges, wl_lo=float(wl_model.min()), wl_hi=float(wl_model.max()), valid=usable
    )
    if str(model["science_mode"]) == "emission":
        # over the support the operator ACTUALLY integrates, not the 1-15 um
        # model band the cached certificate was measured on
        _certify_emission_band(model, order, wl_model, op["cell_lo"], op["cell_hi"], mode_key, target_mol)
    nz = noise_mod.depth_error_bins(
        mode_result, edges, t_in_s, t_out_s, n_transits, floor_spec, op=op, noise_inflation=noise_inflation
    )

    # detector segments (NRS1|NRS2 for the two-detector gratings) -> one
    # calibration-offset nuisance per segment in every score/forecast
    seg_full = np.zeros(wl_pix.size, int)
    seg_full[usable] = binning.segment_ids(wl_pix[usable])
    seg = binning.bin_segments(op, seg_full)
    steps = _segment_rows(seg)

    d_full_b = binning.bin_model(op, wl_model, depth)
    jac_bins = None
    jac_names = [str(x) for x in model["jac_names"]] if "jac_names" in model else []
    if jac_rows is not None:
        jac_bins = np.stack([binning.bin_model(op, wl_model, row) for row in jac_rows])
    if depth_wo is not None:
        s_b = d_full_b - binning.bin_model(op, wl_model, depth_wo)
        d_wo_b = d_full_b - s_b
        sigma_detect = detection_significance(s_b, nz["sigma"], nuisance=steps)
        # also profile the T-P/cloud/lnR0 Jacobian directions (conditional)
        sigma_detect_proj = float("nan")
        if jac_bins is not None and jac_names:
            sigma_detect_proj = detection_significance(
                s_b,
                nz["sigma"],
                nuisance=_detection_nuisance(dict(seg=seg, jac_bins=jac_bins, jac_names=jac_names), projected=True),
            )
    else:
        d_wo_b, sigma_detect, sigma_detect_proj = None, float("nan"), float("nan")
    warnings = _mode_warnings(mode_key, mode_result, t_in_s, t_out_s)

    scored = dict(depth=d_full_b, depth_wo=d_wo_b, sigma=nz["sigma"], seg=seg, jac_bins=jac_bins, jac_names=jac_names)
    return dict(
        jac_bins=jac_bins,
        jac_names=jac_names,
        warnings=warnings,
        mode_key=mode_key,
        label=m["label"],
        wl=nz["wl_center"],
        wl_eff=binning.bin_values(op, wl_pix),
        seg=seg,
        depth=d_full_b,
        depth_wo=d_wo_b,
        sigma=nz["sigma"],
        var_phot=nz["var_phot"],
        floor=nz["floor"],
        n_transits_eval=int(nz["n_transits"]),
        sigma_detect=sigma_detect,
        sigma_detect_proj=sigma_detect_proj,
        sigma_detect_limited=limited_score(scored, radius_prior_pct, offset_prior_ppm),
        radius_prior_pct=float(radius_prior_pct),
        offset_prior_ppm=float(offset_prior_ppm),
        ramp_search_complete=bool(mode_result["ramp_search_complete"]),
        saturated=bool(mode_result["saturated"]),
    )
