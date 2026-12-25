"""Fisher-information parameter forecast from the spectrum Jacobian.

Method and contract: docs/forecast_statistics.md, section `fisher`.
"""

from __future__ import annotations

import numpy as np

_LN10 = np.log(10.0)

# sigma in internal ln-units -> display units: lnZ/lnKzz report in dex. C/O
# is handled in display_sigma (its factor is the atmosphere's absolute C/O).
_TO_DISPLAY = {"lnZ": 1.0 / _LN10, "lnKzz": 1.0 / _LN10}

# Relative eigenvalue threshold on the WHITENED (unit-diagonal) Fisher matrix:
# directions below REL_EIG_TOL x the largest whitened eigenvalue are null.
# Whitening makes the rank decision invariant under per-parameter unit changes
# -- never threshold the raw mixed-unit matrix. It is NOT invariant under
# arbitrary MIXED reparameterizations near the threshold: quote the whitened
# spectrum (the ``diag`` output) where that matters. eigh's noise floor is
# ~1e-16 x wmax, so 1e-10 keeps 6 decades of margin either way.
REL_EIG_TOL = 1e-10
# A parameter whose L2 projection onto the null subspace exceeds this reads
# inf. Basis-invariant subspace norm, never a single eigenvector's component.
NULL_LOAD_TOL = 1e-6


def _whitened_eig(F: np.ndarray) -> tuple:
    """Whiten F and decide its rank, once for _marg_sigmas and _whitened_solve.

    A direction that is null in one is therefore null in the other.

    Returns (n, d, nz, w, V, good): F's dimension, the sqrt-diagonal scales
    d_i = sqrt(F_ii), the mask of parameters with d > 0, and the eigenpairs
    of the whitened (unit-diagonal) submatrix with the REL_EIG_TOL keep mask.
    A matrix with no positive diagonal returns empty w/V and an all-False
    ``good``; callers turn that into their own unconstrained value.
    """
    F = np.asarray(F, float)
    F = 0.5 * (F + F.T)
    if not np.all(np.isfinite(F)):
        raise ValueError("Fisher matrix contains non-finite values; cannot forecast from invalid derivatives or noise")
    n = F.shape[0]
    d = np.sqrt(np.clip(np.diag(F), 0.0, None))
    nz = d > 0.0
    if not nz.any():
        return n, d, nz, np.zeros(0), np.zeros((0, 0)), np.zeros(0, bool)
    Fw = F[np.ix_(nz, nz)] / np.outer(d[nz], d[nz])
    w, V = np.linalg.eigh(0.5 * (Fw + Fw.T))
    wmax = float(w[-1]) if w.size else 0.0
    return n, d, nz, w, V, w > REL_EIG_TOL * max(wmax, 1e-300)


def _marg_sigmas(F: np.ndarray, n_report: int, diag: dict | None = None) -> np.ndarray:
    """Rank-aware marginalized sigmas for the first n_report parameters of F.

    Sigmas are read in the whitened coordinates of _whitened_eig and
    transformed back, so a full-rank matrix reproduces inv(F) exactly.
    F_ii == 0 or a null-direction load reads inf. Pass a dict as ``diag`` to
    receive rank / dimension / condition number / whitened eigenvalues.
    """
    n, d, nz, w, V, good = _whitened_eig(F)
    out = np.full(n_report, np.inf)
    if diag is not None:
        wmax = float(w[-1]) if w.size else 0.0
        diag.update(
            fisher_dimension=n,
            fisher_rank=int(good.sum()),
            condition_number=(wmax / float(w[good].min()) if good.any() else float("inf")),
        )
    if not good.any():
        return out
    cov_w = ((V[:, good] ** 2) / w[good]).sum(axis=1)
    sig_nz = np.sqrt(cov_w) / d[nz]
    if (~good).any():
        # L2 projection onto the null subspace (basis-invariant)
        load = np.sqrt(np.sum(V[:, ~good] ** 2, axis=1))
        sig_nz[load > NULL_LOAD_TOL] = np.inf
    full = np.full(n, np.inf)
    full[nz] = sig_nz
    out[:] = full[:n_report]
    return out


def _whitened_solve(F: np.ndarray, b: np.ndarray, n_report: int) -> np.ndarray:
    """Solve F x = b, rank-aware, for the first ``n_report`` entries.

    Uses the SAME Jacobi whitening and relative eigen-threshold as _marg_sigmas
    (so a direction that reads inf there reads NaN here, never a number from
    an inverted null eigenvalue). Used by the linearized single-realization
    mock recovery (posteriors.mock_recovery): x = F^+ b with b = J W n.

    Zero-diagonal parameters and parameters loaded on the null subspace
    (same NULL_LOAD_TOL projection test) come back NaN -- an unconstrained
    direction has no recovered value by design.
    """
    n, d, nz, w, V, good = _whitened_eig(F)
    b = np.asarray(b, float)
    if b.shape != (n,):
        raise ValueError(f"_whitened_solve: b has shape {b.shape}, expected ({n},)")
    if not np.all(np.isfinite(b)):
        raise ValueError("_whitened_solve: b contains non-finite values")
    out = np.full(n_report, np.nan)
    if not good.any():
        return out
    bw = b[nz] / d[nz]
    xw = V[:, good] @ ((V[:, good].T @ bw) / w[good])
    x_nz = xw / d[nz]
    if (~good).any():
        load = np.sqrt(np.sum(V[:, ~good] ** 2, axis=1))
        x_nz[load > NULL_LOAD_TOL] = np.nan
    full = np.full(n, np.nan)
    full[nz] = x_nz
    out[:] = full[:n_report]
    return out


def _conditional_sigmas(F: np.ndarray, n_report: int) -> np.ndarray:
    """Conditional sigmas 1/sqrt(F_ii) for the first n_report parameters, every other one held fixed.

    Always <= marginalized; a large gap flags degeneracy, not missing spectral response. F_ii == 0 reads inf. Pure
    diagonal read-off, no inversion.
    """
    d = np.asarray(np.diag(np.asarray(F, float)), float)[:n_report]
    out = np.full(n_report, np.inf)
    pos = d > 0.0
    out[pos] = 1.0 / np.sqrt(d[pos])
    return out


# Display SYMBOL, UNIT and friendly name per free parameter. The symbol
# MUST match the unit's log base: metallicity and Kzz are dex (log10), so
# [M/H] and log Kzz, never "ln"; C/O is the number ratio N_C/N_O (no unit).
PARAM_SYMBOLS = {
    "lnZ": "[M/H]",
    "dlnCO": "C/O",
    "lnKzz": "log Kzz",
    "Tirr": "T_irr",
    "Tint": "T_int",
    "log_kappa": "log κ_IR",
    "log_gamma": "log γ",
    "log_kappa_cloud": "log κ_cloud",
    "alpha_cloud": "α_cloud",
}
PARAM_UNITS = {
    "lnZ": "dex",
    "dlnCO": "",
    "lnKzz": "dex",
    "Tirr": "K",
    "Tint": "K",
    "log_kappa": "dex",
    "log_gamma": "dex",
    "log_kappa_cloud": "dex",
    "alpha_cloud": "",
}
# A prior's width is given in the coordinate the parameter is fitted in, so C/O takes dex of log10(C/O).
PRIOR_UNITS = PARAM_UNITS | {"dlnCO": "dex"}
PARAM_LABELS = {
    "lnZ": "Metallicity",
    "dlnCO": "C/O ratio",
    "lnKzz": "Vertical mixing (Kzz)",
    "Tirr": "Guillot T_irr",
    "Tint": "T_int",
    "log_kappa": "Guillot log κ_IR",
    "log_gamma": "Guillot log γ",
    "log_kappa_cloud": "Cloud deck log κ (at 3.5 um)",
    "alpha_cloud": "Cloud deck slope α",
}


def uniform_prior_sigma(widths: dict[str, float]) -> dict[str, float]:
    """Return the internal-unit sigma of a uniform prior on each parameter: its full width over sqrt(12).

    Parameters
    ----------
    widths : dict
        Full width of the prior range per parameter: dex of log10 for lnZ, dlnCO and lnKzz, else the parameter's own
        unit.

    Returns
    -------
    dict
        The standard deviation of the same uniform distribution, internal units.

    Raises
    ------
    ValueError
        An unknown parameter, or a width that is not finite and above 0.
    """
    unknown = sorted(set(widths) - set(PARAM_UNITS))
    if unknown:
        raise ValueError(f"prior widths name unknown parameters {unknown}; choose from {sorted(PARAM_UNITS)}")
    out = {}
    for name, width in widths.items():
        if not (np.isfinite(width) and width > 0.0):
            raise ValueError(f"the prior width of {name} must be finite and above 0, got {width!r}")
        to_internal = _LN10 if name in ("lnZ", "dlnCO", "lnKzz") else 1.0
        out[name] = float(width) * to_internal / np.sqrt(12.0)
    return out


def param_axis(name: str) -> str:
    """Axis/column label for a parameter.

    'Symbol [unit]', or bare 'Symbol' when it is dimensionless (e.g. '[M/H] [dex]', 'C/O', 'T_irr [K]').
    """
    u = PARAM_UNITS[name]
    return f"{PARAM_SYMBOLS[name]} [{u}]" if u else PARAM_SYMBOLS[name]


def display_sigma(name: str, sigma: float, co_eval: float | None = None) -> float:
    """Internal-unit sigma -> display-unit sigma.

    C/O (``dlnCO``) is reported as an ABSOLUTE number ratio: the internal sigma
    is in delta-ln(C/O) and the local Jacobian is exactly C/O, so
    sigma_CO = C/O * sigma_lnCO is the exact Jacobian rescaling of the local
    Fisher width -- NOT the standard deviation of the nonlinear transformed
    distribution, and not what any surface prints. It serves the comparisons
    made in absolute C/O: meta["target_prec"] (a user-entered target), the
    transit-count logic, and the off-scale test in posteriors.mock_center_co.
    Every displayed C/O width goes through format_co_width. ``co_eval`` is the
    atmosphere's C/O at the evaluation point (params_json co_ratio); it is
    REQUIRED for dlnCO (a loud error beats a silently-wrong scale).
    """
    if name == "dlnCO":
        if co_eval is None:
            raise ValueError(
                "display_sigma('dlnCO', ...) needs co_eval (the atmosphere's C/O) "
                "to report an absolute C/O uncertainty: sigma_CO = C/O * sigma_lnCO."
            )
        return sigma * co_eval
    return sigma * _TO_DISPLAY.get(name, 1.0)


def format_pm(center: float | None, width: float) -> str:
    """``value ± error`` with the ERROR setting the precision.

    The error is rounded to 2 significant figures and the value to that SAME decimal place. ``center`` None reports
    the error alone. A zero or non-finite width has no scale to round against and uses fixed precision. PLAIN TEXT:
    this lands in a Streamlit cell, a CSV and a matplotlib legend alike.
    """
    w = abs(float(width))
    if not np.isfinite(w) or w == 0.0:
        return f"±{float(width):.3g}" if center is None else f"{float(center):.3g} ± {float(width):.3g}"
    d = 1 - int(np.floor(np.log10(w)))  # decimals for 2 sig figs
    dec = max(d, 0)
    err = f"{round(w, d) + 0.0:.{dec}f}"  # +0.0 kills a "-0.00"
    if center is None:
        return f"±{err}"
    return f"{round(float(center), d) + 0.0:.{dec}f} ± {err}"


def format_co_width(center: float, sigma_ln: float) -> str:
    """Return the C/O legend string.

    The value AND its error in log10(C/O), Batalha & Line's convention ("Error on log C/O", their cases tagged
    "logC/O = -0.26" for C/O 0.55).

    log10(C/O) is the coordinate the Fisher Gaussian lives in, and naming it
    is what licenses the "+-": the Gaussian is symmetric there and skewed in
    linear C/O, so a bare number beside a C/O axis would be read as a
    linear-C/O width, off by ln 10. PLAIN TEXT, never mathtext: this string
    lands in a matplotlib legend and in Streamlit markdown alike.
    """
    center = float(center)
    if not (np.isfinite(center) and center > 0.0):
        raise ValueError(f"format_co_width: center must be a finite C/O > 0, got {center!r}")
    sig = float(sigma_ln) / _LN10
    return f"log10(C/O) = {format_pm(np.log10(center), sig)}"


def _fisher(Jn: np.ndarray, result: dict) -> np.ndarray:
    """J W J^T under the mode's diagonal noise model, W = diag(1/sigma^2)."""
    s = np.asarray(result["sigma"])
    return (Jn / s[None, :] ** 2) @ Jn.T


def _prior_vector(prior_sigma: dict[str, float], free_names: list[str]) -> np.ndarray:
    """Return the prior sigmas in free_names order; every free parameter needs one, and nothing else may have one."""
    if set(prior_sigma) != set(free_names):
        raise ValueError(
            f"priors are on {sorted(prior_sigma)}; they must name every free parameter {sorted(free_names)}"
        )
    sd = np.array([float(prior_sigma[n]) for n in free_names])
    if not np.all(np.isfinite(sd) & (sd > 0.0)):
        raise ValueError(f"every prior sigma must be finite and above 0, got {prior_sigma}")
    return sd


def _invert_with_priors(F: np.ndarray, sd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the free parameters' covariance under priors ``sd``, and the nuisance projector ``onto`` = F_fn F_nn^+.

    With S = F_ff - onto F_nf the data's information on the free parameters and D = diag(sd), the covariance is
    D (1 + D S D)^-1 D. Every eigenvalue of 1 + D S D is at least 1, so nothing is dropped as null: a direction the
    data do not see keeps its prior however precise the rest of the data. Adding 1 / sd^2 to F and inverting it by
    _marg_sigmas loses such a direction below REL_EIG_TOL.
    """
    n_f = sd.size
    _, d, nz, w, V, good = _whitened_eig(F[n_f:, n_f:])
    root = np.zeros((nz.size, int(good.sum())))
    root[nz] = V[:, good] / np.sqrt(w[good]) / d[nz][:, None]
    onto = F[:n_f, n_f:] @ root @ root.T
    scaled = sd[:, None] * (F[:n_f, :n_f] - onto @ F[n_f:, :n_f]) * sd
    lam, U = np.linalg.eigh(0.5 * (scaled + scaled.T))
    half = sd[:, None] * U / np.sqrt(1.0 + np.clip(lam, 0.0, None))
    return half @ half.T, onto


def mode_forecast(
    result: dict,
    free_names: list[str],
    diag: dict | None = None,
    conditional: dict | None = None,
    prior_sigma: dict[str, float] | None = None,
) -> dict:
    """Return one mode's marginalized sigmas: combined_forecast of that mode alone.

    Parameters
    ----------
    result : dict
        An evaluated mode: ``jac_bins`` [n_free + 1, n_bins] with rows [free..., lnR0], ``sigma`` [n_bins]
        fractional depth, and ``seg`` [n_bins] detector segment ids.
    free_names : list of str
        The free parameters, in row order.
    diag : dict or None
        Receives rank, dimension, condition number and whitened eigenvalues (_marg_sigmas).
    conditional : dict or None
        Receives the conditional sigmas (others fixed) from the same Fisher matrix.
    prior_sigma : dict or None
        Gaussian prior sigma of every free parameter, internal units (uniform_prior_sigma); lnR0 and the offsets stay
        free. None or empty: no priors. ``diag`` describes the data alone.

    Returns
    -------
    dict
        Marginalized sigma per free parameter, internal units; inf on a null direction.
    """
    return combined_forecast([result], free_names, diag=diag, conditional=conditional, prior_sigma=prior_sigma)


def _combined_system(results: list[dict], n_f: int) -> tuple[int, list]:
    """Return the combined stacked design shared by combined_forecast and posteriors.mock_recovery.

    Global parameter layout: [free..., shared lnR0, per-mode per-segment offsets...].

    Every segment gets its own offset, segment 0 included: lnR0 is a
    physical derivative, not a constant in wavelength, so it never stands
    in for an offset; any exact redundancy between rows is what the
    rank-aware _marg_sigmas handles.

    Returns ``(n_tot, [(Jg, r), ...])`` with one augmented Jacobian
    (n_tot, n_bins) per result, in input order. Keeping this in ONE place is
    what guarantees the recovery offsets are consistent with the
    marginalized sigmas -- never re-derive the layout elsewhere.
    """
    segs = [np.asarray(r["seg"], int) for r in results]
    seg_counts = [int(seg.max()) + 1 if seg.size else 1 for seg in segs]
    n_tot = n_f + 1 + sum(seg_counts)  # free + lnR0 + offsets
    out = []
    col = n_f + 1
    for r, seg, n_seg in zip(results, segs, seg_counts, strict=True):
        J = np.asarray(r["jac_bins"])  # rows: free..., lnR0
        Jg = np.zeros((n_tot, J.shape[1]))
        Jg[:n_f] = J[:n_f]
        Jg[n_f] = J[n_f]  # shared lnR0
        for s_id in range(n_seg):  # this mode's per-segment offsets
            Jg[col + s_id] = (seg == s_id).astype(float)
        col += n_seg
        out.append((Jg, r))
    return n_tot, out


def combined_forecast(
    results: list[dict],
    free_names: list[str],
    diag: dict | None = None,
    conditional: dict | None = None,
    prior_sigma: dict[str, float] | None = None,
) -> dict:
    """Return the marginalized sigmas of all modes fitted jointly.

    Shared free parameters + shared lnR0 + one depth offset per detector segment (NRS1/NRS2 counted separately for
    the two-detector gratings), all marginalized. Noise is block-diagonal across modes (diagonal sigma; no cross-mode
    noise correlation is modeled).

    Parameters
    ----------
    results : list of dict
        Evaluated modes, each as in mode_forecast.
    free_names : list of str
        The free parameters, in row order.
    diag : dict or None
        Receives rank, dimension, condition number and whitened eigenvalues (_marg_sigmas).
    conditional : dict or None
        Receives the conditional sigmas (others fixed) from the same Fisher matrix.
    prior_sigma : dict or None
        Gaussian prior sigma of every free parameter, internal units (uniform_prior_sigma); lnR0 and the offsets stay
        free. None or empty: no priors. ``diag`` describes the data alone.

    Returns
    -------
    dict
        Marginalized sigma per free parameter, internal units; inf on a null direction.
    """
    n_f = len(free_names)
    n_tot, system = _combined_system(results, n_f)
    F = np.zeros((n_tot, n_tot))
    for Jg, r in system:
        F += _fisher(Jg, r)
    sig, cond = _marg_sigmas(F, n_f, diag=diag), _conditional_sigmas(F, n_f)
    if prior_sigma:
        sd = _prior_vector(prior_sigma, free_names)
        cov, _ = _invert_with_priors(F, sd)
        sig, cond = np.sqrt(np.diag(cov)), 1.0 / np.sqrt(cond**-2.0 + sd**-2.0)
    if conditional is not None:
        conditional.update(dict(zip(free_names, cond, strict=True)))
    return dict(zip(free_names, sig, strict=True))


def transits_to_target(
    result: dict,
    free_names: list[str],
    gp: str,
    target_display: float,
    co_eval: float | None = None,
    prior_sigma: dict[str, float] | None = None,
) -> dict:
    """Return the smallest transit count at which the display-unit forecast on ``gp`` reaches ``target_display``.

    The systematic floor is respected.

    Returns dict(n, reachable, sig_inf); ``sig_inf`` is the infinite-transit
    (floor-only) limit in display units, evaluated only when every bin
    carries a positive floor. The forecast is monotone in N (diagonal
    noise), so a target below sig_inf then short-circuits to unreachable.
    With no floor set anywhere sig_inf is 0.0, or inf when ``gp`` is a null
    direction of the Fisher matrix (unconstrained at every N); with a mixed
    floor (some bins at 0 ppm), or no floor and only a prior holding ``gp``, it
    is nan and only the N_TRANSITS_CAP scan decides. ``prior_sigma`` is
    combined_forecast's: the priors stay fixed while the data grow with N.
    Unreachable without a positive finite sig_inf means the target needs
    more than N_TRANSITS_CAP transits.
    """
    from . import detect as _detect  # local import: fisher stays numpy-only otherwise

    def _sig_with(sigma: np.ndarray) -> float:
        r2 = dict(result)
        r2["sigma"] = sigma
        return display_sigma(gp, mode_forecast(r2, free_names, prior_sigma=prior_sigma)[gp], co_eval=co_eval)

    _floor = np.asarray(result["floor"])
    if not _detect.has_floor(result):
        # no floor: precision improves without bound, so the limit is 0.0 --
        # unless gp is a null direction, which stays null at every N (inf;
        # the whitened rank decision is invariant under the uniform
        # rescaling of a no-floor sigma_N)
        if np.isfinite(mode_forecast(result, free_names)[gp]):
            sig_inf = 0.0
        else:
            sig_inf = float("nan") if np.isfinite(_sig_with(result["sigma"])) else float("inf")
    elif np.all(_floor > 0.0):
        sig_inf = _sig_with(_floor)
        if not np.isfinite(sig_inf):
            # a null direction at the floor stays null at every finite N
            return dict(n=None, reachable=False, sig_inf=sig_inf)
    else:
        # mixed floor (some bins at 0 ppm): a clipped zero bin would weigh
        # 1e60 and collapse the whitened rank; report nan and let the
        # bounded scan decide
        sig_inf = float("nan")
    if target_display < sig_inf:
        return dict(n=None, reachable=False, sig_inf=sig_inf)
    for n in range(1, _detect.N_TRANSITS_CAP + 1):
        if _sig_with(_detect.sigma_at_transits(result, n)) <= target_display:
            return dict(n=n, reachable=True, sig_inf=sig_inf)
    return dict(n=None, reachable=False, sig_inf=sig_inf)
