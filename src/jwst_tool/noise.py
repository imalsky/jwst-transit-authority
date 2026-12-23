"""Host-side noise interface: subprocess to the Pandeia worker + transit-depth error math.

Method and contract: docs/noise_and_binning.md, section `noise`.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import logging
import math
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from . import binning, instruments as ins, proc as proc_mod
from .model_defs import NOISE_INFLATION_DEFAULT, SAT_LIMIT_DEFAULT

if TYPE_CHECKING:
    from jwst_tool.tool_types import Log

_BACKEND_FINGERPRINT: dict | None = None

# The production Pandeia-worker version: part of every noise-cache key AND
# the identity the parity gate (validation/parity/scripts/parity_gate.py) requires
# of a committed artifact. Bump whenever a MEASURED pandeia_worker.py output
# changes; a bump without a fresh parity run fails the gate test. Wording-only
# worker changes do NOT bump: no number moves, so every cached entry stays
# right, while a bump discards them all and invalidates the parity artifact.
WORKER_VERSION = 12

# Hard wall-clock cap on ONE worker invocation. A worker that hangs silently
# (no output, no exit) holds a run slot forever, because the stdout loop and
# proc.wait() below are both unbounded. SOSS is ~600 s of CPU locally and the
# Space is ~4.5x slower, so an hour is well clear of a legitimate run.
PANDEIA_WALL_CAP_S = 3600.0


def backend_fingerprint() -> dict:
    """Pandeia backend identity in every cache key (queried once per process).

    The engine version from the backend python, the refdata and PSF names and version files, the backend token and
    release, and the CDBS/PHOENIX identity. ``engine_version`` is "unavailable" (still cache-key-stable) when the
    env is missing -- _run_worker raises loudly on an actual run attempt.
    """
    global _BACKEND_FINGERPRINT  # noqa: PLW0603  (a documented per-process cache)
    if _BACKEND_FINGERPRINT is not None:
        return _BACKEND_FINGERPRINT
    engine = "unavailable"
    # a missing backend keeps the fingerprint "unavailable" (stable cache
    # key); the failure belongs at RUN time, not while building a key
    py = Path(ins.PANDEIA_PYTHON) if ins.PANDEIA_PYTHON else None
    if py is not None and py.exists():
        # A backend that EXISTS but cannot be probed must not be fingerprinted
        # "unavailable": that key would serve cached noise against an unknown
        # engine. Only a missing backend keeps the stable placeholder.
        try:
            r = subprocess.run(
                [str(py), "-c", "import pandeia.engine; print(pandeia.engine.__version__)"],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as e:
            raise RuntimeError(
                f"Pandeia backend probe failed at {py}: {type(e).__name__}: {e}. "
                "Fix the backend before running; its identity is part of every "
                "noise-cache key."
            ) from e
        if r.returncode != 0 or not r.stdout.strip():
            raise RuntimeError(f"Pandeia backend probe failed at {py} (rc {r.returncode}): {r.stderr.strip()[-400:]}")
        engine = r.stdout.strip().splitlines()[-1]
    refver = []
    # refdata identifies itself via VERSION_DATA, the PSF library via
    # VERSION_PSF; a VERSION_PSF file inside a refdata tree is a misplaced
    # PSF marker and never authenticates it
    for root, name in ((ins.PANDEIA_REFDATA, "VERSION_DATA"), (ins.PANDEIA_PSF_DIR, "VERSION_PSF")):
        f = Path(root) / name
        if f.exists():
            refver.append(f"{name}:{hashlib.sha1(f.read_bytes()).hexdigest()[:12]}")
    ref = Path(ins.PANDEIA_REFDATA)
    # CDBS identity: the PHOENIX grid is a machine-specific symlink and a
    # repointed tree changes every result, so the resolved real path + the
    # catalog's (size, mtime_ns) must key the cache (cheap; no gigabyte
    # hashing)
    cdbs_id = []
    cdbs = Path(ins.PYSYN_CDBS)
    phx = cdbs / "grid" / "phoenix"
    if phx.exists():
        real = phx.resolve()
        cdbs_id.append(f"phoenix:{real}")
        cat = real / "catalog.fits"
        if cat.is_file():
            st = cat.stat()
            cdbs_id.append(f"catalog:{st.st_size}:{st.st_mtime_ns}")
    _BACKEND_FINGERPRINT = {
        "engine_version": engine,
        "refdata_name": ref.name,
        # PSF tree identity is a FIRST-CLASS key: a mixed PSF release changes
        # the extracted flux and noise (the worker also refuses a mismatch)
        "psf_name": Path(ins.PANDEIA_PSF_DIR).name,
        "backend_token": ins.JWST_TOOL_BACKEND,
        "backend_release": ins.BACKEND_RELEASE,
        "refdata_version_files": sorted(refver),
        "cdbs_identity": cdbs_id,
    }
    return _BACKEND_FINGERPRINT


def _checked_ngroup(mode_key: str, ngroup: int) -> int:
    """Return a user-set group count inside the mode's own range, or refuse it."""
    m = ins.MODES[mode_key]
    n = int(ngroup)
    if n != ngroup or not m["ngroup_min"] <= n <= m["ngroup_max"]:
        raise ValueError(
            f"{mode_key}: {ngroup!r} groups per integration is not a whole number from {m['ngroup_min']} to "
            f"{m['ngroup_max']}, the range of this mode's readout. Give a value in it, or leave it out to let the tool "
            "take the longest ramp below the saturation limit."
        )
    return n


def noise_job(
    star: dict,
    mode_keys: list[str],
    sat_limit: float = SAT_LIMIT_DEFAULT,
    ngroups: dict[str, int] | None = None,
) -> dict:
    """Return the worker job for a star and modes; every field joins the cache key.

    Parameters
    ----------
    star : dict
        ``teff`` (K), ``log_g`` (log10 cm s^-2), ``metallicity`` (dex), ``ks_mag`` (mag).
    mode_keys : list of str
        Keys of ``instruments.MODES``.
    sat_limit : float
        Fraction of the detector's saturation level a ramp may reach, in (0, 1].
    ngroups : dict of {str: int} or None
        Groups per integration by mode key. A mode it leaves out takes the longest ramp whose brightest pixel stays
        below ``sat_limit``; a mode it names is run as told, and its fully saturated pixels are dropped.

    Returns
    -------
    dict
        The worker job.

    Raises
    ------
    ValueError
        If a star value is not finite, T_eff is not positive, ``sat_limit`` is not in (0, 1], or a group count is
        outside its mode's range.
    """
    star_values = {k: float(star[k]) for k in ("teff", "log_g", "metallicity", "ks_mag")}
    if not all(math.isfinite(v) for v in star_values.values()) or star_values["teff"] <= 0:
        raise ValueError(f"noise_job: star {star_values} must be finite with teff > 0 K; give the star's real values.")
    if not 0.0 < float(sat_limit) <= 1.0:
        raise ValueError(
            f"sat_limit={sat_limit!r} is outside (0, 1]: it is the fraction of the detector's saturation level a ramp "
            "may reach. Give a value in (0, 1]; the sidebar offers 0.5 to 0.95."
        )
    modes = []
    for key in mode_keys:
        m = ins.MODES[key]
        modes.append(
            {
                "key": key,
                "instrument": m["instrument"],
                "mode": m["mode"],
                "config": m["config"],
                "strategy": m["strategy"],
                "background": m["background"],
                "background_level": m["background_level"],
                "ngroup_min": m["ngroup_min"],
                "ngroup_max": m["ngroup_max"],
            }
        )
        if ngroups and key in ngroups:  # only then, so an automatic ramp keeps its cache key
            modes[-1]["ngroup"] = _checked_ngroup(key, ngroups[key])
    return {
        "refdata": ins.PANDEIA_REFDATA,
        "cdbs": ins.PYSYN_CDBS,
        # the split-layout PSF library is part of the cache key; the worker
        # refuses an empty psf_dir
        "psf_dir": ins.PANDEIA_PSF_DIR,
        "backend": backend_fingerprint(),
        "star": star_values,
        "sat_limit": float(sat_limit),
        "modes": modes,
        "worker_version": WORKER_VERSION,  # cache-buster; see the constant
    }


def job_key(job: dict) -> str:
    """Return the hash of a worker job."""
    return hashlib.sha1(json.dumps(job, sort_keys=True).encode()).hexdigest()[:16]


def _mode_key(star: dict, mode_key: str, sat_limit: float, ngroups: dict[str, int] | None = None) -> str:
    """Per-mode cache identity.

    The single-mode job's key, so it embeds the star, the mode's full submitted configuration, sat_limit, the
    backend fingerprint, and WORKER_VERSION -- everything that changes the result.
    """
    return job_key(noise_job(star, [mode_key], sat_limit=sat_limit, ngroups=ngroups))


def _read_cached_json(path: Path) -> dict | None:
    """Return parsed cache entry, or None when absent.

    An entry that exists but does not parse (torn write from a killed writer) is quarantined to
    ``<name>.corrupt-<t>`` and treated as a miss, so one damaged file cannot poison its key for every later run.
    """
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        quarantine = path.with_name(f"{path.name}.corrupt-{int(time.time())}")
        with contextlib.suppress(OSError):  # a concurrent reader may have moved it
            path.rename(quarantine)
        logging.getLogger(__name__).warning(
            "[cache] %s unreadable (%r); quarantined -> %s, treating as a cache miss", path.name, e, quarantine.name
        )
        return None


def missing_modes(
    star: dict,
    mode_keys: list[str],
    sat_limit: float = SAT_LIMIT_DEFAULT,
    ngroups: dict[str, int] | None = None,
) -> list[str]:
    """Return the subset of ``mode_keys`` with no READABLE per-mode cache entry (in order).

    Probes readability, not bare existence, quarantining unreadable entries -- so this and ``run_modes`` agree on
    what is missing.
    """
    return [
        k
        for k in mode_keys
        if _read_cached_json(ins.NOISE_CACHE / f"{_mode_key(star, k, sat_limit, ngroups)}.json") is None
    ]


def run_modes(
    star: dict,
    mode_keys: list[str],
    sat_limit: float = SAT_LIMIT_DEFAULT,
    progress: Log | None = None,
    launch: bool = True,
    ngroups: dict[str, int] | None = None,
) -> dict | None:
    """Run the production ETC path: per-mode cache, one worker batch.

    Each mode is cached under its own single-mode job key, so a run computes
    ONLY the modes it needs and a later selection change costs exactly the
    newly added modes. Computing every registry mode on the first run instead
    makes the default run ~2.5x slower than its three-mode selection
    requires.
    All cache misses go to the worker in ONE batch job (one subprocess, one
    pandeia import), and the result is split back into per-mode files.
    Returns {mode_key: payload, "__provenance__": {...}} like the worker.
    ``launch=False`` returns None instead of starting the worker when any
    mode is not cached: the caller that holds no run-limiter slot uses it,
    so a cache entry that vanished since ``missing_modes`` never launches
    Pandeia outside the limiter.
    ``ngroups`` sets a mode's groups per integration, as in ``noise_job``.
    """
    out: dict = {}
    todo = []
    for k in mode_keys:
        cached = _read_cached_json(ins.NOISE_CACHE / f"{_mode_key(star, k, sat_limit, ngroups)}.json")
        if cached is None:
            todo.append(k)
            continue
        out[k] = cached[k]
        out.setdefault("__provenance__", cached["__provenance__"])
    if todo and not launch:
        return None
    if todo:
        result = _run_worker(noise_job(star, todo, sat_limit=sat_limit, ngroups=ngroups), progress)
        prov = result["__provenance__"]
        for k in todo:
            out[k] = result[k]
            # A per-mode pandeia failure comes back as {"error": traceback}.
            # Caching it would serve that failure forever; let it recompute.
            if isinstance(result[k], dict) and "error" in result[k]:
                continue
            single = {k: result[k], "__provenance__": prov}
            ins.atomic_write(
                ins.NOISE_CACHE / f"{_mode_key(star, k, sat_limit, ngroups)}.json",
                lambda fh, s=single: fh.write(json.dumps(s).encode()),  # type: ignore[misc]  # the default binds the loop value
            )
        out["__provenance__"] = prov
    return out


def run_pandeia(job: dict, progress: Log | None = None) -> dict:
    """Run the worker on a whole job (or return the whole-job cached result).

    The parity harness's path: its artifact identity is the complete job.
    The GUI uses ``run_modes`` (per-mode cache) instead.
    ``progress``: optional callable(str) receiving worker stdout lines live.
    Raises RuntimeError (loudly, with stderr) if the worker process itself dies;
    per-mode pandeia failures come back as {"error": traceback} entries.
    """
    cache = ins.NOISE_CACHE / f"{job_key(job)}.json"
    cached = _read_cached_json(cache)
    if cached is not None:
        return cached
    result = _run_worker(job, progress)
    # a per-mode failure cached with the job would be served forever (the
    # same rule as run_modes)
    if not any(isinstance(v, dict) and "error" in v for v in result.values()):
        ins.atomic_write(cache, lambda fh: fh.write(json.dumps(result).encode()))
    return result


def _run_worker(job: dict, progress: Log | None = None) -> dict:
    """Run pandeia_worker.py on ``job`` in the backend env; no caching."""
    ins.NOISE_CACHE.mkdir(parents=True, exist_ok=True)
    py = Path(ins.require_pandeia_python())
    if not py.exists():
        raise RuntimeError(
            f"Pandeia backend python not found at {py} (the '{ins.JWST_TOOL_BACKEND}' "
            f"backend: {ins.BACKEND_STATUS}). The noise model cannot run without it; "
            "set JWST_TOOL_PANDEIA_PYTHON to a python with the matching pandeia.engine."
        )

    # unique per invocation: job-keyed names are SHARED between concurrent
    # identical jobs -- one parent would read the out file while the other's
    # worker is still writing it
    token = uuid.uuid4().hex[:8]
    in_json = ins.NOISE_CACHE / f"{job_key(job)}.{token}.job.json"
    out_json = ins.NOISE_CACHE / f"{job_key(job)}.{token}.out.json"
    in_json.write_text(json.dumps(job))
    worker = ins.TOOL_DIR / "pandeia_worker.py"

    try:
        proc = subprocess.Popen(
            [str(py), str(worker), str(in_json), str(out_json)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        # drain stderr on a thread while streaming stdout: reading only stdout
        # deadlocks once the worker fills the ~64 KB stderr pipe buffer
        err_buf = io.StringIO()
        t_err = threading.Thread(target=lambda: err_buf.write(proc.stderr.read()), daemon=True)  # type: ignore[union-attr]  # opened with PIPE
        t_err.start()
        # ``progress`` can raise Streamlit's cancel exception (a BaseException);
        # the worker must not outlive the run that started it
        with proc_mod.terminating(proc):
            killer = threading.Timer(PANDEIA_WALL_CAP_S, proc.kill)
            killer.start()
            try:
                for line in proc.stdout:  # type: ignore[union-attr]  # opened with PIPE
                    if progress:
                        progress(line.rstrip())
                proc.wait()
            finally:
                killer.cancel()
        t_err.join(timeout=30)
        if not t_err.is_alive():
            proc.stderr.close()  # type: ignore[union-attr]  # opened with PIPE
        if proc.returncode != 0 or not out_json.exists():
            err = err_buf.getvalue()
            raise RuntimeError(f"pandeia worker failed (rc={proc.returncode}):\n{err[-3000:]}")

        return json.loads(out_json.read_text())
    finally:
        in_json.unlink(missing_ok=True)
        out_json.unlink(missing_ok=True)


def make_bins(wl_lo: float, wl_hi: float, R: float) -> np.ndarray:
    """Return log-spaced bin edges at resolving power ``R`` over [wl_lo, wl_hi].

    Parameters
    ----------
    wl_lo : float
        Short edge, um.
    wl_hi : float
        Long edge, um.
    R : float
        Resolving power of the bins.

    Returns
    -------
    ndarray [n_bins + 1]
        Bin edges, um.

    Raises
    ------
    ValueError
        An edge or ``R`` is non-finite or out of order.
    """
    if not (np.isfinite(wl_lo) and np.isfinite(wl_hi) and 0.0 < wl_lo < wl_hi):
        raise ValueError(f"make_bins: need finite 0 < wl_lo < wl_hi, got [{wl_lo!r}, {wl_hi!r}]")
    if not (np.isfinite(R) and R > 0.0):
        raise ValueError(f"make_bins: resolving power must be finite and > 0, got {R!r}")
    n = max(2, int(np.ceil(np.log(wl_hi / wl_lo) * R)))
    return np.geomspace(wl_lo, wl_hi, n + 1)


def resolve_floor(wl_um: np.ndarray, floor_spec: float | np.ndarray | None) -> np.ndarray:
    """Evaluate the PandExo-compatible minimum noise floor on the final bin wavelengths.

    Applied downstream as sigma_final = max(sigma_random, floor): a hard minimum, never quadrature, never rescaled by
    the binning R.

    Parameters
    ----------
    wl_um : ndarray [n_bins]
        Final bin wavelengths, um.
    floor_spec : float, ndarray [n, 2] or None
        None for no floor; a constant floor, ppm; or [wavelength_um, floor_ppm] rows, linearly interpolated with
        constant edge extension.

    Returns
    -------
    ndarray [n_bins]
        The floor as a fractional depth.

    Raises
    ------
    ValueError
        A value is non-finite or negative, the table is misshapen, or it repeats a wavelength.
    """
    wl = np.asarray(wl_um, float)
    if floor_spec is None:
        return np.zeros(wl.size)
    spec = np.asarray(floor_spec, float)
    if spec.ndim == 0:
        val = float(spec)
        if not np.isfinite(val) or val < 0.0:
            raise ValueError(f"constant noise floor must be a finite value >= 0 ppm, got {val!r}")
        return np.full(wl.size, val * 1e-6)
    if spec.ndim != 2 or spec.shape[1] != 2 or spec.shape[0] < 2:
        raise ValueError(
            "wavelength-dependent noise floor must be an (n>=2, 2) array of "
            f"[wavelength_um, floor_ppm] rows, got shape {spec.shape}"
        )
    if not np.all(np.isfinite(spec)):
        raise ValueError("noise-floor table contains non-finite values")
    order = np.argsort(spec[:, 0], kind="stable")
    w, f = spec[order, 0], spec[order, 1]
    if np.any(f < 0.0):
        raise ValueError("noise-floor table contains negative floor values")
    if np.any(np.diff(w) == 0.0):
        raise ValueError(
            "noise-floor table contains duplicate wavelengths -- resolve them explicitly before passing the table"
        )
    return np.interp(wl, w, f, left=f[0], right=f[-1]) * 1e-6


def n_transits_int(n_transits: int) -> int:
    """Return a positive-INTEGER transit count, or a loud error.

    ONE definition for the whole stack (detect.py calls it too): a
    fractional count has no meaning and must never be silently floored.
    """
    n = int(n_transits)
    if n < 1 or n != n_transits:
        raise ValueError(f"n_transits must be a positive integer, got {n_transits!r}")
    return n


def pixel_depth_variance(mode_result: dict, t_in_s: float, t_out_s: float, n_transits: int) -> np.ndarray:
    """Return the per-native-pixel transit-depth variance (box-depth approximation).

    var = (sigma_1int/flux)^2 (1/n_in + 1/n_out) / n_transits, with the integration counts from the mode's measured
    cycle time. Neglects ingress/egress, limb darkening, and depth-detrending covariance.

    Symmetric in/out approximation: the out-of-transit flux and sigma stand in for both terms. This is conservative
    and the excess grows with depth (~3d/4 for equal baselines, not d/2: +0.76% at d=1%, +8.2% at 10%; d/2 to d for
    unequal baselines). It stays model-independent so one measurement operator bins noise and model; separate in/out
    propagation would change results (notes "Measurement operator, LSF, noise, ramps, registry").

    Parameters
    ----------
    mode_result : dict
        A worker mode result: ``flux`` [n_pix] e-/s, ``noise_1int`` [n_pix] e-/s, ``t_cycle_s`` s.
    t_in_s : float
        In-transit time per event, s.
    t_out_s : float
        Out-of-transit time per event, s.
    n_transits : int
        Number of events, a positive integer.

    Returns
    -------
    ndarray [n_pix]
        Depth variance per pixel, fractional depth squared.

    Raises
    ------
    ValueError
        An input is non-finite, non-positive or misshapen, or a window is shorter than one integration cycle.
    """
    flux = np.asarray(mode_result["flux"], float)
    noise = np.asarray(mode_result["noise_1int"], float)
    t_cycle = float(mode_result["t_cycle_s"])
    # fail fast on inputs the worker normally guarantees but the public API
    # does not: NaN/zero flux or cycle time would propagate silently
    if not (np.isfinite(t_cycle) and t_cycle > 0.0):
        raise ValueError(f"t_cycle_s must be finite and > 0, got {t_cycle!r}")
    if not (np.isfinite(t_in_s) and t_in_s > 0.0 and np.isfinite(t_out_s) and t_out_s > 0.0):
        raise ValueError(f"observation windows must be finite and > 0, got t_in_s={t_in_s!r}, t_out_s={t_out_s!r}")
    if flux.size == 0 or not np.all(np.isfinite(flux)) or np.any(flux <= 0.0):
        raise ValueError(
            "extracted flux must be non-empty, finite and > 0 "
            "(the worker drops unusable pixels; do not pass raw "
            "grids with NaN/zero flux here)"
        )
    if noise.shape != flux.shape or not np.all(np.isfinite(noise)) or np.any(noise < 0.0):
        raise ValueError("noise_1int must match flux's shape and be finite and >= 0")
    # int() floors to whole integrations (conservative); a window shorter
    # than one cycle yields NO usable integration -- never pretend one fits
    n_in = int(t_in_s / t_cycle)
    n_out = int(t_out_s / t_cycle)
    if n_in < 1 or n_out < 1:
        raise ValueError(
            f"observation window shorter than one integration cycle "
            f"(t_cycle={t_cycle:.1f} s, in-transit {t_in_s:.1f} s -> {n_in} "
            f"integrations, out-of-transit {t_out_s:.1f} s -> {n_out}): "
            "this mode cannot produce a usable depth measurement as configured"
        )
    n_tr = n_transits_int(n_transits)
    return (noise / flux) ** 2 * (1.0 / n_in + 1.0 / n_out) / n_tr


def depth_error_bins(
    mode_result: dict,
    edges: np.ndarray,
    t_in_s: float,
    t_out_s: float,
    n_transits: int,
    floor_spec: float | np.ndarray | None,
    op: dict | None = None,
    noise_inflation: float = NOISE_INFLATION_DEFAULT,
) -> dict:
    """Return the per-bin transit-depth sigma of a worker mode result.

    Order of operations matches PandExo: (1) random variance, (2) binned in count space, (3) transits combined,
    (4) floor on the final bin wavelengths, (5) sigma = max(sigma_random, floor).

    Parameters
    ----------
    mode_result : dict
        A worker mode result (``wl`` um, ``flux`` e-/s, ``noise_1int`` e-/s, ``t_cycle_s`` s).
    edges : ndarray [n_bins + 1]
        Final bin edges, um; used only when ``op`` is None.
    t_in_s : float
        In-transit time per event, s.
    t_out_s : float
        Out-of-transit time per event, s.
    n_transits : int
        Number of events, a positive integer.
    floor_spec : float, ndarray [n, 2] or None
        The minimum floor (resolve_floor); required, never defaulted.
    op : dict or None
        The mode's measurement operator (binning.build_operator): pass the same one that bins the model. None builds
        it from the pixel grid alone (noise-only use).
    noise_inflation : float
        Factor on the random sigma; it averages down with transits, unlike the floor.

    Returns
    -------
    dict
        ``wl_center`` [n_keep] um, ``sigma`` [n_keep] fractional depth, ``n_pix`` [n_keep], ``var_phot`` [n_keep]
        the random bin variance at ``n_transits`` (scales as 1/N, inflation included), ``floor`` [n_keep]
        (N-independent), ``n_transits``. The two components let callers extrapolate to other transit counts.

    Raises
    ------
    ValueError
        ``noise_inflation`` is not finite and positive.
    """
    ninf = float(noise_inflation)
    if not (np.isfinite(ninf) and ninf > 0.0):
        # squared below: a negative factor would silently act like its
        # absolute value, and 0/NaN would zero/poison the sigma
        raise ValueError(f"noise_inflation must be finite and > 0, got {noise_inflation!r}")
    if op is None:
        op = binning.build_operator(np.asarray(mode_result["wl"]), np.asarray(mode_result["flux"]), edges)
    var_pix = pixel_depth_variance(mode_result, t_in_s, t_out_s, n_transits)
    var_phot = binning.bin_variance(op, var_pix) * ninf**2
    floor = resolve_floor(op["wl_center"], floor_spec)
    sigma = np.maximum(np.sqrt(var_phot), floor)
    return dict(
        wl_center=op["wl_center"],
        sigma=sigma,
        n_pix=op["n_pix"],
        var_phot=var_phot,
        floor=floor,
        n_transits=n_transits_int(n_transits),
    )
