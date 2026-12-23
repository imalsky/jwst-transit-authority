"""Per-mode noise caching: run_modes computes ONLY the cache
misses, batches them into one worker invocation, and stores each mode under
its own single-mode job key -- so a selection change costs exactly the newly
added modes. The worker is stubbed; no pandeia involved.
"""

from __future__ import annotations

import json

import pytest

from jwst_tool import instruments as ins, noise

STAR = {"teff": 5400.0, "log_g": 4.45, "metallicity": 0.0, "ks_mag": 10.0}


@pytest.fixture
def stub(monkeypatch, tmp_path):
    """Route NOISE_CACHE to tmp and count/record every worker batch."""
    monkeypatch.setattr(ins, "NOISE_CACHE", tmp_path)
    # backend_fingerprint probes the backend env; pin it for key stability
    monkeypatch.setattr(noise, "backend_fingerprint", lambda: {"engine_version": "stub"})
    calls = []

    def fake_worker(job, progress=None):
        keys = [m["key"] for m in job["modes"]]
        calls.append(keys)
        out = {k: {"ngroup": 5, "payload_for": k} for k in keys}
        out["__provenance__"] = {"worker_version": job["worker_version"]}
        return out

    monkeypatch.setattr(noise, "_run_worker", fake_worker)
    return calls


def test_only_missing_modes_go_to_the_worker(stub):
    keys3 = ["nirspec_prism", "nirspec_g395h", "miri_lrs"]
    out = noise.run_modes(STAR, keys3)
    assert stub == [keys3]  # one batch, three modes
    assert all(out[k]["payload_for"] == k for k in keys3)
    assert out["__provenance__"]["worker_version"] == noise.WORKER_VERSION

    # second run: everything cached, worker never invoked
    out2 = noise.run_modes(STAR, keys3)
    assert stub == [keys3]
    assert out2[keys3[0]] == out[keys3[0]]

    # adding one mode costs exactly that mode
    out3 = noise.run_modes(STAR, [*keys3, "niriss_soss"])
    assert stub == [keys3, ["niriss_soss"]]
    assert out3["niriss_soss"]["payload_for"] == "niriss_soss"
    assert out3["nirspec_prism"]["payload_for"] == "nirspec_prism"


def test_missing_modes_reports_the_uncached_subset(stub):
    assert noise.missing_modes(STAR, ["nirspec_prism", "miri_lrs"]) == ["nirspec_prism", "miri_lrs"]
    noise.run_modes(STAR, ["nirspec_prism"])
    assert noise.missing_modes(STAR, ["nirspec_prism", "miri_lrs"]) == ["miri_lrs"]


def test_cache_key_isolates_star_saturation_and_mode(stub):
    """A different star, sat_limit, or mode never hits another's entry."""
    noise.run_modes(STAR, ["nirspec_prism"])
    star2 = dict(STAR, ks_mag=8.0)
    assert noise.missing_modes(star2, ["nirspec_prism"]) == ["nirspec_prism"]
    assert noise.missing_modes(STAR, ["nirspec_prism"], sat_limit=0.7) == ["nirspec_prism"]
    assert noise.missing_modes(STAR, ["nirspec_g395h"]) == ["nirspec_g395h"]
    # a set group count is its own entry, and setting another mode's leaves this one's key alone
    assert noise.missing_modes(STAR, ["nirspec_prism"], ngroups={"nirspec_prism": 5}) == ["nirspec_prism"]
    assert noise.missing_modes(STAR, ["nirspec_prism"], ngroups={"miri_lrs": 20}) == []


def test_per_mode_files_carry_their_own_provenance(stub, tmp_path):
    noise.run_modes(STAR, ["nirspec_prism"])
    files = list(tmp_path.glob("*.json"))
    payloads = [json.loads(f.read_text()) for f in files if "nirspec_prism" in f.read_text()]
    assert payloads and all("__provenance__" in p for p in payloads)


def test_a_failed_mode_is_not_cached(stub, tmp_path, monkeypatch):
    """A per-mode pandeia failure comes back as {"error": ...}. Caching it
    would serve that failure forever, and _read_cached_json only checks that
    the JSON parses.
    """

    def failing_worker(job, progress=None):
        keys = [m["key"] for m in job["modes"]]
        out = {k: ({"error": "boom"} if k == "miri_lrs" else {"ngroup": 5, "payload_for": k}) for k in keys}
        out["__provenance__"] = {"worker_version": job["worker_version"]}
        return out

    monkeypatch.setattr(noise, "_run_worker", failing_worker)
    out = noise.run_modes(STAR, ["nirspec_prism", "miri_lrs"])
    assert "error" in out["miri_lrs"]  # still surfaced to the caller
    # the cache filename is an opaque job key, so read the payloads back
    cached = [json.loads(p.read_text()) for p in tmp_path.glob("*.json")]
    assert [c for c in cached if "nirspec_prism" in c], "the good mode must cache"
    assert not [c for c in cached if "miri_lrs" in c], cached


def test_a_cache_entry_without_its_provenance_is_refused(stub):
    key = "nirspec_prism"
    noise.run_modes(STAR, [key])
    path = next(ins.NOISE_CACHE.iterdir())
    entry = json.loads(path.read_text())
    del entry["__provenance__"]
    path.write_text(json.dumps(entry))
    with pytest.raises(KeyError, match="__provenance__"):
        noise.run_modes(STAR, [key])


@pytest.mark.parametrize(
    ("star", "sat_limit", "match"),
    [
        (STAR, 3.0, r"sat_limit=3.0 is outside \(0, 1\]"),
        (STAR, float("nan"), "sat_limit=nan is outside"),
        (STAR, 0.0, "sat_limit=0.0 is outside"),
        (dict(STAR, teff=float("nan")), 0.8, "must be finite with teff > 0"),
        (dict(STAR, ks_mag=float("inf")), 0.8, "must be finite with teff > 0"),
        (dict(STAR, teff=-5400.0), 0.8, "must be finite with teff > 0"),
    ],
)
def test_the_noise_api_refuses_a_non_physical_star_or_saturation_limit(stub, star, sat_limit, match):
    """Each entry that builds a job checks it, so no cache entry or worker run is made for the input."""
    for call in (noise.noise_job, noise.missing_modes, noise.run_modes):
        with pytest.raises(ValueError, match=match):
            call(star, ["nirspec_prism"], sat_limit=sat_limit)
    assert stub == []


@pytest.mark.parametrize(("mode", "ngroup"), [("miri_lrs", 1), ("nirspec_prism", 0), ("nirspec_prism", 2.5)])
def test_a_group_count_outside_the_readout_is_refused(stub, mode, ngroup):
    """Below the readout's minimum, or not whole: refused before any worker run."""
    with pytest.raises(ValueError, match="groups per integration is not a whole number"):
        noise.run_modes(STAR, [mode], ngroups={mode: ngroup})
    assert stub == []
