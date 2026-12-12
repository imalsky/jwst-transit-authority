#!/usr/bin/env bash
# Space entrypoint. Preferred layout (HF volumes API): the dataset repo
# is mounted READ-ONLY at /srv/hub-data and a writable bucket volume at /data
# holds caches + anything the engines insist on writing. Fallback: seed /data
# from the dataset repo via bootstrap_data.py (needs HF_TOKEN) when no
# dataset mount exists.
set -euo pipefail

# Writable state root: the bucket volume at /data when present, else
# container disk (ephemeral -- caches lost on restart, everything works).
STATE=/data
if [ ! -d /data ] || ! touch /data/.rwtest 2>/dev/null; then
    STATE=/tmp/state
    echo "[entrypoint] WARNING: no writable /data volume; caches are" \
         "EPHEMERAL (lost on restart/rebuild)"
fi
rm -f /data/.rwtest 2>/dev/null || true
mkdir -p "$STATE/output" "$STATE/home" "$STATE/cwd"
export JWST_TOOL_OUTPUT_DIR="$STATE/output"
export HOME="$STATE/home"
# Persist numba-compiled kernels across restarts/rebuilds; radis (under
# exojax) jit-compiles on first use. Stale entries miss harmlessly via
# numba's own code hashing.
mkdir -p "$STATE/numba_cache"
export NUMBA_CACHE_DIR="$STATE/numba_cache"

# The ExoMolOP k-tables are read straight off the read-only dataset mount
# (see the exomolop block below). HDF5 >= 1.10 takes an advisory lock even on
# a read-only open, and a mount that does not implement locking answers with
# "unable to lock file", which would fail every model build. Nothing in this
# container ever WRITES an HDF5 file, so turning the lock off is safe here and
# is the documented override for exactly this case.
export HDF5_USE_FILE_LOCKING=FALSE

if [ -d /srv/hub-data/jwst-data ]; then
    echo "[entrypoint] dataset volume found at /srv/hub-data (no download)"
    # jwst-data is a pure READ consumer (cdbs/refdata/PSFs): serve it
    # straight from the read-only mount.
    export JWST_TOOL_DATA_DIR=/srv/hub-data/jwst-data
    # the engine's data tree must be WRITABLE (exojax writes CIA caches
    # beside its inputs). Sync the mount to the bucket (~360 MB
    # once); cp -au makes later boots a cheap stat pass that also picks up
    # dataset files that landed AFTER an earlier partial sync (the mount
    # live-updates as commits land). A sync killed mid-file leaves a short
    # file with a fresh mtime, which -u would trust forever: the marker
    # below survives such a kill, and the next boot recopies everything.
    echo "[entrypoint] syncing retrieval-data to writable storage ..."
    mkdir -p "$STATE/retrieval-data"
    SYNC_MARK="$STATE/.retrieval-sync-incomplete"
    cp_flags=(-au)
    if [ -e "$SYNC_MARK" ]; then
        # a killed copy leaves finished sub-directories at the mount's read-only modes,
        # and cp cannot remove files from them
        chmod -R u+wX "$STATE/retrieval-data"
        cp_flags=(-a --remove-destination)
    fi
    touch "$SYNC_MARK"
    for entry in /srv/hub-data/retrieval-data/*; do
        [ -e "$entry" ] || continue          # unmatched glob
        name="$(basename "$entry")"
        if [ "$name" = "exomolop" ]; then continue; fi
        cp "${cp_flags[@]}" "$entry" "$STATE/retrieval-data/"
        # cp -a preserves the mount's read-only modes -- restore owner-write
        # (exojax writes its CIA caches beside the inputs).
        chmod -R u+wX "$STATE/retrieval-data/$name"
    done
    rm -f "$SYNC_MARK"
    # The ExoMolOP k-tables are the one tree that is NOT copied: 4.3 GB of
    # pure-read HDF5 (h5py opens them "r"; nothing in the engine writes
    # there), so they are symlinked straight off the read-only mount.
    # Copying them would pay for the same bytes twice -- once in the dataset
    # repo, once in the bucket -- and add minutes to every cold boot.
    if [ -d /srv/hub-data/retrieval-data/exomolop ]; then
        rm -rf "$STATE/retrieval-data/exomolop"   # drop an older boot's copy
        ln -s /srv/hub-data/retrieval-data/exomolop \
              "$STATE/retrieval-data/exomolop"
        echo "[entrypoint] exomolop k-tables served from the read-only mount"
    else
        echo "[entrypoint] WARNING: no exomolop/ in the dataset volume --" \
             "the gas opacity has no tables and every model step" \
             "will stop with an error (upload them: deploy/hf-space/" \
             "upload_data.sh, or see 'jwst-tool data')"
    fi
    # (the dataset folder keeps the name retrieval-data: renaming it would
    # mean re-uploading gigabytes)
    export VULCAN_FORWARD_DATA="$STATE/retrieval-data"
else
    if [ "$STATE" != /data ]; then
        echo "ERROR: no dataset volume at /srv/hub-data and no writable" >&2
        echo "storage at /data. Mount the dataset repo as a volume (Settings ->" >&2
        echo "Storage/Volumes, or HfApi.set_space_volumes) or add a" >&2
        echo "writable volume so bootstrap_data.py can seed it." >&2
        exit 1
    fi
    echo "[entrypoint] no dataset mount -- seeding /data (download path)"
    mkdir -p /data/jwst-data /data/retrieval-data
    python /srv/app/bootstrap_data.py
    export JWST_TOOL_DATA_DIR=/data/jwst-data
    export VULCAN_FORWARD_DATA=/data/retrieval-data
fi

# PICASO reference data (either data root above). picaso opens its continuum
# database with sqlite, which takes POSIX locks that a dataset or bucket mount
# need not support, so the small reference files (about 9 MB) are copied to
# container-local disk on every boot. The correlated-k tables (2.2 GB of
# pure-read HDF5) are not copied: each listed table is symlinked into a
# container-local directory, because picaso globs that directory and loads
# every table it finds, so a table the dataset carries beyond the list must
# never be visible. Both lists are the installed tool's (jwst_tool.datacheck).
# Every listed table must be there: a missing one would silently change the
# climate opacity. Missing data fails closed for PICASO only: the tree is
# removed, so every PICASO run stops with an error, and VULCAN boots and runs
# unaffected. (A failed datacheck import stops the boot here; the app imports
# the same module and could not start either.)
PICASO_DIR="picaso_refdata-$(python -c 'from jwst_tool import datacheck as d; print(d.PICASO_RELEASE)')"
PICASO_SRC="$JWST_TOOL_DATA_DIR/$PICASO_DIR"
PICASO_DST="/tmp/$PICASO_DIR"
PICASO_COPY="$(python -c 'from jwst_tool import datacheck as d
print(*d.PICASO_REFDATA_FILES)')"
PICASO_LINK="$(python -c 'from jwst_tool import datacheck as d
print(*(f"{d.PICASO_CK_DIR}/{n}" for n in d.PICASO_CK_MD5))')"
rm -rf "$PICASO_DST"
picaso_missing=0
for f in $PICASO_COPY; do
    mkdir -p "$PICASO_DST/$(dirname "$f")"
    # plain cp: the copy must not keep the mount's read-only modes
    cp "$PICASO_SRC/$f" "$PICASO_DST/$f" || picaso_missing=$((picaso_missing + 1))
done
for f in $PICASO_LINK; do
    mkdir -p "$PICASO_DST/$(dirname "$f")"
    if [ -f "$PICASO_SRC/$f" ]; then
        ln -s "$PICASO_SRC/$f" "$PICASO_DST/$f"
    else
        echo "[entrypoint] missing $PICASO_SRC/$f"
        picaso_missing=$((picaso_missing + 1))
    fi
done
export JWST_TOOL_PICASO_REFDATA="$PICASO_DST"
if [ "$picaso_missing" -eq 0 ]; then
    echo "[entrypoint] PICASO reference files copied to $PICASO_DST;" \
         "$(echo "$PICASO_LINK" | wc -w) CK tables linked from $PICASO_SRC"
else
    rm -rf "$PICASO_DST"
    echo "[entrypoint] WARNING: $picaso_missing PICASO file(s) missing under" \
         "$PICASO_SRC -- every PICASO run will stop with an error (upload" \
         "them: deploy/hf-space/upload_data.sh)"
fi

# Science-data identity for the model cache. The caches on $STATE outlive every
# restart while the dataset repo can gain a corrected k-table under the same
# filename -- and no model parameter changes with it, so a cached spectrum would
# outlive the data it was computed from. The dataset repo's own commit keys the
# cache instead. It is only ever allowed to be AHEAD of the mount (a partial
# sync then costs a miss, never a stale hit). Unreachable Hub or no token: leave
# it unset, which is the local-tree behaviour and keys nothing.
# shellcheck disable=SC2155  # a failed probe must leave the revision empty, not stop the boot
export JWST_TOOL_DATA_REVISION="$(python - <<'PY' 2>/dev/null || true
import os
from huggingface_hub import HfApi
repo = os.environ.get("DATASET_REPO", "imalsky/vulcan-jwst-tool-data")
print(HfApi().dataset_info(repo).sha or "")
PY
)"
if [ -n "$JWST_TOOL_DATA_REVISION" ]; then
    echo "[entrypoint] model cache keyed to dataset revision ${JWST_TOOL_DATA_REVISION:0:12}"
else
    echo "[entrypoint] WARNING: dataset revision unavailable; the model cache is" \
         "NOT keyed to the science data (a corrected table would be served from" \
         "cache). Set JWST_TOOL_DATA_REVISION by hand after updating the data."
fi

# A writable CWD: the container default is root-owned and the forward
# subprocess inherits CWD from here.
cd "$STATE/cwd"

# Warm the data-status report and the app's imports BEFORE serving. The full
# scan stats thousands of remote-volume files; run in the background, it is
# still unfinished when a visitor arrives in the first minute, and that page
# (finding no cached report) runs the scan a second time behind the GUI. One
# foreground pass costs the boot about a minute and the first visitor
# nothing; the duration is logged so a slow boot can be read off the
# container log.
_t0=$(date +%s)
python - <<'PY' || echo "[entrypoint] WARNING: warm-up failed; the first visitor pays the data scan"
from jwst_tool import datacheck, forward
datacheck.warm_report_cache(base_mols=forward.MOLECULES, extra_mols=forward.EXTRA_MOLECULES)
import matplotlib; matplotlib.use("Agg", force=True)
from streamlit.testing.v1 import AppTest
import jwst_tool, pathlib
at = AppTest.from_file(str(pathlib.Path(jwst_tool.__file__).with_name("app.py")), default_timeout=1800)
at.run()
assert not at.exception, [e.value for e in at.exception]
PY
echo "[entrypoint] warm-up (data report + one headless app pass) took $(( $(date +%s) - _t0 )) s"

# Solve the default run of each engine (VULCAN, then PICASO with its climate
# T-P) in the background, so a visitor who presses Run on the defaults gets a
# cached result instead of a solve of tens of minutes (VULCAN) or hours
# (PICASO). It drives the app as a visitor does (same parameters, so the same
# cache key) and holds one run slot while it computes. The results land in
# the bucket, so only the first boot after a cache key changes pays the
# solves; later boots find them and only re-render.
{ python - <<'PY' || echo "[entrypoint] WARNING: default-run warm-up crashed"
import pathlib, time
import matplotlib; matplotlib.use("Agg", force=True)
from streamlit.testing.v1 import AppTest
import jwst_tool
for engine in ("vulcan", "picaso"):
    t0 = time.time()
    at = AppTest.from_file(str(pathlib.Path(jwst_tool.__file__).with_name("app.py")), default_timeout=600)
    at.run()
    at.selectbox(key="n0_provider").set_value(engine).run()
    [run] = [b for b in at.button if b.label == "Run"]
    run.click().run(timeout=12 * 3600)
    problems = [e.value for e in at.exception] + [e.value for e in at.error]
    if problems or "out" not in at.session_state:
        print(f"[entrypoint] WARNING: default {engine} run failed: {problems}", flush=True)
    else:
        print(f"[entrypoint] default {engine} run cached ({time.time() - t0:.0f} s)", flush=True)
PY
} &

# CORS/XSRF off: required for uploads (T-P tables, noise-floor tables) to
# work behind the Spaces proxy. maxUploadSize caps every upload at 4 MB
# (a real table is a few KB): the bytes land on the billed bucket and are
# parsed in the shared process before any run slot is taken.
exec jwst-tool \
    --server.address=0.0.0.0 \
    --server.port=7860 \
    --server.headless=true \
    --server.maxUploadSize=4 \
    --browser.gatherUsageStats=false \
    --server.enableCORS=false \
    --server.enableXsrfProtection=false
