#!/usr/bin/env bash
# Run on the Mac. Stages a symlink-dereferenced copy of the two data trees
# (~7.5 GB plus 2.2 GB of optional PICASO tables; the phoenix grid must be
# present, see `jwst-tool fetch`) and uploads them
# to the private HF dataset repo the Space seeds /data from.
#
# Prereqs:
#   pip install -U "huggingface_hub[cli]"
#   hf auth login              (or: huggingface-cli login)
#   dataset repo created at hf.co/new-dataset (private)
#
# Usage:  ./upload_data.sh [staging-dir]     (default ~/Desktop/hf_data_stage)
#   env DATASET_REPO overrides the target (default imalsky/vulcan-jwst-tool-data)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"   # this checkout, whatever it is named
ROOT="$(dirname "$REPO_ROOT")"                    # the workspace holding the sibling repos
STAGE="${1:-$HOME/Desktop/hf_data_stage}"
REPO="${DATASET_REPO:-imalsky/vulcan-jwst-tool-data}"

if command -v hf >/dev/null 2>&1; then HF=hf
elif command -v huggingface-cli >/dev/null 2>&1; then HF=huggingface-cli
else
    echo "ERROR: neither 'hf' nor 'huggingface-cli' on PATH." >&2
    echo "Install with: pip install -U \"huggingface_hub[cli]\"" >&2
    exit 1
fi

if [ ! -e "$REPO_ROOT/data/cdbs/grid/phoenix/catalog.fits" ]; then
    echo "ERROR: phoenix grid missing (no catalog.fits); run jwst-tool fetch" >&2
    exit 1
fi

# Stage per TOP-LEVEL ENTRY, not per tree: a single sentinel file would let a
# stage left over from an earlier run skip everything added to data/ since.
# Known limit: this adds MISSING entries, it does not refresh changed files
# inside an entry already present. Delete the entry (or the stage) to re-copy.
# -RL: follow symlinks so the staged copy is self-contained. An entry is copied
# under a temporary name and renamed when whole, so an interrupted copy is
# redone on the next run, never uploaded half-staged.
stage_tree() {                  # stage_tree <src-dir> <dst-dir> <label> [skip...]
    local src="$1" dst="$2" label="$3" entry base added=0
    shift 3
    local skip=" $* "
    mkdir -p "$dst"
    for entry in "$src"/*; do
        [ -e "$entry" ] || continue          # unmatched glob
        base="$(basename "$entry")"
        case "$skip" in *" $base "*) continue ;; esac   # staged separately, or unused
        if [ ! -e "$dst/$base" ]; then
            echo "Staging $label/$base ..."
            rm -rf "${dst:?}/.staging-$base"
            cp -RL "$entry" "$dst/.staging-$base"
            mv "$dst/.staging-$base" "$dst/$base"
            added=$((added + 1))
        fi
    done
    if [ "$added" -eq 0 ]; then
        echo "$label: already staged, nothing new."
    fi
    return 0
}

echo "Staging jwst-data (first run copies ~7 GB, needs the disk space) ..."
PICASO_DIR="picaso_refdata-$(python3 -c 'from jwst_tool import datacheck as d; print(d.PICASO_RELEASE)')"
stage_tree "$REPO_ROOT/data" "$STAGE/jwst-data" jwst-data "$PICASO_DIR"
# The engine's opacity cache (CIA) lives in the retrieval checkout on the
# maintainer's machine; the dataset folder keeps the name "retrieval-data"
# deliberately, because renaming it would mean re-uploading gigabytes.
# $VULCAN_FORWARD_DATA points at it at boot. The exojax_linelists tree is
# skipped: nothing reads it.
stage_tree "$ROOT/vulcan-retrieval/data" "$STAGE/retrieval-data" retrieval-data \
    exomolop exojax_linelists

# ExoMolOP k-tables are staged SELECTIVELY (~371 MiB each): only the species
# the planner can actually select, so the dataset repo does not carry
# gigabytes the Space never opens. The engine's local tree holds more of them
# than this tool has a molecule table for. The list is read from the INSTALLED
# tool -- never copy it in here, it would rot the moment a molecule is added.
KTABLE_SRC="$ROOT/vulcan-retrieval/data/exomolop"
if [ -d "$KTABLE_SRC" ]; then
    KTABLE_MOLS="$(python3 - <<'PYEOF'
from jwst_tool import forward
print(" ".join(m for m in forward.MOLECULES + forward.EXTRA_MOLECULES
                if m not in forward._NO_EXOMOLOP_TABLE))
PYEOF
)"
    [ -n "$KTABLE_MOLS" ] || { echo "ERROR: empty k-table molecule list" >&2; exit 1; }
    mkdir -p "$STAGE/retrieval-data/exomolop"
    for mol in $KTABLE_MOLS; do
        src="$KTABLE_SRC/$mol.ktable.h5"
        dst="$STAGE/retrieval-data/exomolop/$mol.ktable.h5"
        if [ ! -e "$src" ]; then
            echo "ERROR: no k-table for $mol at $src -- fetch it first:" >&2
            echo "  python -m vulcan_forward.fetch_exomolop --molecules $mol" >&2
            exit 1
        fi
        # Hardlink (instant, no extra disk); the tables are immutable products.
        [ -e "$dst" ] || ln "$src" "$dst" 2>/dev/null || cp -c "$src" "$dst"
    done
    # Provenance must describe what was STAGED, not the maintainer's whole
    # local tree: a wholesale copy lists tables the dataset does not carry,
    # and a check that trusts it passes a molecule the Space cannot open,
    # which then fails at run time.
    KTABLE_MOLS="$KTABLE_MOLS" python3 - "$KTABLE_SRC/provenance.json" \
            "$STAGE/retrieval-data/exomolop/provenance.json" <<'PYEOF'
import json, os, sys
src, dst = sys.argv[1], sys.argv[2]
staged = set(os.environ["KTABLE_MOLS"].split())
full = json.load(open(src))
json.dump({k: v for k, v in full.items() if k in staged},
          open(dst, "w"), indent=1, sort_keys=True)
missing = sorted(staged - set(full))
if missing:
    print(f"WARNING: staged tables with no provenance entry: {missing}",
          file=sys.stderr)
PYEOF
    echo "exomolop: staged $(echo "$KTABLE_MOLS" | wc -w | tr -d ' ') tables."
else
    echo "ERROR: no exomolop/ tree at $KTABLE_SRC -- every model step on the Space" >&2
    echo "       would stop with an error. Refusing to stage a k-table-less dataset." >&2
    exit 1
fi

# PICASO reference data, staged SELECTIVELY: only the files the INSTALLED
# tool's datacheck lists (the four reference files picaso's climate path reads
# and the 36 correlated-k tables, ~2.2 GB), not the whole local reference
# tree. PICASO is optional: with no local tree this warns and stages nothing,
# so a VULCAN-only upload goes ahead. A present tree must be complete. Missing
# files are added; then EVERY staged file is checked against datacheck's
# md5, so a stale or truncated stage from an earlier run cannot upload.
PICASO_SRC="$REPO_ROOT/data/$PICASO_DIR"
PICASO_STAGE="$STAGE/jwst-data/$PICASO_DIR"
if [ -d "$PICASO_SRC" ]; then
    PICASO_FILES="$(python3 - <<'PYEOF'
from jwst_tool import datacheck as dc
print(*dc.PICASO_REFDATA_FILES, *(f"{dc.PICASO_CK_DIR}/{n}" for n in dc.PICASO_CK_MD5))
PYEOF
)"
    for rel in $PICASO_FILES; do
        src="$PICASO_SRC/$rel"
        dst="$PICASO_STAGE/$rel"
        if [ ! -e "$src" ]; then
            echo "ERROR: $src missing. Get picaso's reference/ files for $PICASO_DIR from GitHub" >&2
            echo "       and the CK tables from doi:10.5281/zenodo.18644980." >&2
            exit 1
        fi
        mkdir -p "$(dirname "$dst")"
        [ -e "$dst" ] || ln "$src" "$dst" 2>/dev/null || cp -c "$src" "$dst"
    done
else
    echo "WARNING: no PICASO tree at $PICASO_SRC -- staging no PICASO files." >&2
    echo "         VULCAN is unaffected; with no PICASO data in the dataset," >&2
    echo "         every PICASO run on the Space stops with an error." >&2
fi
if [ -d "$PICASO_STAGE" ]; then
    python3 - "$PICASO_STAGE" <<'PYEOF'
import hashlib, sys
from pathlib import Path
from jwst_tool import datacheck as dc
stage = Path(sys.argv[1])
want = {**dc.PICASO_REFDATA_MD5,
        **{f"{dc.PICASO_CK_DIR}/{n}": md5 for n, md5 in dc.PICASO_CK_MD5.items()}}
absent = [rel for rel in want if not (stage / rel).is_file()]
bad = []
for rel, md5 in want.items():
    if rel in absent:
        continue
    h = hashlib.md5()
    with open(stage / rel, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != md5:
        bad.append(rel)
if absent or bad:
    sys.exit(f"ERROR: PICASO stage {stage} is wrong. Absent: {absent}; md5 "
             f"mismatch: {bad}. Delete those files from the stage and re-fetch "
             "the local copies.")
print(f"picaso_refdata-{dc.PICASO_RELEASE}: {len(want)} files staged and md5-verified.")
PYEOF
fi

# Resumable uploader (safe to re-run after an interrupted upload). Uploads the
# staging dir's CONTENTS, giving jwst-data/ + retrieval-data/ at the repo root
# -- exactly the layout bootstrap_data.py expects.
echo "Uploading to $REPO (resumable; re-run this script if interrupted) ..."
$HF upload-large-folder "$REPO" --repo-type dataset "$STAGE"

echo "Done. The staging copy at $STAGE can be deleted once the Space boots."
