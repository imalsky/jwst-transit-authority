"""One-command data bootstrap: ``jwst-tool fetch``.

Downloads every missing dataset that has a public direct URL, skips whatever
is already present, and ends with exact instructions for the few pieces it
does not fetch itself: two STScI Box downloads (Box shared links serve HTML,
not the file, so they need either a browser or the markup-dependent recipe in
MANUAL) and the Pandeia conda environment. The ExoMolOP k-tables have their
own fetcher (``python -m vulcan_forward.fetch_exomolop``).
``--picaso`` (opt-in, about 2.4 GB) adds the optional PICASO engine's
reference tree and climate tables. Every failure is loud and the command is
idempotent.
"""

from __future__ import annotations

import hashlib
import http.client
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from jwst_tool import datacheck as dc, instruments as ins

# What a failed item raises: a network or disk error, an interrupted read, a refused payload or a broken tarball
# (a truncated gzip stream raises EOFError or zlib.error).
_FETCH_ERRORS = (OSError, RuntimeError, tarfile.TarError, http.client.HTTPException, EOFError, zlib.error)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

_UA = {"User-Agent": "jwst-transit-authority data fetcher"}
_CHUNK = 1 << 20  # 1 MiB read chunks
_PROGRESS_EVERY = 100  # progress line every N chunks
_STALL_TIMEOUT_S = 120.0  # a connect or read silent this long fails that item; the transfer itself has no limit


def _engine_cfg() -> Any:
    """Return the engine-config view, with the engine's data layout CREATED first.

    A setup command makes the directories it is about to download into
    (otherwise the CIA downloads fail on a correct first-run setup). The root
    itself is never guessed -- an unset $VULCAN_FORWARD_DATA raises.
    """
    import importlib

    from vulcan_forward import paths as _fwd_paths

    _fwd_paths.ensure_layout()
    return importlib.import_module("jwst_tool.engine_config")


@dataclass(frozen=True)
class Fetch:
    """One public dataset: its check, URL, checksum and install location."""

    label: str
    url: str
    dest: Callable[[], Path]  # resolved lazily (env-dependent roots)
    size: str  # human download-size hint
    tar_subtree: str = ""  # extract only this prefix into dest
    marker: str = ""  # tar_subtree's file written LAST
    md5: str = ""  # pinned digest of a single file
    # a tree's own completeness test in place of the marker: what is wrong
    # with dest, "" when complete; also run after extraction
    check: Callable[[Path], str] | None = None


FETCHES = (
    Fetch(
        "H2-H2 collision-induced absorption table",
        "https://hitran.org/data/CIA/main/H2-H2_2011.cia",
        lambda: Path(_engine_cfg().CIA_H2H2_FILE),
        "24 MB",
    ),
    Fetch(
        "H2-He collision-induced absorption table",
        "https://hitran.org/data/CIA/main/H2-He_2011.cia",
        lambda: Path(_engine_cfg().CIA_H2HE_FILE),
        "147 MB",
    ),
    Fetch(
        "2MASS Ks bandpass",
        "https://ssb.stsci.edu/trds/comp/nonhst/2mass_ks_001_syn.fits",
        lambda: Path(ins.PYSYN_CDBS) / "comp" / "nonhst" / "2mass_ks_001_syn.fits",
        "9 KB",
    ),
    Fetch(
        "Vega spectrum (CALSPEC)",
        "https://ssb.stsci.edu/trds/calspec/alpha_lyr_stis_011.fits",
        lambda: Path(ins.PYSYN_CDBS) / "calspec" / "alpha_lyr_stis_011.fits",
        "288 KB",
    ),
    Fetch(
        "PHOENIX stellar grid (synphot)",
        "https://archive.stsci.edu/hlsps/reference-atlases/"
        "hlsp_reference-atlases_hst_multi_pheonix-models_multi_v3_"
        "synphot5.tar",
        lambda: Path(ins.PYSYN_CDBS) / "grid" / "phoenix",
        "1.9 GB download (STScI's own 'pheonix' spelling in the URL)",
        tar_subtree="grp/redcat/trds/grid/phoenix",
        marker="catalog.fits",
    ),
)


def _picaso_tree_problem(root: Path) -> str:
    """Return what is wrong with the PICASO reference tree, or "" when complete.

    Datacheck's version-and-files check, then the pinned md5 of each file picaso's climate path reads.
    """
    item = next(it for it in dc.check_picaso(python="", refdata=root) if it.key == "picaso:refdata")
    if item.status != dc.OK:
        return item.detail
    bad = [rel for rel, md5 in dc.PICASO_REFDATA_MD5.items() if _md5(root / rel) != md5]
    return f"md5 mismatch: {', '.join(bad)}" if bad else ""


# `jwst-tool fetch --picaso` only. A GitHub tag tarball is not byte-stable, so
# the tree is checked file by file (_picaso_tree_problem); each table by its
# Zenodo md5.
PICASO_FETCHES = (
    Fetch(
        f"PICASO {dc.PICASO_RELEASE} reference data",
        f"https://github.com/natashabatalha/picaso/archive/refs/tags/v{dc.PICASO_RELEASE}.tar.gz",
        lambda: Path(ins.PICASO_REFDATA),
        "67 MB source tarball; reference/ unpacks to about 180 MB",
        tar_subtree=f"picaso-{dc.PICASO_RELEASE}/reference",
        marker="config.json",
        check=_picaso_tree_problem,
    ),
    *tuple(
        Fetch(
            f"PICASO climate table {name}",
            f"https://zenodo.org/records/{dc.PICASO_CK_RECORD}/files/{quote(name)}?download=1",
            lambda name=name: Path(ins.PICASO_REFDATA) / dc.PICASO_CK_DIR / name,  # type: ignore[misc]  # the default binds the loop value
            "62 MB",
            md5=md5,
        )
        for name, md5 in dc.PICASO_CK_MD5.items()
    ),
)

# What fetch does not download itself, printed verbatim after the downloads.
# The two Pandeia pieces live on STScI Box, whose /v/ links serve HTML rather
# than the file; the scriptable recipe depends on Box's page markup, so it
# stays documented instead of automated.
MANUAL = """\
The Pandeia backend is a MATCHED TRIPLE: the engine, the reference data, and
the PSF library must all be release {release}. The worker refuses to run a
mixed set, so do not upgrade one without the others.

Two trees are not downloaded automatically. Both links are on STScI's
installation page, which lists the trees for the supported release:
  https://outerspace.stsci.edu/spaces/PEN/pages/77530136/Pandeia%2BEngine%2BInstallation

  1. Pandeia reference data, pandeia_data-{release}-jwst (~20 MB):
     extract to: {refdata}
  2. Pandeia PSF library, pandeia_psfs-{release}-jwst (~4 GB):
     extract to: {psf}

A browser is the simple path. To script them instead: the Box /v/ link
returns HTML that carries the file's "sharedName", its "typedID":"f_<id>",
and its exact "size"; feeding the first two to

  https://stsci.app.box.com/index.php?rm=box_download_shared_file\\
      &shared_name=<sharedName>&file_id=f_<id>

serves the tarball. The 4 GB transfer is often cut short. Restart it from zero:
do not resume with curl -C -, since Box can restart the file and curl appends
it, leaving an oversized file that still exits 0. CHECK THE BYTE COUNT against
that "size": a truncated transfer exits 0 too.

The Pandeia engine runs in its own conda environment (once):
  conda create -n pandeia_{env_suffix} python=3.12
  conda run -n pandeia_{env_suffix} pip install pandeia.engine=={release}
then point JWST_TOOL_PANDEIA_PYTHON at that environment's python.

The ExoMolOP k-tables have their own fetcher; `jwst-tool data` names the
missing ones and the exact command."""


def _present(f: Fetch) -> bool:
    d = f.dest()  # run_fetch reports an unresolvable root as FAILED
    if f.check:
        return not f.check(Path(os.path.realpath(d)))
    if f.tar_subtree:
        # the marker file, not the directory: an extraction killed part-way
        # leaves a non-empty dir that would read as complete and be skipped
        # forever (_extract_subtree writes the marker last). The deploy
        # scripts use the same PHOENIX marker.
        return (Path(os.path.realpath(d)) / f.marker).is_file()
    if f.md5:
        return d.is_file() and _md5(d) == f.md5
    return d.is_file()


def _md5(path: Path) -> str:
    h = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as r:
        for chunk in iter(lambda: r.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, out: Path, label: str, md5: str = "") -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    req = urllib.request.Request(url, headers=_UA)
    try:  # any failure, a stall or a reset included, removes the partial file: a tarball's temp name never repeats
        with urllib.request.urlopen(req, timeout=_STALL_TIMEOUT_S) as r, open(tmp, "wb") as w:
            total = int(r.headers.get("Content-Length") or 0)
            done = 0
            for i, chunk in enumerate(iter(lambda: r.read(_CHUNK), b"")):
                w.write(chunk)
                done += len(chunk)
                if i and i % _PROGRESS_EVERY == 0:
                    pct = f" ({100 * done / total:.0f}%)" if total else ""
                    print(f"    ... {done >> 20} MiB{pct}", flush=True)
        if total and done != total:
            raise RuntimeError(f"{label}: truncated download ({done} of {total} bytes)")
        if md5 and (got := _md5(tmp)) != md5:
            raise RuntimeError(f"{label}: md5 mismatch (got {got}, expected {md5}); the download was deleted")
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, out)


def _extract_subtree(tar_path: Path, subtree: str, dest: Path, marker: str = "") -> int:
    """Extract members under ``subtree`` into ``dest`` (prefix stripped).

    ``marker`` (relative to the subtree) is written last, so its presence
    means every other member landed.
    """
    prefix = subtree.rstrip("/") + "/"
    root = os.path.realpath(dest)
    n = 0
    with tarfile.open(tar_path) as tf:
        members = [m for m in tf if m.name.startswith(prefix) and m.isfile()]
        if marker and not any(m.name == prefix + marker for m in members):
            raise RuntimeError(
                f"{tar_path}: no {marker!r} under {subtree!r}, so the extraction could never read complete"
            )
        members.sort(key=lambda m: m.name == prefix + marker)
        for m in members:
            rel = m.name[len(prefix) :]
            target = dest / rel
            # a member carrying ".." resolves outside dest; startswith(prefix)
            # does not stop it, and the archive is a remote file
            if os.path.commonpath([root, os.path.realpath(target)]) != root:
                raise RuntimeError(f"{tar_path}: member {m.name!r} escapes {dest}")
            target.parent.mkdir(parents=True, exist_ok=True)
            # temp file + rename: a killed extraction never leaves a
            # truncated file, above all an empty marker, under its real name
            part = target.with_name(target.name + ".part")
            with open(part, "wb") as w:
                shutil.copyfileobj(tf.extractfile(m), w)  # type: ignore[arg-type]  # m is a regular member
            os.replace(part, target)
            n += 1
    if n == 0:
        raise RuntimeError(f"no members under {subtree!r} in {tar_path}")
    return n


def _fetch_one(f: Fetch) -> None:
    dest = f.dest()
    if not f.tar_subtree:
        print(f"  downloading {f.label} ({f.size}) ...", flush=True)
        _download(f.url, dest, f.label, f.md5)
        print(f"  -> {dest}", flush=True)
        return
    # tarball with a subtree to extract (PHOENIX): download to a temp file
    # next to the destination, extract, then delete the tarball
    dest_real = Path(os.path.realpath(dest))
    dest_real.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest_real.parent, suffix=".tar", delete=False) as t:
        tar_path = Path(t.name)
    try:
        print(f"  downloading {f.label} ({f.size}) ...", flush=True)
        _download(f.url, tar_path, f.label)
        print("  extracting ...", flush=True)
        n = _extract_subtree(tar_path, f.tar_subtree, dest_real, f.marker)
        if f.check and (bad := f.check(dest_real)):
            raise RuntimeError(f"{f.label}: extracted tree refused: {bad}")
        print(f"  -> {n} files under {dest_real}", flush=True)
    finally:
        tar_path.unlink(missing_ok=True)


def run_fetch(argv: Sequence[str] = ()) -> int:
    """Fetch every missing direct-URL dataset (``--picaso``: also the PICASO engine's).

    Returns a shell exit code.
    """
    unknown = [a for a in argv if a != "--picaso"]
    if unknown:
        print(
            f"jwst-tool fetch: unknown argument(s) {unknown}; the only flag "
            "is --picaso (also fetch the PICASO engine's reference data and "
            "climate tables, about 2.4 GB).",
            file=sys.stderr,
        )
        return 2
    picaso = "--picaso" in argv
    failures = []
    for f in FETCHES + (PICASO_FETCHES if picaso else ()):
        try:
            if _present(f):
                print(f"  already present: {f.label}")
                continue
            _fetch_one(f)
        except _FETCH_ERRORS as e:  # try every item; the exit code reports any failure
            failures.append((f, e))
            print(f"  FAILED: {f.label}: {e}", file=sys.stderr, flush=True)
    print()
    print(
        MANUAL.format(
            refdata=ins.PANDEIA_REFDATA,
            release=ins.BACKEND_RELEASE,
            env_suffix=ins.BACKEND_RELEASE.replace(".", "_"),
            psf=ins.PANDEIA_PSF_DIR,
        )
    )
    if picaso:
        print(
            f"\nThe PICASO engine runs in its own environment (picaso "
            f"{dc.PICASO_RELEASE} needs numpy >= 2), created once:\n  "
            f"{dc.PICASO_ENV_RECIPE}.\nReference data: {ins.PICASO_REFDATA}"
        )
    if failures:
        print(
            f"\n{len(failures)} download(s) failed; re-run `jwst-tool "
            f"fetch{' --picaso' if picaso else ''}` to retry, or follow the "
            "item's remedy in `jwst-tool data`.",
            file=sys.stderr,
        )
        return 1
    print("\nDone. Run `jwst-tool data` to see the full status report.")
    return 0
