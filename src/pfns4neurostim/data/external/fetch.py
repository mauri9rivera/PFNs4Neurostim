"""List and download the files of a BED source record, one dataset at a time and only when approved.

Usage (one line each; the dry run is the request the user approves)::

    python -m pfns4neurostim bed_fetch --source configs/bed_sources/sparc9.yaml --stage metadata --dry-run
    python -m pfns4neurostim bed_fetch --source configs/bed_sources/sparc9.yaml --stage metadata --approve sparc9

The dry run prints, per file, the stop-point triple **file, source, size** plus the repository checksum, and
touches nothing. A real fetch needs ``--approve <id>`` naming the same dataset, and refuses unless:

1. the licence is known, or ``--licence-ok`` is passed after the user has cleared it;
2. a human dataset carries a non-empty ``permission_note``.

(The gate rubric that was to be pushed before any download was dropped by the user on 2026-11-25: datasets are
selected by the user from their metadata, and no BED comparison is run yet.)

Files land in a new directory ``<data_root>/external/<id>/raw/<stage>/`` (never overwritten; a partial file
resumes), are verified against the repository checksum where one exists (Pennsieve sha256 in base64, Zenodo
md5), and their sha256 is appended to ``scripts/bed_data_manifest.sha256`` in the format of
``scripts/data_manifest.sha256`` so the clusters' ``check-data`` covers them.

**SPARC (Pennsieve) files** are served from SPARC's AWS Open Data bucket, which needs no account or signature
(the SPARC portal's own instructions: ``aws s3 cp --no-sign-request s3://sparc-prod-aod-discover-.../<id>/``). The
browse listing gives each file's ``s3://`` address; it is read over HTTPS
(``https://<bucket>.s3.amazonaws.com/<key>``), checked on 2026-11-25. So a dataset above the portal's 10 GB
direct-download limit is fetched file by file, a chosen subset only, without the Pennsieve agent or the AWS CLI.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import posixpath
import shutil
import ssl
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from typing import Any, Iterator, Protocol, Sequence

from .sources import SourceRecord, load_source

__all__ = [
    "FetchRefused", "HttpClient", "RemoteFile", "UrllibClient", "check_guards", "download", "file_stamp",
    "format_listing", "list_files", "long_path", "main", "raw_dir", "s3_https", "safe_extract",
]

PENNSIEVE_API: str = "https://api.pennsieve.io/discover"
ZENODO_API: str = "https://zenodo.org/api/records"
#: Generic client name; no user or project detail goes into requests.
USER_AGENT: str = "pfns4neurostim-fetch/1.0"
CHUNK_BYTES: int = 1 << 20
PAGE_LIMIT: int = 500
TIMEOUT_S: float = 60.0
DEFAULT_MANIFEST: str = os.path.join("scripts", "bed_data_manifest.sha256")
#: Hex characters of the sha256 kept in a cohort stamp (:func:`file_stamp`).
STAMP_HEX_CHARS: int = 12
#: Windows extended-length path prefix: lifts the 260-character MAX_PATH limit when long paths are disabled.
_WIN_LONG_PREFIX: str = "\\\\?\\"


def raw_dir(data_root: str, source_id: str, stage: str) -> str:
    """Directory a stage of a source lands in: ``<data_root>/external/<source_id>/raw/<stage>``.

    The one definition of the layout; ``bed_fetch`` writes here and every BED loader reads from here.
    """
    return os.path.join(data_root, "external", source_id, "raw", stage)


def long_path(path: str) -> str:
    r"""Absolute path that Windows accepts beyond MAX_PATH (``\\?\`` prefix); unchanged elsewhere.

    SPARC repository paths are deep: 30 SPARC 9 primary files exceed 260 characters under a typical data root.
    UNC (network) paths are not handled.
    """
    if os.name != "nt" or path.startswith(_WIN_LONG_PREFIX):
        return path
    return _WIN_LONG_PREFIX + os.path.abspath(path)


def file_stamp(path: str) -> str:
    """Cohort stamp of a raw file: ``<file name>@sha256:<first STAMP_HEX_CHARS hex>``."""
    return f"{os.path.basename(path)}@sha256:{_digest(long_path(path), 'sha256')[:STAMP_HEX_CHARS]}"


class FetchRefused(RuntimeError):
    """A guard refused the fetch; the message says which and how to clear it."""


@dataclass(frozen=True)
class RemoteFile:
    """One file of a stage, as the repository lists it.

    Attributes:
        path: Path relative to the dataset root (POSIX separators).
        size: Size in bytes, or ``None`` when the repository does not say.
        url: Download URL, or ``None`` when downloading from this repository is not implemented.
        checksum_algo: ``'sha256'``, ``'md5'`` or ``None``.
        checksum: Hex digest from the repository, or ``None``.
    """

    path: str
    size: int | None
    url: str | None
    checksum_algo: str | None = None
    checksum: str | None = None


class HttpClient(Protocol):
    """The three network calls the fetcher makes (injected, so tests never touch the network)."""

    def get_json(self, url: str) -> Any:
        """GET a URL and parse JSON."""

    def head_size(self, url: str) -> int | None:
        """Return Content-Length of a URL, or None."""

    def stream(self, url: str, start: int) -> Iterator[bytes]:
        """Yield the body of a URL from byte ``start`` on."""


def _ssl_context() -> ssl.SSLContext:
    """Verifying TLS context; uses certifi's CA bundle when installed.

    Python 3.9 on Windows can fail to build the default context when the Windows certificate store holds a
    malformed entry (``ASN1: NOT_ENOUGH_DATA``). certifi's bundle avoids the store; verification stays on.
    """
    try:
        import certifi  # noqa: PLC0415 - optional
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


class UrllibClient:
    """:class:`HttpClient` over the standard library."""

    def __init__(self, timeout_s: float = TIMEOUT_S, chunk_bytes: int = CHUNK_BYTES) -> None:
        self.timeout_s = timeout_s
        self.chunk_bytes = chunk_bytes
        self._context = _ssl_context()

    def _request(self, url: str, method: str = "GET", headers: dict[str, str] | None = None) -> Any:
        req = urllib.request.Request(url, method=method, headers={"User-Agent": USER_AGENT, **(headers or {})})
        return urllib.request.urlopen(req, timeout=self.timeout_s, context=self._context)  # noqa: S310

    def get_json(self, url: str) -> Any:
        """GET a URL and parse its JSON body."""
        with self._request(url) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def head_size(self, url: str) -> int | None:
        """Return the Content-Length of a URL, or None if the server does not send one."""
        with self._request(url, method="HEAD") as resp:
            value = resp.headers.get("Content-Length")
        return int(value) if value is not None else None

    def stream(self, url: str, start: int) -> Iterator[bytes]:
        """Yield the body from byte ``start`` (HTTP Range); raise if the server ignores the range."""
        headers = {"Range": f"bytes={start}-"} if start > 0 else {}
        try:
            resp_cm = self._request(url, headers=headers)
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and start > 0:     # the partial file is already complete; the caller verifies it
                return
            raise
        with resp_cm as resp:
            if start > 0 and resp.status != 206:
                raise RuntimeError(f"{url}: server ignored the Range request (status {resp.status}); "
                                   "delete the .part file to restart.")
            while True:
                chunk = resp.read(self.chunk_bytes)
                if not chunk:
                    return
                yield chunk


# --------------------------------------------------------------------------------------------------------------
# Listing
# --------------------------------------------------------------------------------------------------------------
def _check_relative(path: str) -> str:
    """Reject absolute paths and parent references in a repository path."""
    norm = posixpath.normpath(path.replace("\\", "/"))
    if norm.startswith("/") or norm == ".." or norm.startswith("../") or ":" in norm.split("/")[0]:
        raise ValueError(f"Unsafe repository path {path!r}: must be relative and stay inside the dataset.")
    return norm


def s3_https(uri: str) -> str:
    """Turn a public ``s3://bucket/key`` address into its HTTPS URL (``https://bucket.s3.amazonaws.com/key``).

    Args:
        uri: S3 URI from the Pennsieve listing.

    Returns:
        The HTTPS URL.

    Raises:
        ValueError: If ``uri`` is not an ``s3://`` address.
    """
    if not uri.startswith("s3://"):
        raise ValueError(f"Not an s3:// address: {uri!r}")
    bucket, _, key = uri[len("s3://"):].partition("/")
    return f"https://{bucket}.s3.amazonaws.com/{urllib.parse.quote(key)}"


def _pennsieve_version(record: SourceRecord, client: HttpClient) -> int:
    if record.version is not None:
        return record.version
    return int(client.get_json(f"{PENNSIEVE_API}/datasets/{record.record}")["version"])


def _pennsieve_browse(record: SourceRecord, version: int, directory: str, client: HttpClient) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    offset = 0
    while True:
        query = {"limit": PAGE_LIMIT, "offset": offset}
        if directory:
            query["path"] = directory
        url = (f"{PENNSIEVE_API}/datasets/{record.record}/versions/{version}/files/browse?"
               + urllib.parse.urlencode(query))
        page = client.get_json(url)
        files = page.get("files", [])
        entries.extend(files)
        offset += len(files)
        if not files or offset >= int(page.get("totalCount", offset)):
            return entries


def _pennsieve_collect(record: SourceRecord, version: int, entry: dict[str, Any], client: HttpClient) -> list[RemoteFile]:
    if entry.get("type") == "Directory":
        out: list[RemoteFile] = []
        for child in _pennsieve_browse(record, version, entry["path"], client):
            out.extend(_pennsieve_collect(record, version, child, client))
        return out
    digest = entry.get("sha256")
    hexdigest = base64.b64decode(digest).hex() if digest else None
    uri = entry.get("uri")
    return [RemoteFile(path=_check_relative(entry["path"]), size=int(entry["size"]), url=s3_https(uri) if uri else None,
                       checksum_algo="sha256" if hexdigest else None, checksum=hexdigest)]


def _list_pennsieve(record: SourceRecord, paths: Sequence[str], client: HttpClient) -> list[RemoteFile]:
    version = _pennsieve_version(record, client)
    out: list[RemoteFile] = []
    for p in paths:
        p = _check_relative(p)
        parent = posixpath.dirname(p)
        match = [e for e in _pennsieve_browse(record, version, parent, client) if e.get("path") == p]
        if not match:
            raise FileNotFoundError(f"{record.id}: {p!r} not found in Pennsieve dataset {record.record} v{version}.")
        out.extend(_pennsieve_collect(record, version, match[0], client))
    return out


def _list_zenodo(record: SourceRecord, paths: Sequence[str], client: HttpClient) -> list[RemoteFile]:
    files = {f["key"]: f for f in client.get_json(f"{ZENODO_API}/{record.record}").get("files", [])}
    out: list[RemoteFile] = []
    for p in paths:
        if p not in files:
            raise FileNotFoundError(f"{record.id}: {p!r} not in Zenodo record {record.record}; it has {sorted(files)}.")
        f = files[p]
        algo, _, digest = str(f.get("checksum", "")).partition(":")
        out.append(RemoteFile(path=_check_relative(p), size=int(f["size"]), url=f["links"]["self"],
                              checksum_algo=algo or None, checksum=digest or None))
    return out


def _list_http(record: SourceRecord, paths: Sequence[str], client: HttpClient) -> list[RemoteFile]:
    base = record.record.rstrip("/") + "/"
    return [RemoteFile(path=_check_relative(p), size=client.head_size(base + p), url=base + p) for p in paths]


def _list_local(record: SourceRecord, paths: Sequence[str], data_root: str) -> list[RemoteFile]:
    out: list[RemoteFile] = []
    for p in paths:
        full = os.path.join(data_root, record.record, _check_relative(p))
        out.append(RemoteFile(path=p, size=os.path.getsize(full) if os.path.isfile(full) else None, url=None))
    return out


def list_files(record: SourceRecord, stage: str, client: HttpClient, data_root: str) -> list[RemoteFile]:
    """List the files of one stage as the repository reports them.

    Args:
        record: Source record.
        stage: Stage name.
        client: Network client.
        data_root: Data root (used by ``local`` records only).

    Returns:
        The files, in record order.
    """
    paths = record.stage(stage).paths
    if record.repository == "pennsieve":
        return _list_pennsieve(record, paths, client)
    if record.repository == "zenodo":
        return _list_zenodo(record, paths, client)
    if record.repository == "http":
        return _list_http(record, paths, client)
    return _list_local(record, paths, data_root)


def _human_size(n: int | None) -> str:
    if n is None:
        return "size unknown"
    value = float(n)
    for unit in ("B", "kB", "MB", "GB", "TB"):
        if value < 1000 or unit == "TB":
            return f"{value:.3g} {unit}"
        value /= 1000
    return f"{n} B"


def format_listing(record: SourceRecord, stage: str, files: Sequence[RemoteFile]) -> str:
    """Render the approval request: file, source, size and checksum per file, then the total.

    Args:
        record: Source record.
        stage: Stage name.
        files: Listed files.

    Returns:
        Multi-line text.
    """
    lines = [f"{record.id} [{record.tier}] stage '{stage}' - {record.title}",
             f"  source:  {record.repository} {record.record}" + (f" v{record.version}" if record.version else ""),
             f"  landing: {record.landing_url}",
             f"  licence: {record.licence}" + ("" if record.licence_known else "  (NOT KNOWN: needs --licence-ok)"),
             f"  human data: {'yes' if record.human_data else 'no'}"
             + (f"  (permission: {record.permission_note or 'NOT RECORDED'})" if record.human_data else "")]
    total = 0
    for f in files:
        total += f.size or 0
        check = f"{f.checksum_algo}:{f.checksum}" if f.checksum else "no repository checksum"
        lines.append(f"  {f.path}  |  {_human_size(f.size)}  |  {check}")
    unknown = sum(f.size is None for f in files)
    lines.append(f"  total: {len(files)} file(s), {_human_size(total)}" + (f" + {unknown} of unknown size" if unknown else ""))
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------------------
# Guards
# --------------------------------------------------------------------------------------------------------------
def check_guards(record: SourceRecord, approve: str | None, licence_ok: bool) -> None:
    """Refuse a real fetch unless the user approved this dataset and its terms are cleared.

    Args:
        record: Source record.
        approve: Dataset id given with ``--approve``.
        licence_ok: Whether the user cleared an unknown licence.

    Raises:
        FetchRefused: Naming the first condition that fails.
    """
    if approve != record.id:
        raise FetchRefused(f"Pass --approve {record.id} to fetch {record.id!r} (got {approve!r}). "
                           "Run --dry-run first and read the file / source / size list.")
    if not record.licence_known and not licence_ok:
        raise FetchRefused(f"{record.id}: licence is {record.licence!r}. Clear it with the data owner, record it in "
                           "the source record, or pass --licence-ok.")
    if record.human_data and not record.permission_note.strip():
        raise FetchRefused(f"{record.id}: human data without a permission_note in the source record.")


# --------------------------------------------------------------------------------------------------------------
# Download
# --------------------------------------------------------------------------------------------------------------
def _digest(path: str, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify(path: str, f: RemoteFile) -> None:
    """Check a file against the repository: by checksum when one exists, else by size.

    The checksum is authoritative: Pennsieve's listing can report a stale size for a file whose content matches
    its sha256 (SPARC 9 / 130 ``manifest.json``, 2026-11-25).
    """
    if f.checksum and f.checksum_algo:
        got = _digest(path, f.checksum_algo)
        if got != f.checksum.lower():
            raise RuntimeError(f"{f.path}: {f.checksum_algo} {got} != repository {f.checksum}.")
        return
    if f.size is not None and os.path.getsize(path) != f.size:
        raise RuntimeError(f"{f.path}: size {os.path.getsize(path)} != repository size {f.size}.")


def _append_manifest(manifest: str, line: str) -> None:
    existing: set[str] = set()
    if os.path.isfile(manifest):
        with open(manifest, "r", encoding="utf-8") as handle:
            existing = {ln.rstrip("\n") for ln in handle}
    if line not in existing:
        with open(manifest, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")


def download(record: SourceRecord, stage: str, files: Sequence[RemoteFile], data_root: str, client: HttpClient,
             manifest: str = DEFAULT_MANIFEST) -> list[str]:
    """Download the listed files of one stage (guards must already have passed).

    Args:
        record: Source record.
        stage: Stage name.
        files: Files from :func:`list_files`.
        data_root: Data root (``data/``).
        client: Network client.
        manifest: Committed sha256 manifest to append to.

    Returns:
        Paths written (or verified as already present).

    Raises:
        NotImplementedError: For a local record.
        RuntimeError: On a size / checksum mismatch, or a destination holding files the stage does not list.
    """
    if record.repository == "local":
        raise NotImplementedError(f"{record.id}: local records are placed by hand under the data root.")
    rel_dir = posixpath.join("external", record.id, "raw", stage)          # manifest paths stay relative
    dest = long_path(raw_dir(data_root, record.id, stage))
    expected = {f.path for f in files}
    if os.path.isdir(dest):
        for root, _, names in os.walk(dest):
            for name in names:
                rel = os.path.relpath(os.path.join(root, name), dest).replace(os.sep, "/")
                if rel.endswith(".part"):
                    rel = rel[: -len(".part")]
                if rel not in expected:
                    raise RuntimeError(f"{dest} holds {rel!r}, which stage {stage!r} does not list; "
                                       "each stage downloads into its own directory.")
    written: list[str] = []
    for f in files:
        if f.url is None:
            raise NotImplementedError(f"{record.id}: no download URL for {f.path}.")
        target = os.path.join(dest, *f.path.split("/"))              # long-path prefixed on Windows
        os.makedirs(os.path.dirname(target), exist_ok=True)
        if os.path.isfile(target):
            _verify(target, f)          # never overwrite: an existing file must match, else stop
        else:
            part = target + ".part"
            start = os.path.getsize(part) if os.path.isfile(part) else 0
            with open(part, "ab") as handle:
                for chunk in client.stream(f.url, start):
                    handle.write(chunk)
            _verify(part, f)
            os.replace(part, target)
        _append_manifest(manifest, f"{_digest(target, 'sha256')} *{rel_dir}/{f.path}")
        written.append(target)
    return written


def safe_extract(zip_path: str, dest: str) -> list[str]:
    """Extract a zip archive into a new directory, refusing members that would escape it (zip-slip).

    Args:
        zip_path: Archive path.
        dest: Destination directory; must not exist yet.

    Returns:
        Extracted file paths.

    Raises:
        FileExistsError: If ``dest`` exists.
        ValueError: On an absolute or parent-referencing member.
    """
    if os.path.exists(dest):
        raise FileExistsError(f"safe_extract: {dest} exists; extract into a new directory.")
    with zipfile.ZipFile(zip_path) as archive:
        members = archive.infolist()
        root = os.path.realpath(dest)
        for m in members:
            target = os.path.realpath(os.path.join(dest, m.filename))
            if os.path.isabs(m.filename) or not (target == root or target.startswith(root + os.sep)):
                raise ValueError(f"safe_extract: member {m.filename!r} escapes {dest}.")
        # Extract into a private sibling, then rename it into place in one step (2026-11-27): several cluster jobs that
        # load the same archive at once (array tasks on Narval) must never see, or write into, a half-extracted folder.
        # The first rename wins; a loser drops its copy and uses the winner's, which holds the same members.
        parent = os.path.dirname(os.path.abspath(dest))
        os.makedirs(parent, exist_ok=True)
        staging = tempfile.mkdtemp(prefix=f".{os.path.basename(dest)}.", dir=parent)
        try:
            archive.extractall(staging)
            try:
                os.rename(staging, dest)
            except OSError:
                if not os.path.isdir(dest):
                    raise
        finally:
            if os.path.isdir(staging):
                shutil.rmtree(staging)
    return [os.path.join(dest, m.filename) for m in members if not m.is_dir()]


# --------------------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None, client: HttpClient | None = None) -> int:
    """CLI entry point (``python -m pfns4neurostim bed_fetch``).

    Args:
        argv: Arguments.
        client: Network client (tests inject a fake).

    Returns:
        Exit code: 0 on success, 3 when a guard refuses.
    """
    from ..channels import DEFAULT_DATA_ROOT  # noqa: PLC0415

    p = argparse.ArgumentParser(prog="pfns4neurostim bed_fetch", description=__doc__.split("\n")[0])
    p.add_argument("--source", required=True, help="configs/bed_sources/<id>.yaml")
    p.add_argument("--stage", required=True, help="stage name in the record (metadata, primary, ...)")
    p.add_argument("--dry-run", action="store_true", help="list file, source, size and checksum; fetch nothing")
    p.add_argument("--approve", default=None, help="dataset id; required for a real fetch")
    p.add_argument("--licence-ok", action="store_true", help="the user has cleared an unknown licence")
    p.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    p.add_argument("--manifest", default=DEFAULT_MANIFEST)
    args = p.parse_args(list(argv) if argv is not None else None)

    record = load_source(args.source)
    client = client or UrllibClient()
    files = list_files(record, args.stage, client, args.data_root)
    print(format_listing(record, args.stage, files))
    if args.dry_run:
        return 0
    try:
        check_guards(record, args.approve, args.licence_ok)
    except FetchRefused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 3
    for path in download(record, args.stage, files, args.data_root, client, args.manifest):
        print(f"  ok  {path}")
    return 0
