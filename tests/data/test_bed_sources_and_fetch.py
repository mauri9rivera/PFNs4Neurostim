"""BED source records and fetcher: listing, approval output, pre-registration guards, download, zip-slip.

No network: a fake client stands in for Pennsieve, Zenodo and plain HTTP.
"""
from __future__ import annotations

import base64
import glob
import hashlib
import os
import zipfile
from typing import Any, Iterator

import pytest

from pfns4neurostim.data.external import fetch
from pfns4neurostim.data.external.sources import load_source

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_RECORDS = sorted(glob.glob(os.path.join(_ROOT, "configs", "bed_sources", "*.yaml")))


@pytest.mark.parametrize("path", _RECORDS, ids=lambda p: os.path.basename(p))
def test_committed_records_load(path: str) -> None:
    rec = load_source(path)
    assert rec.stages and rec.stages[0].paths
    if rec.human_data:
        assert rec.permission_note == "" or rec.permission_note.strip()


def _write(tmp_path: Any, name: str, body: str) -> str:
    p = tmp_path / f"{name}.yaml"
    p.write_text(body, encoding="utf-8")
    return str(p)


_ZENODO_RECORD = """
id: zen
title: t
tier: A
repository: zenodo
record: "123"
landing_url: https://example.org
licence: CC BY 4.0
human_data: false
stages:
  primary:
    paths: [a.csv]
"""


def test_record_validation_errors(tmp_path: Any) -> None:
    with pytest.raises(ValueError, match="file stem"):
        load_source(_write(tmp_path, "other", _ZENODO_RECORD))
    with pytest.raises(ValueError, match="unknown key"):
        load_source(_write(tmp_path, "zen", _ZENODO_RECORD + "bogus: 1\n"))
    human = _ZENODO_RECORD.replace("human_data: false", "human_data: true")
    with pytest.raises(ValueError, match="permission_note"):
        load_source(_write(tmp_path, "zen", human))


class FakeClient:
    """Serves canned JSON, sizes and bodies."""

    def __init__(self, json_by_url: dict[str, Any], bodies: dict[str, bytes]) -> None:
        self.json_by_url = json_by_url
        self.bodies = bodies

    def get_json(self, url: str) -> Any:
        for prefix, payload in self.json_by_url.items():
            if url.startswith(prefix):
                return payload
        raise AssertionError(f"unexpected URL {url}")

    def head_size(self, url: str) -> int | None:
        return len(self.bodies[url])

    def stream(self, url: str, start: int) -> Iterator[bytes]:
        yield self.bodies[url][start:]


def _zenodo_client(body: bytes, md5: str | None = None) -> FakeClient:
    url = "https://zenodo.org/api/records/123/files/a.csv/content"
    listing = {"files": [{"key": "a.csv", "size": len(body),
                          "checksum": f"md5:{md5 or hashlib.md5(body).hexdigest()}", "links": {"self": url}}]}
    return FakeClient({f"{fetch.ZENODO_API}/123": listing}, {url: body})


def test_zenodo_listing_and_approval_text(tmp_path: Any) -> None:
    rec = load_source(_write(tmp_path, "zen", _ZENODO_RECORD))
    files = fetch.list_files(rec, "primary", _zenodo_client(b"x,y\n1,2\n"), str(tmp_path))
    text = fetch.format_listing(rec, "primary", files)
    assert "a.csv" in text and "zenodo 123" in text and "8 B" in text and "md5:" in text


def test_pennsieve_listing_recurses_and_decodes_sha256(tmp_path: Any) -> None:
    body = b"hello"
    sha_b64 = base64.b64encode(hashlib.sha256(body).digest()).decode()
    rec_text = _ZENODO_RECORD.replace("repository: zenodo", "repository: pennsieve").replace(
        "paths: [a.csv]", "paths: [files]") + "version: 2\n"
    rec = load_source(_write(tmp_path, "zen", rec_text))
    base = f"{fetch.PENNSIEVE_API}/datasets/123/versions/2/files/browse?"
    client = FakeClient({
        base + "limit=500&offset=0&path=files": {"totalCount": 1, "files": [
            {"name": "f.mat", "path": "files/f.mat", "size": 5, "type": "File", "sha256": sha_b64,
             "uri": "s3://bucket-x/123/files/f.mat"}]},
        base + "limit=500&offset=0": {"totalCount": 1, "files": [{"name": "files", "path": "files", "type": "Directory"}]},
    }, {})
    files = fetch.list_files(rec, "primary", client, str(tmp_path))
    assert [f.path for f in files] == ["files/f.mat"]
    assert files[0].checksum == hashlib.sha256(body).hexdigest()
    assert files[0].url == "https://bucket-x.s3.amazonaws.com/123/files/f.mat"
    client.bodies[files[0].url] = body
    written = fetch.download(rec, "primary", files, str(tmp_path / "data"), client, str(tmp_path / "m.sha256"))
    assert open(written[0], "rb").read() == body


def test_guards(tmp_path: Any) -> None:
    rec = load_source(_write(tmp_path, "zen", _ZENODO_RECORD))
    with pytest.raises(fetch.FetchRefused, match="--approve zen"):
        fetch.check_guards(rec, None, False)
    fetch.check_guards(rec, "zen", False)
    unknown = load_source(_write(tmp_path, "zen", _ZENODO_RECORD.replace("CC BY 4.0", "none stated")))
    with pytest.raises(fetch.FetchRefused, match="licence"):
        fetch.check_guards(unknown, "zen", False)
    fetch.check_guards(unknown, "zen", True)
    human = load_source(_write(tmp_path, "zen", _ZENODO_RECORD.replace("human_data: false",
                                                                      "human_data: true\npermission_note: ''")))
    with pytest.raises(fetch.FetchRefused, match="permission_note"):
        fetch.check_guards(human, "zen", False)


def test_download_verifies_and_appends_manifest(tmp_path: Any) -> None:
    body = b"x,y\n1,2\n"
    rec = load_source(_write(tmp_path, "zen", _ZENODO_RECORD))
    client = _zenodo_client(body)
    files = fetch.list_files(rec, "primary", client, str(tmp_path))
    manifest = tmp_path / "bed.sha256"
    paths = fetch.download(rec, "primary", files, str(tmp_path / "data"), client, str(manifest))
    assert open(paths[0], "rb").read() == body
    line = f"{hashlib.sha256(body).hexdigest()} *external/zen/raw/primary/a.csv"
    assert manifest.read_text().splitlines() == [line]
    fetch.download(rec, "primary", files, str(tmp_path / "data"), client, str(manifest))   # idempotent
    assert manifest.read_text().splitlines() == [line]


class _BodyClient:
    """Serves one body for every URL."""

    def __init__(self, body: bytes) -> None:
        self.body = body

    def get_json(self, url: str) -> Any:
        raise AssertionError("not listed through the network")

    def head_size(self, url: str) -> int | None:
        return len(self.body)

    def stream(self, url: str, start: int) -> Iterator[bytes]:
        yield self.body[start:]


def test_download_survives_paths_beyond_max_path(tmp_path: Any) -> None:
    body = b"deep"
    rec = load_source(_write(tmp_path, "zen", _ZENODO_RECORD))
    deep = "/".join(["d" * 60] * 5) + "/file.mat"                         # > 300 characters below the stage dir
    f = fetch.RemoteFile(path=deep, size=len(body), url="https://example.org/x")
    manifest = tmp_path / "m"
    data_root = str(tmp_path / "data")
    target = os.path.join(fetch.raw_dir(data_root, "zen", "primary"), *deep.split("/"))
    assert len(os.path.abspath(target)) > 260
    fetch.download(rec, "primary", [f], data_root, _BodyClient(body), str(manifest))
    with open(fetch.long_path(target), "rb") as handle:
        assert handle.read() == body
    assert manifest.read_text().splitlines() == [f"{hashlib.sha256(body).hexdigest()} *external/zen/raw/primary/{deep}"]
    assert fetch.long_path(fetch.long_path(target)) == fetch.long_path(target)       # never double-prefixed


def test_download_refuses_bad_checksum_and_foreign_files(tmp_path: Any) -> None:
    rec = load_source(_write(tmp_path, "zen", _ZENODO_RECORD))
    bad = _zenodo_client(b"abc", md5="0" * 32)
    files = fetch.list_files(rec, "primary", bad, str(tmp_path))
    with pytest.raises(RuntimeError, match="md5"):
        fetch.download(rec, "primary", files, str(tmp_path / "d1"), bad, str(tmp_path / "m"))
    good = _zenodo_client(b"abc")
    dest = tmp_path / "d2" / "external" / "zen" / "raw" / "primary"
    dest.mkdir(parents=True)
    (dest / "stray.bin").write_bytes(b"?")
    with pytest.raises(RuntimeError, match="does not list"):
        fetch.download(rec, "primary", fetch.list_files(rec, "primary", good, str(tmp_path)),
                       str(tmp_path / "d2"), good, str(tmp_path / "m"))


def test_safe_extract_rejects_zip_slip(tmp_path: Any) -> None:
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as archive:
        archive.writestr("../escape.txt", "no")
    with pytest.raises(ValueError, match="escapes"):
        fetch.safe_extract(str(z), str(tmp_path / "out"))
    ok = tmp_path / "ok.zip"
    with zipfile.ZipFile(ok, "w") as archive:
        archive.writestr("inner/a.txt", "yes")
    assert fetch.safe_extract(str(ok), str(tmp_path / "out2"))[0].endswith("a.txt")
    assert (tmp_path / "out2" / "inner" / "a.txt").read_text() == "yes"
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".")) == []    # no staging folder left


def test_safe_extract_loses_a_race_cleanly(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A second job that finds the folder created between its check and its rename keeps the winner's copy."""
    ok = tmp_path / "ok.zip"
    with zipfile.ZipFile(ok, "w") as archive:
        archive.writestr("inner/a.txt", "yes")
    dest = tmp_path / "out"
    real_rename = os.rename

    def winner_first(src: str, dst: str) -> None:
        if not dest.exists():                                    # another job finished first
            dest.mkdir()
            (dest / "winner.txt").write_text("w")
        real_rename(src, dst)                                    # dst exists and is not empty: OSError

    monkeypatch.setattr(fetch.os, "rename", winner_first)
    fetch.safe_extract(str(ok), str(dest))
    assert (dest / "winner.txt").exists()
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []


def test_cli_dry_run_and_refusal(tmp_path: Any, capsys: pytest.CaptureFixture[str]) -> None:
    src = _write(tmp_path, "zen", _ZENODO_RECORD)
    client = _zenodo_client(b"abc")
    assert fetch.main(["--source", src, "--stage", "primary", "--dry-run", "--data-root", str(tmp_path)],
                      client=client) == 0
    assert "a.csv" in capsys.readouterr().out
    assert fetch.main(["--source", src, "--stage", "primary", "--data-root", str(tmp_path)],
                      client=client) == 3
    assert not os.path.exists(tmp_path / "external")
