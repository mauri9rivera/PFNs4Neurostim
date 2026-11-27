"""Minimal reader for CED Filing System (``.cfs``) files, the format CED Signal writes.

Only what a BED loader needs: the channel table, the per-frame ("data section") variables and the equally spaced
waveform channels. The layout follows the CED CFS specification and was checked on the NINDS TMS files on
2026-11-25: two variants, int16 at 5 kHz and float64 at 2 kHz, with both giving one frame per stimulation. Every
offset is a named constant below. The reader checks the structural invariants it can (file marker, section table
inside the file, every sample inside the file) and raises on any violation rather than returning garbage.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["CfsChannel", "CfsFile", "CfsFrame", "parse_cfs", "read_cfs"]

_MARKER: bytes = b"CEDFILE\""
_FILE_HEADER_BYTES: int = 178            # fixed general header; channel descriptions start here
_CHANNEL_BYTES: int = 48                 # one channel description
_VARIABLE_BYTES: int = 36                # one variable description
_SECTION_HEADER_BYTES: int = 30          # data-section header before the per-channel blocks
_SECTION_CHANNEL_BYTES: int = 24         # per-channel block of a data-section header
_EQUAL_SPACED: int = 0                   # channel kind with a sample vector (others are markers / matrices)
_STRING_TYPE: int = 7                    # LSTR variable / channel type
#: CFS numeric type code -> little-endian numpy dtype.
_DTYPES: dict[int, str] = {0: "<i1", 1: "<u1", 2: "<i2", 3: "<u2", 4: "<i4", 5: "<f4", 6: "<f8"}


@dataclass(frozen=True)
class CfsChannel:
    """One channel description (``kind`` 0 = equally spaced waveform)."""

    name: str
    units_y: str
    units_x: str
    dtype_code: int
    kind: int
    spacing: int


@dataclass(frozen=True)
class CfsFrame:
    """One data section: its variables and its waveforms (equally spaced channels only).

    Attributes:
        variables: Frame variable name -> value (``State``, ``Start``, ``Power A``, ...).
        signals: Channel name -> samples in ``units_y`` (scale and offset applied), shape [T].
        x_step: Channel name -> sample interval in ``units_x`` (s).
        x_offset: Channel name -> time of the first sample in ``units_x`` (s).
    """

    variables: dict[str, Any]
    signals: dict[str, np.ndarray]
    x_step: dict[str, float]
    x_offset: dict[str, float]


@dataclass(frozen=True)
class CfsFile:
    """A parsed file: channel table, file variables and frames in file order."""

    channels: tuple[CfsChannel, ...]
    file_variables: dict[str, Any]
    frames: tuple[CfsFrame, ...]


def _pascal(buf: bytes, offset: int, size: int) -> str:
    """A length-prefixed string stored in a ``size``-byte field."""
    n = min(buf[offset], size - 1)
    return buf[offset + 1: offset + 1 + n].decode("latin-1").rstrip("\x00").strip()


def _variables(buf: bytes, desc_offset: int, n: int) -> tuple[list[tuple[str, int, int]], int]:
    """Read ``n`` variable descriptions (+ the sentinel); return ``[(name, type, offset)]`` and the next offset."""
    out = []
    for i in range(n + 1):
        o = desc_offset + i * _VARIABLE_BYTES
        out.append((_pascal(buf, o, 22), struct.unpack_from("<h", buf, o + 22)[0], struct.unpack_from("<h", buf, o + 34)[0]))
    return out[:-1], desc_offset + (n + 1) * _VARIABLE_BYTES


def _values(buf: bytes, descs: list[tuple[str, int, int]], base: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, vtype, off in descs:
        if vtype == _STRING_TYPE:
            out[name] = _pascal(buf, base + off, 256)
        elif vtype in _DTYPES:
            out[name] = np.frombuffer(buf, _DTYPES[vtype], 1, base + off)[0].item()
        else:
            raise ValueError(f"unknown CFS variable type {vtype} for {name!r}.")
    return out


def parse_cfs(buf: bytes, where: str = "<bytes>") -> CfsFile:
    """Parse the bytes of a CFS file.

    Args:
        buf: Whole file content.
        where: Name used in error messages.

    Returns:
        The parsed file; every equally spaced channel of every frame is read.

    Raises:
        ValueError: On a wrong marker, a section table or sample block outside the file, or an unknown type code.
    """
    if not buf.startswith(_MARKER):
        raise ValueError(f"{where}: not a CFS file (marker {buf[:8]!r}).")
    n_chan, n_filevars, n_datavars = struct.unpack_from("<3h", buf, 42)
    n_sections = struct.unpack_from("<H", buf, 56)[0]
    table = struct.unpack_from("<i", buf, 134)[0]
    if not 0 < table <= len(buf) - 4 * n_sections:
        raise ValueError(f"{where}: section table at {table} does not fit a {len(buf)}-byte file.")
    channels = []
    for c in range(n_chan):
        o = _FILE_HEADER_BYTES + c * _CHANNEL_BYTES
        dtype_code, kind = struct.unpack_from("<BB", buf, o + 42)
        channels.append(CfsChannel(_pascal(buf, o, 22), _pascal(buf, o + 22, 10), _pascal(buf, o + 32, 10),
                                   dtype_code, kind, struct.unpack_from("<h", buf, o + 44)[0]))
    file_descs, nxt = _variables(buf, _FILE_HEADER_BYTES + n_chan * _CHANNEL_BYTES, n_filevars)
    data_descs, file_values_at = _variables(buf, nxt, n_datavars)
    file_variables = _values(buf, file_descs, file_values_at)
    frames = []
    for s in range(n_sections):
        head = struct.unpack_from("<i", buf, table + 4 * s)[0]
        data_start = struct.unpack_from("<i", buf, head + 4)[0]
        signals: dict[str, np.ndarray] = {}
        x_step: dict[str, float] = {}
        x_offset: dict[str, float] = {}
        for c, ch in enumerate(channels):
            if ch.kind != _EQUAL_SPACED:
                continue
            if ch.dtype_code not in _DTYPES:
                raise ValueError(f"{where}: channel {ch.name!r} has unknown type code {ch.dtype_code}.")
            off, n_pts, sy, oy, sx, ox = struct.unpack_from("<iiffff", buf, head + _SECTION_HEADER_BYTES
                                                             + c * _SECTION_CHANNEL_BYTES)
            dtype = np.dtype(_DTYPES[ch.dtype_code])
            first = data_start + off
            if n_pts < 0 or first < 0 or (n_pts and first + (n_pts - 1) * ch.spacing + dtype.itemsize > len(buf)):
                raise ValueError(f"{where}: frame {s} channel {ch.name!r} samples lie outside the file.")
            raw = np.ndarray((n_pts,), dtype, buf, first, (ch.spacing,)) if n_pts else np.empty(0, dtype)  # [T]
            signals[ch.name] = raw.astype(np.float64) * float(sy) + float(oy)                              # [T]
            x_step[ch.name], x_offset[ch.name] = float(sx), float(ox)
        values = _values(buf, data_descs, head + _SECTION_HEADER_BYTES + n_chan * _SECTION_CHANNEL_BYTES)
        frames.append(CfsFrame(values, signals, x_step, x_offset))
    return CfsFile(tuple(channels), file_variables, tuple(frames))


def read_cfs(path: str) -> CfsFile:
    """Read a CFS file from disk (see :func:`parse_cfs`)."""
    with open(path, "rb") as handle:
        return parse_cfs(handle.read(), path)
