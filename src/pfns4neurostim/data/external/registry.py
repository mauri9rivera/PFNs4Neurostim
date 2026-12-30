"""BED loader registry: loader name -> function returning :class:`~.schema.BedTrials`.

A loader's name is also the ``source_id`` of the table it returns (the run directory is named after it). Each
entry imports its module only when called, so a dataset's optional readers never load for another dataset. A
new dataset is one line in :data:`LOADERS` (``configs/bed_sources/README.md``, "Adding a dataset").
"""
from __future__ import annotations

import importlib
from typing import Any, Callable

from .schema import BedTrials

__all__ = ["LOADERS", "load"]


def _lazy(module: str, function: str) -> Callable[..., BedTrials]:
    """A loader that imports ``data/loaders/<module>.py`` on first call."""

    def call(**kwargs: Any) -> BedTrials:
        return getattr(importlib.import_module(f"..loaders.{module}", __package__), function)(**kwargs)

    return call


#: Registered loaders (name == source_id of the returned table).
LOADERS: dict[str, Callable[..., BedTrials]] = {
    "5d_rat_slice": _lazy("bed_5d_rat", "load_5d_rat_slice"),
    "inhouse_7x7x7x10": _lazy("bed_inhouse_waveform", "load_inhouse_7x7x7x10"),
    "hbmep_rat": _lazy("bed_hbmep_rat", "load_hbmep_rat"),
    "hbmep_tms": _lazy("bed_hbmep_tms", "load_hbmep_tms"),
    "sparc9": _lazy("bed_sparc9", "load_sparc9"),
    "ninds_tms": _lazy("bed_ninds_tms", "load_ninds_tms"),
}


def load(name: str, **kwargs: Any) -> BedTrials:
    """Run a registered loader.

    Args:
        name: Loader name.
        **kwargs: Loader arguments (from the experiment config).

    Returns:
        The trial table.

    Raises:
        KeyError: For an unregistered loader.
    """
    if name not in LOADERS:
        raise KeyError(f"Unknown BED loader {name!r}; registered: {sorted(LOADERS)}.")
    return LOADERS[name](**kwargs)
