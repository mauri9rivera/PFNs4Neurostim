"""External (public) datasets for the BED screening (Hyp D, task plan Step 12).

* :mod:`.sources` — the committed source record of each dataset (``configs/bed_sources/<id>.yaml``).
* :mod:`.fetch` — listing and download with per-dataset approval, checksum verification and two guards
  (licence known, human-data permission recorded).
* :mod:`.schema` — :class:`~.schema.BedTrials`, the one long trial table every BED loader returns.
* :mod:`.registry` — loader name -> function returning :class:`~.schema.BedTrials`.

Plan and stop points: ``.research_assistant/docs/ideas/bed-dataset-screening-views.md``.
"""
from __future__ import annotations

__all__ = ["fetch", "registry", "schema", "sources"]
