"""Cell identities that must not move: the single update-analysis run (``bayes_update/nhp/matern52_adam`` since 2026-12-24).

Since 2026-11-22 one config produces it (``mechanism_bayes_update_nhp.yaml``: t 30-160, 10 draws, K2 level 1, 22 NHP
channels, plus the t = 40 exemplar). Its cells were computed on Narval for OMEGA Phase 1 (refinement and long-t
extension), and the run is assembled from them with ``--only-cached``. A change to anything that enters a cell's
identity would orphan them. The digests are computed by requesting every cell with a recording cell store (nothing
computed). Needs the NHP data on disk (skipped otherwise): the identities hold the real channel labels and the data
cohort stamp.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Callable

import pytest

from pfns4neurostim.evaluation import cache
from pfns4neurostim.experiments import mechanism

#: ``(config, kind) -> (n cells, md5 of the sorted cell keys)``, pinned 2026-11-22 when the Phase 1 runs were folded into
#: one (1,982 cells, all served from the cache). The pre-amendment grid's pins (config archived the same day) are in git
#: history; they moved deliberately on 2026-10-28 (GP restart rule), 2026-11-05 (CDF readouts) and 2026-12-24 (GP-MLL and
#: GP-fixed on Matern-5/2, GP-MLL fitted with Adam; tag matern52_adam, so the 2026-11-22 cells stay cached but unused).
EXPECTED: dict[tuple[str, str], tuple[int, str]] = {
    ("mechanism_bayes_update_nhp", "cell"): (1980, "42bbad0f2141d15a588b20c24384ff91"),
    ("mechanism_bayes_update_nhp", "exemplar"): (1, "f446dad0b2fda79b3e8cf7fc3e8a6b8e"),
    ("mechanism_bayes_update_nhp", "c1_exemplar"): (1, "e0e6193076790e5eacf0b50c73dcee44"),
}

_NHP_DATA = os.path.join("data", "monkeys")


def _requested(config: str, tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> dict[str, list[str]]:
    """Every cell key a config requests, by kind, with a store that records and computes nothing."""
    keys: dict[str, list[str]] = {}

    def record(self: Any, dataset: str, experiment: str, identity: dict[str, Any], label: str,
               compute: Callable[[], Any]) -> None:
        keys.setdefault(str(identity.get("kind")), []).append(cache.cell_key(identity))
        return None

    from pfns4neurostim.visualization import mechanism as figs

    monkeypatch.setattr(cache.CellStore, "run", record)
    monkeypatch.setattr(figs, "render_bayes_update", lambda out: [])
    mechanism.run_mechanism(f"configs/experiment/{config}.yaml", [f"output_root={tmp_path.as_posix()}"])
    return keys


@pytest.mark.skipif(not os.path.isdir(_NHP_DATA), reason="NHP data not on disk")
@pytest.mark.parametrize("config", sorted({c for c, _ in EXPECTED}))
def test_cell_identities_are_unchanged_since_the_gp_restart_rule(config: str, tmp_path: Any,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    keys = _requested(config, tmp_path, monkeypatch)
    for (cfg, kind), (n, digest) in EXPECTED.items():
        if cfg != config:
            continue
        got = sorted(keys.get(kind, []))
        assert len(got) == n, f"{config}:{kind}: {len(got)} cells requested, expected {n}"
        assert hashlib.md5(json.dumps(got).encode()).hexdigest() == digest, f"{config}:{kind} identities moved"
