"""Render the archival-paper drift figures (Hyp E), *Spinal drift* and *Synthetic drift*, from the runs in their config.

    python scripts/drift_tracking_figure.py --config configs/paper/spinal_drift.yaml
    python scripts/drift_tracking_figure.py --config configs/paper/synthetic_drift.yaml

The config's ``kind`` (``spinal_drift`` | ``synthetic_drift``) picks the builder.
"""
from __future__ import annotations

import argparse

import yaml

from pfns4neurostim.experiments.drift_forecast_figures import DRIFT_FIGURE_BUILDERS


def main() -> None:
    """Parse the CLI and render."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True, help="Figure YAML (configs/paper/spinal_drift.yaml, synthetic_drift.yaml).")
    ap.add_argument("--out-dir", default=None, help="Write here instead of the config's out_dir.")
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as fh:
        kind = (yaml.safe_load(fh) or {}).get("kind")
    if kind not in DRIFT_FIGURE_BUILDERS:
        raise ValueError(f"{args.config}: kind {kind!r} is not one of {sorted(DRIFT_FIGURE_BUILDERS)}")
    for path in DRIFT_FIGURE_BUILDERS[kind](args.config, out_dir=args.out_dir):
        print(path)


if __name__ == "__main__":
    main()
