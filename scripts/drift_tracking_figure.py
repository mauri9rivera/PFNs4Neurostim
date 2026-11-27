"""Render the *Within-session drift tracking* figure (archival paper, Hyp E) from the runs named in its config.

    python scripts/drift_tracking_figure.py --config configs/paper/within_session_drift_tracking.yaml
"""
from __future__ import annotations

import argparse

from pfns4neurostim.experiments.drift_forecast_figures import build_drift_tracking


def main() -> None:
    """Parse the CLI and render."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True, help="Figure YAML (configs/paper/within_session_drift_tracking.yaml).")
    ap.add_argument("--out-dir", default=None, help="Write here instead of the config's out_dir.")
    args = ap.parse_args()
    for path in build_drift_tracking(args.config, out_dir=args.out_dir):
        print(path)


if __name__ == "__main__":
    main()
