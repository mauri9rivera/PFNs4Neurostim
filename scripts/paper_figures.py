"""Render one archival-paper figure draft from its ``configs/paper`` YAML (no experiment re-run).

    python scripts/paper_figures.py --config configs/paper/nhp_exploration_and_reconstruction.yaml
"""
from __future__ import annotations

import argparse

from pfns4neurostim.experiments.paper_figures import render


def main() -> None:
    """Parse the CLI and render."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True, help="Figure YAML (configs/paper/<title>.yaml).")
    ap.add_argument("--out-dir", default=None, help="Write here instead of the config's out_dir.")
    args = ap.parse_args()
    for path in render(args.config, out_dir=args.out_dir):
        print(path)


if __name__ == "__main__":
    main()
