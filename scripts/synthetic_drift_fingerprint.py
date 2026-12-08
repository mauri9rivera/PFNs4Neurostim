"""Print a fingerprint of the synthetic drift sessions a drift_forecast config generates (read-only).

The synthetic cell identity hashes the ``synthetic`` config block, not the generated trials, so two machines whose
numpy / scipy draw different numbers from the same seeds would write cells under the same keys for different data.
Run this on both machines before sharing one grid between them; the fingerprints must match.

    python scripts/synthetic_drift_fingerprint.py --config configs/experiment/drift_forecast_synthetic.yaml
"""
from __future__ import annotations

import argparse
import hashlib
from typing import Sequence

import numpy as np

from pfns4neurostim.experiments.drift_forecast import load_drift_forecast_config, load_sessions

#: Decimals kept before hashing the responses: absorbs last-bit differences between BLAS builds, not real ones.
DEFAULT_DECIMALS: int = 9


def fingerprint(config: str, decimals: int, overrides: Sequence[str]) -> dict[str, str]:
    """Per implant, the md5 of its trial table (electrode order, y and mu rounded to ``decimals``).

    Args:
        config: drift_forecast config path (``dataset: synthetic``).
        decimals: Rounding applied to ``y`` and ``mu`` before hashing.
        overrides: Dotted ``key=value`` overrides.

    Returns:
        Implant id -> 12-character md5 prefix.

    Raises:
        ValueError: If the config is not a synthetic one.
    """
    cfg = load_drift_forecast_config(config, list(overrides))
    if cfg.dataset != "synthetic":
        raise ValueError(f"{config}: dataset is {cfg.dataset!r}, not 'synthetic'.")
    out = {}
    for implant, session in load_sessions(cfg.raw).items():
        t = session.trials.sort_values(["muscle", "j"])
        digest = hashlib.md5()
        digest.update(t["muscle"].str.cat(sep=",").encode())
        digest.update(t["electrode"].to_numpy(np.int64).tobytes())                          # [N]
        digest.update(np.round(t[["y", "mu"]].to_numpy(np.float64), decimals).tobytes())    # [N, 2]
        out[implant] = digest.hexdigest()[:12]
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point.

    Args:
        argv: Arguments.

    Returns:
        Exit code.
    """
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", required=True)
    p.add_argument("--decimals", type=int, default=DEFAULT_DECIMALS)
    p.add_argument("--set", nargs="*", default=[], help="dotted key=value overrides")
    args = p.parse_args(list(argv) if argv is not None else None)
    for implant, digest in fingerprint(args.config, args.decimals, args.set).items():
        print(f"{implant} {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
