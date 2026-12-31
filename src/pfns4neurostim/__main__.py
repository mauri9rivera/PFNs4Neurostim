"""Package CLI: ``python -m pfns4neurostim <experiment> [options]``.

Experiments are dispatched by name so a SLURM script never imports a module path::

    python -m pfns4neurostim bo_benchmark --config configs/experiment/hyp_a_nhp.yaml
    python -m pfns4neurostim stress_sweep --config configs/experiment/stress_k2_channel_draws_nhp.yaml
    python -m pfns4neurostim stress_sweep --config configs/experiment/stress_k2_channel_draws_nhp.yaml --replot
    python -m pfns4neurostim finetune_recruitment generate --config configs/experiment/finetune_recruitment_mvp.yaml

Each runner owns its own argument parser; unknown experiment names list what is
available rather than failing obscurely.
"""
from __future__ import annotations

import sys
from typing import Callable

__all__ = ["main", "EXPERIMENTS"]


def _stress_sweep(argv: list[str]) -> int:
    """Dispatch to the Hyp B stress sweep runner.

    Args:
        argv: Remaining CLI arguments.

    Returns:
        Process exit code.
    """
    from .experiments.stress_sweep import main as runner  # noqa: PLC0415 - lazy

    return runner(argv)


def _bo_benchmark(argv: list[str]) -> int:
    """Dispatch to the models x acquisitions benchmark runner (Hyp 0 / Hyp A).

    Args:
        argv: Remaining CLI arguments.

    Returns:
        Process exit code.
    """
    from .experiments.bo_benchmark import main as runner  # noqa: PLC0415 - lazy

    return runner(argv)


def _mechanism(argv: list[str]) -> int:
    """Dispatch to the Hyp C mechanism analyses (bayes_update, placement, CKA (b), representation).

    Args:
        argv: Remaining CLI arguments.

    Returns:
        Process exit code.
    """
    from .experiments.mechanism import main as runner  # noqa: PLC0415 - lazy

    return runner(argv)


def _bed_screening(argv: list[str]) -> int:
    """Dispatch to the BED screening views of one dataset (Hyp D, task plan Step 12).

    Args:
        argv: Remaining CLI arguments.

    Returns:
        Process exit code.
    """
    from .experiments.bed_screening import main as runner  # noqa: PLC0415 - lazy

    return runner(argv)


def _bed_fetch(argv: list[str]) -> int:
    """Dispatch to the BED dataset fetcher (dry run, or a fetch approved per dataset).

    Args:
        argv: Remaining CLI arguments.

    Returns:
        Process exit code.
    """
    from .data.external.fetch import main as runner  # noqa: PLC0415 - lazy

    return runner(argv)


def _drift_diagnostics(argv: list[str]) -> int:
    """Dispatch to the descriptive drift diagnostics of the rat3 spinal sessions (Hyp E, task plan Step 2).

    Args:
        argv: Remaining CLI arguments.

    Returns:
        Process exit code.
    """
    from .experiments.drift_diagnostics import main as runner  # noqa: PLC0415 - lazy

    return runner(argv)


def _drift_forecast(argv: list[str]) -> int:
    """Dispatch to the rolling-origin next-sweep forecasts of the rat3 spinal sessions (Hyp E, task plan Step 4).

    Args:
        argv: Remaining CLI arguments.

    Returns:
        Process exit code.
    """
    from .experiments.drift_forecast import main as runner  # noqa: PLC0415 - lazy

    return runner(argv)


def _drift_forecast_sessions(argv: list[str]) -> int:
    """Dispatch to the multi-session forecasts of the synthetic drift benchmark v2 (Hyp E, task plan Step 18).

    Args:
        argv: Remaining CLI arguments.

    Returns:
        Process exit code.
    """
    from .experiments.drift_forecast_sessions import main as runner  # noqa: PLC0415 - lazy

    return runner(argv)


def _drift_tracking_speed(argv: list[str]) -> int:
    """Dispatch to the matched fast / slow tracking run of the synthetic drift benchmark v2 (Hyp E, Step 18).

    Args:
        argv: Remaining CLI arguments.

    Returns:
        Process exit code.
    """
    from .experiments.drift_tracking_speed import main as runner  # noqa: PLC0415 - lazy

    return runner(argv)


def _drift_sessions_illustration(argv: list[str]) -> int:
    """Dispatch to the forecast illustrations of the synthetic drift benchmark v2 (Hyp E, Step 18).

    Args:
        argv: Remaining CLI arguments.

    Returns:
        Process exit code.
    """
    from .experiments.drift_sessions_illustration import main as runner  # noqa: PLC0415 - lazy

    return runner(argv)


def _drift_synthetic_noise(argv: list[str]) -> int:
    """Dispatch to the A3 noise gate of the synthetic drift benchmark (Hyp E, task plan Step 16).

    Args:
        argv: Remaining CLI arguments.

    Returns:
        Process exit code.
    """
    from .analysis.drift_noise import main as runner  # noqa: PLC0415 - lazy

    return runner(argv)


def _bed_reconstruction(argv: list[str]) -> int:
    """Dispatch to the BED reconstruction run, (design, reconstructor) cells on ReconTasks (Hyp D, task plan Step 10).

    Args:
        argv: Remaining CLI arguments.

    Returns:
        Process exit code.
    """
    from .experiments.bed_reconstruction import main as runner  # noqa: PLC0415 - lazy

    return runner(argv)


def _bed_sizing(argv: list[str]) -> int:
    """Dispatch to the GPU sizing of the BED fantasy criteria on a reconstruction config's tasks (task plan Step 11).

    Args:
        argv: Remaining CLI arguments.

    Returns:
        Process exit code.
    """
    from .experiments.bed_sizing import main as runner  # noqa: PLC0415 - lazy

    return runner(argv)


def _finetune_recruitment(argv: list[str]) -> int:
    """Dispatch to the recruitment-curve finetuning (``generate`` shards | ``finetune`` TabPFN-2.5; Hyp D arm, plan Step 6).

    Args:
        argv: Remaining CLI arguments (starting with the subcommand).

    Returns:
        Process exit code.
    """
    from .experiments.finetune_recruitment import main as runner  # noqa: PLC0415 - lazy

    return runner(argv)


def _onmep_benchmark(argv: list[str]) -> int:
    """Dispatch to the onMEP comparator (arXiv 2610.15000; runs in the ``pfns4neurostim-hbmep`` environment).

    Args:
        argv: Remaining CLI arguments.

    Returns:
        Process exit code.
    """
    from .experiments.onmep_benchmark import main as runner  # noqa: PLC0415 - lazy

    return runner(argv)


#: Registered experiment runners, keyed by CLI name.
EXPERIMENTS: dict[str, Callable[[list[str]], int]] = {
    "bo_benchmark": _bo_benchmark,
    "stress_sweep": _stress_sweep,
    "mechanism": _mechanism,
    "bed_screening": _bed_screening,
    "bed_fetch": _bed_fetch,
    "drift_diagnostics": _drift_diagnostics,
    "drift_forecast": _drift_forecast,
    "drift_forecast_sessions": _drift_forecast_sessions,
    "drift_tracking_speed": _drift_tracking_speed,
    "drift_sessions_illustration": _drift_sessions_illustration,
    "drift_synthetic_noise": _drift_synthetic_noise,
    "bed_reconstruction": _bed_reconstruction,
    "bed_sizing": _bed_sizing,
    "finetune_recruitment": _finetune_recruitment,
    "onmep_benchmark": _onmep_benchmark,
}


def main(argv: list[str] | None = None) -> int:
    """Dispatch a subcommand.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        print(f"Available experiments: {', '.join(sorted(EXPERIMENTS))}")
        return 0
    name, rest = args[0], args[1:]
    if name not in EXPERIMENTS:
        print(
            f"Unknown experiment {name!r}. Available: {', '.join(sorted(EXPERIMENTS))}",
            file=sys.stderr,
        )
        return 2
    return EXPERIMENTS[name](rest)


if __name__ == "__main__":
    raise SystemExit(main())
