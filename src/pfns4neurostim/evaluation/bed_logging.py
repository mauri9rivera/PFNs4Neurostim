"""Progress logging of the BED acquisition path, switched on by an entry point's ``--bed-log`` flag (2026-11-30).

The Narval GPU pilot of the fantasy criteria (task plan Step 13) timed out at 2 h without one finished design, and left
no record of where the time went: a design cell is written only when it ends. The loggers below write as the run goes,
to stdout, so a SLURM log shows each step (and, at ``candidate``, each scored candidate) with its wall clock, the
device the network ran on and the GPU peak memory of the step.

Modes (:data:`BED_LOG_MODES`):

* ``off``: silent (the default; a CPU run of ``max_variance`` has thousands of steps);
* ``step``: one line per design start / end and per BED acquisition step;
* ``candidate``: also one line per candidate of ``eig`` / ``imse`` / ``epig``.

Logging never enters a cell identity, so it can be switched on for a run whose cells are cached.
"""
from __future__ import annotations

import logging
import os
import sys

from ..models.fantasy import BED_LOGGER_NAME

__all__ = ["BED_LOG_MODES", "configure_bed_logging", "device_banner"]

#: ``--bed-log`` value -> logging level of the ``pfns4neurostim.bed`` logger (``None`` = no handler).
BED_LOG_MODES: dict[str, int | None] = {"off": None, "step": logging.INFO, "candidate": logging.DEBUG}

_HANDLER_FLAG: str = "_pfns4neurostim_bed_handler"


def configure_bed_logging(mode: str) -> logging.Logger:
    """Attach (once) a flushed stdout handler to the BED logger at the mode's level.

    Args:
        mode: One of :data:`BED_LOG_MODES`.

    Returns:
        The BED logger.

    Raises:
        ValueError: On an unknown mode.
    """
    if mode not in BED_LOG_MODES:
        raise ValueError(f"--bed-log must be one of {sorted(BED_LOG_MODES)}, got {mode!r}.")
    logger = logging.getLogger(BED_LOGGER_NAME)
    level = BED_LOG_MODES[mode]
    for handler in [h for h in logger.handlers if getattr(h, _HANDLER_FLAG, False)]:
        logger.removeHandler(handler)
    if level is None:
        logger.setLevel(logging.WARNING)
        return logger
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("[bed %(asctime)s] %(message)s", datefmt="%H:%M:%S"))
    setattr(handler, _HANDLER_FLAG, True)
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def device_banner() -> str:
    """One line naming the torch build, the visible CUDA device(s) and the SLURM job, for the top of a run's log.

    Returns:
        The banner (torch is imported here: it is only called by entry points that run a TabPFN design anyway).
    """
    import torch  # noqa: PLC0415 - heavy import

    parts = [f"torch {torch.__version__}"]
    if torch.cuda.is_available():
        names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        parts.append(f"CUDA {torch.version.cuda}: {', '.join(names)} ({total:.1f} GiB on device 0)")
    else:
        parts.append("no CUDA device")
    parts.append(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')}")
    parts.append(f"SLURM_JOB_ID={os.environ.get('SLURM_JOB_ID', 'none')}")
    return "; ".join(parts)
