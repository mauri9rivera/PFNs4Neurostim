"""Driver of the onMEP comparator (arXiv 2610.15000; :mod:`~pfns4neurostim.models.baselines.onmep`).

Two protocols, selected by ``protocol`` in the config:

* ``simulated``: the paper's simulated-truth protocol (sections 4.3-4.4) for one muscle. New participants are drawn
  from the population level of hbMEP's hierarchical model fitted on the 14 uninjured TMS participants, every design
  starts from the same 8 zero-intensity samples and 3 uniform stimuli, and **every design is scored with the same
  Bayesian model** fitted on what it acquired (Results 2.1). Endpoints: threshold error ``e_a`` first, then curve error
  ``e_y`` (section 4.3), plus the mean log predictive density of fresh noisy responses (ours).
* ``pool``: the same designs on recorded :class:`~pfns4neurostim.data.bed_tasks.ReconTask` pools, with the trial
  serving, initial design, seeds and readouts of :mod:`~pfns4neurostim.evaluation.reconstruction`
  (:func:`run_pool_design` is the entry point for one task).

Randomness: the response noise at count ``n`` of a subject is one stream whatever the design, and so are the NUTS and
acquisition seeds, so designs are paired and are identical at ``n = 3``.

**Adding other models (TabPFN).** They live in another environment, so each design's sequence is written to
``cells/<unit>__<design>.npz`` (``x``, ``y``; the first ``n_zero`` entries are the zero-intensity samples) and the truth
and held-out responses to ``units/<unit>.npz``. A model fitted on the first ``n_zero + n`` entries and scored on
``x_heldout, y_heldout`` gives a row comparable with the ``heldout_log_density`` of ``steps.csv``.

    python -m pfns4neurostim onmep_benchmark --config configs/experiment/finetuning/onmep_simulated.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from ..config import apply_overrides, load_extended_yaml
from ..data.bed_tasks import ReconTask
from ..evaluation import reconstruction as rc
from ..models.baselines.onmep import (PARAMS, AcquisitionEvaluator, OnmepModel, curve_mean, ml_pest_estimate,
                                      nested_uniform_sequence, predictive_error, threshold_error)
from ..seeding import rng_for, seed_for

__all__ = ["load_config", "Proposer", "simulate_responses", "draw_subject", "fit_population", "run_simulated_design",
           "pool_intensity", "run_pool_design", "summarise", "run", "main"]

PROTOCOLS: tuple[str, ...] = ("simulated", "pool")
DESIGN_KINDS: tuple[str, ...] = ("eig", "focused_eig", "evr", "uniform", "ml_pest")
#: Kinds that propose from the posterior (they need a fit at every step).
POSTERIOR_KINDS: tuple[str, ...] = ("eig", "focused_eig", "evr")
X_RULES: tuple[str, ...] = ("identity", "fraction_of_max")
_KEYS: set[str] = {"experiment", "protocol", "seed", "data_root", "output_root", "condition", "tag", "runtime", "model",
                   "grid", "initial", "budget", "score_at", "uniform", "designs", "run_designs", "acquisition", "truth",
                   "endpoints", "heldout"}
#: Config entries that change what is run or where, not the value of any cell (left out of the run identity).
_NOT_IDENTITY: tuple[str, ...] = ("run_designs", "runtime", "data_root", "output_root", "condition", "tag")
#: hbMEP hyper-parameter sites of ``StandardHB``: scale of each half-normal parameter.
_SCALED: tuple[str, ...] = ("b", "g", "h", "v", "c1", "c2")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def load_config(path: str, overrides: Sequence[str] = ()) -> dict[str, Any]:
    """Read and check an onMEP config (``extends`` overlays and ``--set`` overrides supported).

    Args:
        path: YAML path.
        overrides: ``dotted.key=value`` tokens.

    Returns:
        The resolved mapping.

    Raises:
        ValueError: On unknown or missing keys, an unknown protocol or design, or an inconsistent budget.
    """
    cfg = apply_overrides(load_extended_yaml(path), overrides)
    if cfg.get("experiment") != "onmep_benchmark" or cfg.get("protocol") not in PROTOCOLS:
        raise ValueError(f"{path}: need experiment: onmep_benchmark and protocol in {PROTOCOLS}.")
    expected = _KEYS | ({"pool"} if cfg["protocol"] == "pool" else set())
    if set(cfg) != expected:
        raise ValueError(f"{path}: unknown keys {sorted(set(cfg) - expected)}, missing {sorted(expected - set(cfg))}.")
    designs = cfg["designs"]
    for name in cfg["run_designs"] or list(designs):
        if name not in designs or designs[name].get("kind") not in DESIGN_KINDS:
            raise ValueError(f"{path}: design {name!r} is not declared with a kind in {DESIGN_KINDS}.")
        if cfg["protocol"] == "pool" and designs[name]["kind"] == "ml_pest":
            raise ValueError(f"{path}: ml_pest needs a 50 uV cutoff and is not defined on recorded pools.")
    if not 1 <= int(cfg["initial"]["n_uniform"]) <= int(cfg["budget"]):
        raise ValueError(f"{path}: need 1 <= initial.n_uniform <= budget.")
    if cfg["protocol"] == "simulated":
        steps = [int(n) for n in cfg["score_at"]]
        if steps != sorted(set(steps)) or steps[0] < int(cfg["initial"]["n_uniform"]):
            raise ValueError(f"{path}: score_at must increase from at least initial.n_uniform.")
    elif cfg["pool"]["x_rule"] not in X_RULES:
        raise ValueError(f"{path}: pool.x_rule must be one of {X_RULES}.")
    return cfg


def _configure_runtime(cfg: Mapping[str, Any]) -> None:
    """Pin the process to ``runtime.num_cores`` cores and give jax one host device per chain (before jax starts)."""
    cores = cfg["runtime"]["num_cores"]
    if cores is not None:
        n = min(int(cores), os.cpu_count() or 1)
        if hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:n])
        elif sys.platform == "win32":
            import ctypes  # noqa: PLC0415

            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            if not k32.SetProcessAffinityMask(ctypes.c_void_p(k32.GetCurrentProcess()), ctypes.c_size_t(2 ** n - 1)):
                raise RuntimeError("could not set the process affinity.")
    if "jax" not in sys.modules:                                                    # hbmep only sets a default
        os.environ["XLA_FLAGS"] = f"--xla_force_host_platform_device_count={int(cfg['model']['num_chains'])}"


def _identity(cfg: Mapping[str, Any], bed: Mapping[str, Any] | None = None) -> str:
    """Hash of every setting that changes a cell's values (with the BED run's protocol keys for a pool run)."""
    d = {k: v for k, v in cfg.items() if k not in _NOT_IDENTITY}
    d["truth"] = {k: v for k, v in d["truth"].items() if k != "n_subjects"}
    if "pool" in d:
        d["pool"] = {k: v for k, v in d["pool"].items() if k not in ("n_reps", "max_tasks")}
    if bed is not None:
        d["bed"] = {"args": bed["tasks"]["args"], "min_sites": bed["readouts"]["min_sites"],
                    "floor_nats": bed["figures"]["elpd"]["floor_nats"],
                    **{k: bed[k] for k in ("seed", "budget", "n_init", "requery")}}
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Simulated truth
# ---------------------------------------------------------------------------
def simulate_responses(x: np.ndarray, theta: Mapping[str, float], rng: np.random.Generator) -> np.ndarray:
    """Noisy responses of the generative model (Eq 11-12, hard rectifier).

    Args:
        x: Intensities, shape [n].
        theta: The seven true parameters.
        rng: Generator.

    Returns:
        Responses, shape [n], all > 0.

    Raises:
        RuntimeError: If a response is not a positive finite number.
    """
    mu = curve_mean(np.asarray(x, dtype=np.float64), theta)                         # [n]
    beta = 1.0 / theta["c1"] + 1.0 / (theta["c2"] * mu)                             # [n] rate
    y = rng.gamma(shape=mu * beta, scale=1.0 / beta)                                # [n]
    if not (np.isfinite(y).all() and (y > 0.0).all()):
        raise RuntimeError(f"simulated response(s) not positive and finite for {dict(theta)}.")
    return y


def fit_population(cfg: Mapping[str, Any], cache_dir: str) -> dict[str, np.ndarray]:
    """Posterior draws of the population parameters: hbMEP's ``StandardHB`` on the uninjured TMS participants.

    Args:
        cfg: The resolved config (``truth.population``).
        cache_dir: The fit is stored here, keyed by its settings and the data file's content.

    Returns:
        ``a_loc``, ``a_scale`` and ``<p>_scale`` for ``p`` in b, g, h, v, c1, c2; each shape [draws].

    Raises:
        ValueError: If a response is missing or not positive.
        RuntimeError: On a non-finite draw.
    """
    p = cfg["truth"]["population"]
    path = os.path.join(str(cfg["data_root"]), str(p["csv"]))
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    key = hashlib.sha256(json.dumps([p, digest, cfg["seed"]], sort_keys=True).encode()).hexdigest()[:12]
    cache = os.path.join(cache_dir, f"population_{key}.npz")
    if os.path.exists(cache):
        with np.load(cache) as z:
            return {k: z[k] for k in z.files}
    import hbmep  # noqa: F401, PLC0415 - sets up jax
    import jax  # noqa: PLC0415
    from hbmep.infer import run as hb_run  # noqa: PLC0415
    from hbmep.model.standard import StandardHB  # noqa: PLC0415
    from hbmep.util import site  # noqa: PLC0415
    from numpyro.diagnostics import split_gelman_rubin  # noqa: PLC0415

    df = pd.read_csv(path, usecols=["TMSInt", "participant", "participant_condition", p["response"]])
    df = df[df["participant_condition"] == p["condition"]]
    codes, subjects = pd.factorize(df["participant"], sort=True)
    x, y = df["TMSInt"].to_numpy(dtype=np.float64), df[p["response"]].to_numpy(dtype=np.float64)    # [N], [N]
    if not (len(df) and np.isfinite(x).all() and np.isfinite(y).all() and (y > 0.0).all()):
        raise ValueError(f"{path}: {p['response']} of {p['condition']} must be present, finite and positive.")
    model = StandardHB()
    model.response = [p["response"]]
    mcmc = hb_run(jax.random.key(seed_for("onmep", "population", base_seed=cfg["seed"])), model.rectified_logistic,
                  x[:, None], codes[:, None].astype(np.int64), y[:, None],
                  nuts_kw={"target_accept_prob": float(p["target_accept_prob"]),
                           "max_tree_depth": int(p["max_tree_depth"])},
                  mcmc_kw={"num_chains": int(p["num_chains"]), "num_warmup": int(p["num_warmup"]),
                           "num_samples": int(p["num_samples"]), "progress_bar": False}, extra_fields=("diverging",))
    s = mcmc.get_samples(group_by_chain=True)
    sites = {"a_loc": str(site.a.loc), "a_scale": str(site.a.scale),
             **{f"{k}_scale": str(getattr(site, k).scale) for k in _SCALED}}
    grouped = {k: np.asarray(s[v], dtype=np.float64) for k, v in sites.items()}     # [C, D] each
    if not all(np.isfinite(v).all() for v in grouped.values()):
        raise RuntimeError("non-finite population draws.")
    out = {k: v.reshape(-1) for k, v in grouped.items()}
    out["max_rhat"] = np.array([max(float(split_gelman_rubin(v)) for v in grouped.values())])
    out["divergences"] = np.array([float(np.asarray(mcmc.get_extra_fields()["diverging"]).sum())])
    out["n_participants"] = np.array([float(len(subjects))])
    os.makedirs(cache_dir, exist_ok=True)
    np.savez(cache, **out)
    print(f"population fit: {len(subjects)} participants, {len(df)} responses, max R-hat {out['max_rhat'][0]:.3f}, "
          f"{int(out['divergences'][0])} divergences; medians "
          + ", ".join(f"{k} {np.median(v):.3g}" for k, v in out.items() if k.endswith(("loc", "scale"))), flush=True)
    return out


def draw_subject(cfg: Mapping[str, Any], subject: int, population: Mapping[str, np.ndarray] | None) -> dict[str, float]:
    """True parameters of one simulated participant.

    One population draw per subject (so the population uncertainty is carried, as in [44] section 4.3), then one
    participant from ``StandardHB``'s participant level, redrawn until ``g < g_max`` and ``a`` is inside ``a_range``.

    Args:
        cfg: The resolved config (``truth``).
        subject: Subject index.
        population: :func:`fit_population`, or None with ``truth.source: fixed``.

    Returns:
        The seven parameters.

    Raises:
        RuntimeError: If no admissible participant is found in ``max_tries`` draws.
        ValueError: On an unknown source.
    """
    t = cfg["truth"]
    if t["source"] == "fixed":
        return {k: float(t["fixed"][k]) for k in PARAMS}
    if t["source"] != "population" or population is None:
        raise ValueError(f"truth.source {t['source']!r} must be population (with a fit) or fixed.")
    rng = rng_for("onmep", "subject", subject, base_seed=cfg["seed"])
    i = int(rng.integers(population["a_loc"].size))
    lo, hi = (float(v) for v in t["a_range"])
    for _ in range(int(t["max_tries"])):
        a = rng.normal(population["a_loc"][i], population["a_scale"][i])            # a <= lo is the truncation at 0
        theta = {"a": float(a), **{k: float(population[f"{k}_scale"][i] * abs(rng.standard_normal())) for k in _SCALED}}
        if max(lo, 0.0) < a < hi and theta["g"] < float(t["g_max"]):
            return theta
    raise RuntimeError(f"subject {subject}: no admissible participant in {t['max_tries']} draws.")


# ---------------------------------------------------------------------------
# Designs
# ---------------------------------------------------------------------------
class Proposer:
    """Chooses the next intensity of one design; built once per run so compiled acquisitions are reused.

    Args:
        spec: The design's config block (``kind`` and its settings).
        model: The Bayesian model (posterior designs read its draws and likelihood).
        cfg: The resolved config (``acquisition``, ``uniform``, ``grid``, ``seed``).
    """

    def __init__(self, spec: Mapping[str, Any], model: OnmepModel, cfg: Mapping[str, Any]) -> None:
        self.kind = str(spec["kind"])
        extra = {k: v for k, v in spec.items() if k != "kind"}
        self._model, self._x_max, self._seed = model, float(cfg["grid"]["x_max"]), int(cfg["seed"])
        self._eval: AcquisitionEvaluator | None = None
        if self.kind in POSTERIOR_KINDS:
            focus = extra.pop("focus", ())
            self._eval = AcquisitionEvaluator(model.likelihood, self.kind, focus, **cfg["acquisition"])
        elif self.kind == "uniform":
            self._sequence = nested_uniform_sequence(int(cfg["budget"]), x_max=int(self._x_max), **cfg["uniform"])
        elif self.kind == "ml_pest":
            self._pest, extra = extra, {}
        if extra:
            raise ValueError(f"design kind {self.kind}: unknown settings {sorted(extra)}.")

    @property
    def needs_fit(self) -> bool:
        """Whether a posterior is needed at every step."""
        return self._eval is not None

    def propose(self, x: np.ndarray, y: np.ndarray, n: int, candidates: np.ndarray, available: np.ndarray,
                unit: str) -> tuple[int, dict[str, float]]:
        """The next stimulus.

        Args:
            x: Intensities so far (model units, zero-intensity samples included), shape [m].
            y: Responses so far, shape [m].
            n: Position in the uniform sequence to read (the number of its stimuli already used).
            candidates: Candidate intensities, shape [M].
            available: Which candidates may be chosen, shape [M] bool.
            unit: Seed label of the subject or task repetition.

        Returns:
            ``(candidate index, record)``; the record holds the acquisition maximum and its Monte Carlo SE, NaN for the
            designs without one.
        """
        if not available.any():
            raise RuntimeError(f"{unit}: no candidate left.")
        if self._eval is not None:
            value, se = self._eval(self._model.draws, candidates,
                                   seed_for("onmep", "acq", unit, n, base_seed=self._seed))     # [M], [M]
            i = int(np.argmax(np.where(available, value, -np.inf)))
            return i, {"acq_value": float(value[i]), "acq_se": float(se[i])}
        target = (float(self._sequence[n]) if self.kind == "uniform"
                  else ml_pest_estimate(x, y, t_max=self._x_max, **self._pest))
        i = int(np.argmin(np.where(available, np.abs(candidates - target), np.inf)))            # nearest candidate
        return i, {"acq_value": float("nan"), "acq_se": float("nan")}


def run_simulated_design(cfg: Mapping[str, Any], name: str, proposer: Proposer, model: OnmepModel, subject: int,
                         truth: Mapping[str, float], heldout: tuple[np.ndarray, np.ndarray]
                         ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """One design on one simulated subject (sections 4.3-4.4).

    Args:
        cfg: The resolved config.
        name: Design name.
        proposer: Its proposer.
        model: The Bayesian model, refitted from scratch at every fit.
        subject: Subject index (seeds).
        truth: True parameters.
        heldout: Held-out ``(x [N], y [N])``.

    Returns:
        ``(one row per fitted or proposed step, x [n_zero + budget], y [n_zero + budget])``.
    """
    seed, unit = int(cfg["seed"]), f"s{subject:05d}"
    grid = cfg["grid"]
    candidates = np.linspace(float(grid["x_min"]), float(grid["x_max"]), int(grid["n_points"]))     # [M]
    n_zero, n0, budget = int(cfg["initial"]["n_zero"]), int(cfg["initial"]["n_uniform"]), int(cfg["budget"])
    score_at = {int(n) for n in cfg["score_at"] if int(n) <= budget}

    def respond(x: float, n: int) -> float:
        """The response to counted stimulus n (1-based): one noise stream per count, whatever the design."""
        return float(simulate_responses(np.array([x]), truth, rng_for("onmep", "obs", unit, n, base_seed=seed))[0])

    xs = [0.0] * n_zero
    ys = simulate_responses(np.zeros(n_zero), truth, rng_for("onmep", "zero", unit, base_seed=seed)).tolist()
    for n, x in enumerate(nested_uniform_sequence(n0, x_max=int(grid["x_max"]), **cfg["uniform"]), start=1):
        xs.append(float(x))
        ys.append(respond(float(x), n))
    rows: list[dict[str, Any]] = []
    available = np.ones(candidates.size, dtype=bool)                                # a level may be repeated
    for n in range(n0, budget + 1):
        x_obs, y_obs = np.asarray(xs), np.asarray(ys)                               # [n_zero + n]
        more, score = n < budget, n in score_at
        row: dict[str, Any] = {"unit": unit, "design": name, "model": "onmep", "n": n, "scored": score}
        if score or (more and proposer.needs_fit):
            model.fit(x_obs, y_obs, seed=seed_for("onmep", "nuts", unit, n, base_seed=seed))
            row.update(model.fit_diagnostics())
        if score:
            e_a = threshold_error(truth, model.draws)
            e_y = predictive_error(truth, model.draws, float(grid["x_max"]), int(cfg["endpoints"]["n_grid"]))
            lpd = model.log_density(*heldout)                                       # [N]
            row.update(threshold_error=e_a, predictive_error=e_y, rel_threshold_error=100.0 * e_a / truth["a"],
                       rel_predictive_error=100.0 * e_y / (float(grid["x_max"]) - truth["a"]),
                       heldout_log_density=float(lpd.mean()), heldout_log_density_min=float(lpd.min()))
        if more:
            t0 = time.perf_counter()
            i, record = proposer.propose(x_obs, y_obs, n, candidates, available, unit)
            row.update(record, x_next=float(candidates[i]), propose_time_s=time.perf_counter() - t0)
            xs.append(float(candidates[i]))
            ys.append(respond(float(candidates[i]), n + 1))
        rows.append(row)
    return pd.DataFrame(rows), np.asarray(xs), np.asarray(ys)


# ---------------------------------------------------------------------------
# Recorded pools
# ---------------------------------------------------------------------------
def pool_intensity(task: ReconTask, rule: str) -> np.ndarray:
    """Site intensities in the unit of the priors (0-100).

    Args:
        task: A task with one stimulation axis.
        rule: ``identity`` (already % MSO) or ``fraction_of_max`` (``100 x / max x``: zero stays "no stimulation").

    Returns:
        Intensities, shape [S].

    Raises:
        ValueError: On a task with several axes, a negative intensity or an unknown rule.
    """
    X = np.asarray(task.X_sites, dtype=np.float64)                                  # [S, D]
    if X.shape[1] != 1 or (X < 0.0).any() or rule not in X_RULES:
        raise ValueError(f"{task.task_id}: need one axis, intensities >= 0 and a rule in {X_RULES}.")
    return X[:, 0] if rule == "identity" else 100.0 * X[:, 0] / X[:, 0].max()


def run_pool_design(task: ReconTask, proposer: Proposer, model: OnmepModel, *, rep: int, seed: int, budget: int,
                    n_init: int, requery: bool, x_rule: str, min_sites: int, floor_nats: float,
                    name: str = "onmep") -> tuple[pd.DataFrame, rc.QuerySequence]:
    """Run one onMEP design on one recorded ``(x, y)`` pool, scoring the model on it after every query.

    Trials are served by the BED module's own :class:`~pfns4neurostim.evaluation.reconstruction.TrialServer` and the
    initial sites come from its generator, so a design here starts exactly like the BED run's designs of the same task,
    repetition and seed, and the returned sequence can be given to any of its reconstructors.

    Args:
        task: The recorded pool (one stimulation axis, positive responses).
        proposer: The design.
        model: The Bayesian model (``y_rule: observed_max`` unless the responses are in mV).
        rep: Repetition index.
        seed: Base seed (the BED run's).
        budget: Total queries, initial ones included.
        n_init: Initial queries.
        requery: Whether a site may serve its further recorded trials.
        x_rule: See :func:`pool_intensity`.
        min_sites: Fewest sites for the rank readout.
        floor_nats: Per-trial floor of the range-normalised log density (the BED run's ELPD rule).
        name: Design name written to the rows.

    Returns:
        ``(one row per prefix n_init .. budget, the query sequence)``; readouts as in the BED run, on every site.
        ``lpd_mean``, ``n_floored`` and ``n_neginf`` are the columns of the BED run's ``tables/elpd.csv`` (floored mean
        over the unseen trials, raw units); ``heldout_log_density`` is the same mean without the floor. The unseen
        trials depend on the design, as in the BED run.

    Raises:
        ValueError: If the pool cannot serve the budget.
    """
    from ..evaluation.predictive_density import floor_log_density, heldout_trials  # noqa: PLC0415

    x_sites = pool_intensity(task, x_rule)                                          # [S]
    truth, span = task.targets(), float(np.ptp(task.targets()))                     # [S]
    server, sites = rc.TrialServer(task, requery), np.arange(task.n_sites)
    if not 1 <= n_init < budget or n_init > sites.size or budget > server.capacity(sites):
        raise ValueError(f"{task.task_id}: n_init {n_init} and budget {budget} do not fit {sites.size} sites "
                         f"({server.capacity(sites)} queries).")
    unit = f"{task.task_id}|rep{rep}"
    seq = rc.QuerySequence(kind="active", n_init=int(n_init))

    def observe(site: int) -> None:
        value, trial = server.draw(site)
        seq.pool_indices.append(site)
        seq.site_indices.append(site)
        seq.trial_indices.append(trial)
        seq.values.append(value)

    for s in rc.init_rng(task, rep, seed).choice(sites.size, size=n_init, replace=False):
        observe(int(s))
    rows: list[dict[str, Any]] = []
    for n in range(n_init, budget + 1):
        x_obs, y_obs = x_sites[seq.site_indices], np.asarray(seq.values)            # [n], [n]
        model.fit(x_obs, y_obs, seed=seed_for("onmep", "nuts", unit, n, base_seed=seed))
        mean, std = model.predict(x_sites)                                          # [S], [S] raw units
        row: dict[str, Any] = {"unit": unit, "design": name, "model": "onmep", "n": n, "scored": True,
                               **model.fit_diagnostics(),
                               **{f"{k}_all": f(truth, mean, std, span, min_sites) for k, f in rc.READOUTS.items()}}
        out_sites, out_y = heldout_trials(task, seq, n)                             # [N], [N] unseen trials
        lpd = model.log_density(x_sites[out_sites], out_y)                          # [N]
        floored = floor_log_density(lpd, task, floor_nats)
        row.update(heldout_log_density=float(lpd.mean()), lpd_mean=float(floored.lpd.mean()),
                   n_floored=floored.n_floored, n_neginf=floored.n_neginf)
        if n < budget:
            t0 = time.perf_counter()
            available = np.array([server.available(int(s)) for s in sites])         # [S]
            i, record = proposer.propose(x_obs, y_obs, n - n_init, x_sites, available, unit)
            row.update(record, x_next=float(x_sites[i]), propose_time_s=time.perf_counter() - t0)
            observe(i)
            seq.step_times_s.append(float(row["propose_time_s"] + row["onmep_fit_time_s"]))
        rows.append(row)
    return pd.DataFrame(rows), seq


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def summarise(steps: pd.DataFrame) -> pd.DataFrame:
    """Mean, standard error and count of every endpoint, per design and n (scored rows)."""
    df = steps[steps["scored"]]
    metrics = [c for c in ("threshold_error", "predictive_error", "rel_threshold_error", "rel_predictive_error",
                           "heldout_log_density", "lpd_mean", "rmse_norm_all", "r2_all") if c in df]
    g = df.groupby(["design", "n"], sort=True)
    out = pd.concat({m: g[m].agg(["mean", "sem"]) for m in metrics}, axis=1)
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    out["n_units"] = g["unit"].nunique()
    return out.reset_index()


def run(cfg: dict[str, Any], units: tuple[int, int] | None = None) -> str:
    """Run every missing (unit, design) cell, then rebuild ``steps.csv`` and ``summary.csv`` from all cells present.

    Args:
        cfg: The resolved config.
        units: Half-open range of subject (or task x repetition) indices to run; None = all.

    Returns:
        The run directory.

    Raises:
        RuntimeError: If the run directory holds cells of another configuration.
    """
    _configure_runtime(cfg)
    run_dir = os.path.join(str(cfg["output_root"]), str(cfg["condition"]), str(cfg["tag"]))
    pool = cfg["protocol"] == "pool"
    bed_cfg: Any = None
    if pool:
        from .bed_reconstruction import build_tasks, load_bed_reconstruction_config  # noqa: PLC0415

        bed_cfg = load_bed_reconstruction_config(cfg["pool"]["bed_config"], [f"data_root={cfg['data_root']}"])
    bed = bed_cfg.raw if pool else None
    ident, ident_path = _identity(cfg, bed), os.path.join(run_dir, "identity.txt")
    if os.path.exists(ident_path):
        with open(ident_path, encoding="utf-8") as f:
            if f.read().strip() != ident:
                raise RuntimeError(f"{run_dir} holds cells of another configuration; use another tag.")
    for sub in ("cells", "units"):
        os.makedirs(os.path.join(run_dir, sub), exist_ok=True)
    with open(ident_path, "w", encoding="utf-8") as f:
        f.write(ident + "\n")
    with open(os.path.join(run_dir, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    model = OnmepModel(seed=int(cfg["seed"]), **cfg["model"])
    names = list(cfg["run_designs"] or cfg["designs"])
    items: list[Any]
    population: dict[str, np.ndarray] | None = None
    if pool:
        tasks = build_tasks(bed_cfg)[: cfg["pool"]["max_tasks"]]
        items = [(t, r) for t in tasks for r in range(int(cfg["pool"]["n_reps"] or bed["n_reps"]))]
        cfg = {**cfg, "budget": int(bed["budget"])}                                 # length of the uniform sequence
    else:
        items = list(range(int(cfg["truth"]["n_subjects"])))
        if cfg["truth"]["source"] == "population":
            population = fit_population(cfg, str(cfg["output_root"]))
    proposers = {n: Proposer(cfg["designs"][n], model, cfg) for n in names}
    lo, hi = units if units is not None else (0, len(items))
    for idx in range(lo, min(hi, len(items))):
        unit = f"s{idx:05d}" if not pool else f"{items[idx][0].task_id.replace('/', '_')}__rep{items[idx][1]}"
        stems = {n: os.path.join(run_dir, "cells", f"{unit}__{n}") for n in names}
        todo = [n for n in names if not os.path.exists(stems[n] + ".csv")]
        if not todo:
            continue
        if not pool:
            truth = draw_subject(cfg, idx, population)
            rng = rng_for("onmep", "heldout", idx, base_seed=int(cfg["seed"]))
            x_lo, x_hi = float(cfg["grid"]["x_min"]), float(cfg["grid"]["x_max"])
            x_h = rng.uniform(x_lo, x_hi, int(cfg["heldout"]["n"]))                 # [N]
            y_h = simulate_responses(x_h, truth, rng)                               # [N]
            np.savez(os.path.join(run_dir, "units", f"{unit}.npz"), x_heldout=x_h, y_heldout=y_h,
                     n_zero=int(cfg["initial"]["n_zero"]), **{f"true_{k}": v for k, v in truth.items()})
        for n in todo:
            t0 = time.perf_counter()
            if pool:
                task, rep = items[idx]
                steps, seq = run_pool_design(
                    task, proposers[n], model, rep=rep, seed=int(bed["seed"]), budget=int(bed["budget"]),
                    n_init=int(bed["n_init"]), requery=bool(bed["requery"]), x_rule=str(cfg["pool"]["x_rule"]),
                    min_sites=int(bed["readouts"]["min_sites"]),
                    floor_nats=float(bed["figures"]["elpd"]["floor_nats"]), name=n)
                arrays = {"site_indices": np.asarray(seq.site_indices), "trial_indices": np.asarray(seq.trial_indices),
                          "x": np.asarray(task.X_sites, dtype=np.float64)[seq.site_indices, 0],
                          "y": np.asarray(seq.values)}
            else:
                steps, x, y = run_simulated_design(cfg, n, proposers[n], model, idx, truth, (x_h, y_h))
                arrays = {"x": x, "y": y}
            np.savez(stems[n] + ".npz", **arrays)
            steps.to_csv(stems[n] + ".csv", index=False)                            # written last: marks the cell done
            print(f"{unit} {n}: {len(steps)} steps in {time.perf_counter() - t0:.1f} s", flush=True)
    files = sorted(os.listdir(os.path.join(run_dir, "cells")))
    steps_all = pd.concat([pd.read_csv(os.path.join(run_dir, "cells", f)) for f in files if f.endswith(".csv")],
                          ignore_index=True)
    steps_all.to_csv(os.path.join(run_dir, "steps.csv"), index=False)
    summarise(steps_all).to_csv(os.path.join(run_dir, "summary.csv"), index=False)
    return run_dir


def main(argv: Sequence[str] | None = None) -> int:
    """Command line: ``--config``, ``--set key=value ...``, ``--subjects START:STOP``."""
    ap = argparse.ArgumentParser(description="onMEP comparator (arXiv 2610.15000): simulated truth or recorded pools.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], dest="overrides", metavar="KEY=VALUE")
    ap.add_argument("--subjects", default=None, metavar="START:STOP",
                    help="half-open range of subjects (simulated) or task-repetition indices (pool)")
    args = ap.parse_args(argv)
    units = None
    if args.subjects:
        lo, hi = args.subjects.split(":")
        units = (int(lo), int(hi))
    print(run(load_config(args.config, args.overrides), units))
    return 0


if __name__ == "__main__":
    sys.exit(main())
