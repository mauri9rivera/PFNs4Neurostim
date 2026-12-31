"""Leave-one-out ELPD of the recruitment-curve surrogates on every pulse (configs/experiment/bed_loo_elpd.yaml).

``exact`` refits a surrogate once per pulse (resumable: finished curves are skipped; ``--shard i/n`` splits the curves).
``hierarchical`` fits hbMEP's rectified-logistic model jointly on all pulses and scores it by PSIS-LOO.
Both write ``<out_dir>/<dataset>/<model>[.shard].csv``: one row per pulse.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any

import numpy as np
import pandas as pd
import yaml

HB_MODEL: str = "hbmep_bayes_rectified_logistic"


def _yaml(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_dataset(cfg: dict[str, Any], dataset: str) -> list[Any]:
    """Every curve of a dataset (its ``builders``, else the stored run's own task builder)."""
    from pfns4neurostim.experiments.bed_reconstruction import _builder, select_tasks

    block = cfg["datasets"][dataset]
    run = _yaml(block["plain"])
    if "builders" in block:
        return [t for b in block["builders"] for t in _builder(b["builder"])(run["data_root"], **b["args"])]
    tasks = _builder(run["tasks"]["builder"])(run["data_root"], **run["tasks"]["args"])
    return select_tasks(tasks, run["tasks"]["select"], run["tasks"]["max_tasks"])


def keep_checkpoint_loaded() -> None:
    """Keep each TabPFN checkpoint in memory: the library reads it from disk at every ``fit``, half the cost of a refit.

    Weights are frozen at inference, so the refits are unchanged (checked against rows computed without it).
    """
    import tabpfn.base as base

    load, kept = base.load_model_criterion_config, {}

    def cached(*args: Any, **kwargs: Any) -> Any:
        key = repr((args, sorted(kwargs.items())))
        if key not in kept:
            kept[key] = load(*args, **kwargs)
        return kept[key]

    base.load_model_criterion_config = cached


def exact(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    """Exact leave-one-out rows of one surrogate."""
    from pfns4neurostim.evaluation.loo_elpd import loo_task
    from pfns4neurostim.experiments.bed_reconstruction import _raw_model_params
    from pfns4neurostim.models.registry import build_surrogate
    from pfns4neurostim.seeding import set_seed

    set_seed(int(cfg["seed"]))
    keep_checkpoint_loaded()
    tasks = build_dataset(cfg, args.dataset)
    part, of = (int(v) for v in args.shard.split("/"))
    tasks = tasks[part::of]
    params = _raw_model_params(_yaml(cfg["datasets"][args.dataset][cfg["models"][args.model]]), args.model)
    device = args.device or params.pop("device", None) or "cpu"
    params.pop("device", None)
    if args.checkpoint:
        if "checkpoint" not in params:
            raise ValueError(f"{args.model} takes no checkpoint.")
        params["checkpoint"] = args.checkpoint
    out = os.path.join(cfg["out_dir"], args.dataset, f"{args.model}.{part}of{of}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = set(pd.read_csv(out, usecols=["task_id"])["task_id"]) if os.path.exists(out) else set()
    print(f"{args.dataset} {args.model} shard {args.shard}: {len(tasks)} curves, {len(done)} done, {device}, {params}", flush=True)
    start = time.time()
    for n, task in enumerate(t for t in tasks if t.task_id not in done):
        rows = loo_task(task, lambda: build_surrogate(args.model, device=device, **params), cfg["online_y_scaler"],
                        float(cfg["floor_nats"]))
        rows.to_csv(out, mode="a", header=not os.path.exists(out), index=False)
        if n % 10 == 0:
            print(f"{n + 1} curves, {time.time() - start:.0f} s", flush=True)
    print("DONE", flush=True)


def hierarchical(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    """Joint fit of hbMEP's rectified-logistic model on every pulse; PSIS-LOO rows and fit diagnostics."""
    import arviz as az

    from pfns4neurostim.evaluation import reconstruction as rc
    from pfns4neurostim.evaluation.loo_elpd import task_pulses
    from pfns4neurostim.models.baselines.hbmep_bayes import HbmepBayesJointFit

    params = {**_yaml(f"configs/model/{HB_MODEL}.yaml")["params"], **cfg["hierarchical"],
              **cfg["datasets"][args.dataset].get("hierarchical", {})}
    engine = HbmepBayesJointFit(**params)
    engine._check_devices()                                                 # before jax starts
    tasks = build_dataset(cfg, args.dataset)
    pulses = [task_pulses(t) for t in tasks]
    X = [rc.unit_sites(t)[p[0]] for t, p in zip(tasks, pulses)]             # per curve [N_k, 1]
    engine.fit(X, [p[2] for p in pulses], int(cfg["seed"]))
    ll = np.concatenate([engine.log_likelihood_draws(k, X[k], p[2]) for k, p in enumerate(pulses)], axis=-1)   # [C, D, N]
    data = az.from_dict(posterior={"dummy": np.zeros(ll.shape[:2])}, log_likelihood={"y": ll})
    loo = az.loo(data, pointwise=True)
    rows = pd.DataFrame({"task_id": np.concatenate([[t.task_id] * len(p[0]) for t, p in zip(tasks, pulses)]),
                         "site": np.concatenate([p[0] for p in pulses]), "trial": np.concatenate([p[1] for p in pulses]),
                         "value": np.concatenate([p[2] for p in pulses]), "lpd": loo.loo_i.to_numpy(),
                         "pareto_k": loo.pareto_k.to_numpy()})
    if not np.isfinite(rows["lpd"]).all():
        raise RuntimeError("non-finite PSIS-LOO value.")
    base = os.path.join(cfg["out_dir"], args.dataset, HB_MODEL)
    os.makedirs(os.path.dirname(base), exist_ok=True)
    rows.to_csv(base + ".csv", index=False)
    report = {"elpd": float(loo.elpd_loo), "se": float(loo.se), "p_loo": float(loo.p_loo), "n": len(rows),
              "k_gt_07": int((rows["pareto_k"] > 0.7).sum()), "params": params, **engine.fit_diagnostics()}
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report), flush=True)


def stored(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    """Rewrite a stored pointwise PSIS-LOO array (the authors' own joint rat fit) as rows of this experiment's pulses.

    The array is [file row, muscle] in the order of ``rat_scs.csv``; a pulse is found by (rat, muscle, response), which
    must be unique.
    """
    from pfns4neurostim.evaluation.loo_elpd import task_pulses

    block = cfg["datasets"][args.dataset]["stored_psis_loo"]
    lpd = np.load(block["file"])["loo_i"]                                   # [R, M]
    raw = pd.read_csv(block["data"])
    if lpd.shape != (len(raw), len(block["muscles"])):
        raise ValueError(f"{block['file']}: shape {lpd.shape} does not match {len(raw)} rows x {block['muscles']}.")
    table = pd.concat([pd.DataFrame({"subject": raw["participant"], "channel": m, "value": raw[m], "lpd": lpd[:, j]})
                       for j, m in enumerate(block["muscles"])], ignore_index=True)
    rows = []
    for task in build_dataset(cfg, args.dataset):
        site, trial, value = task_pulses(task)
        rows.append(pd.DataFrame({"task_id": task.task_id, "site": site, "trial": trial, "value": value,
                                  "subject": task.meta["subject"], "channel": task.meta["channel"]}))
    out = pd.concat(rows, ignore_index=True).merge(table, on=["subject", "channel", "value"], how="left",
                                                   validate="one_to_one")
    if len(out) != len(table) or out["lpd"].isna().any():
        raise ValueError("stored PSIS-LOO rows and the dataset's pulses do not match one to one.")
    path = os.path.join(cfg["out_dir"], args.dataset, f"{HB_MODEL}.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out[["task_id", "site", "trial", "value", "lpd"]].to_csv(path, index=False)
    print(f"{len(out)} pulses, ELPD {out['lpd'].sum():.1f} -> {path}")


def main() -> None:
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("exact", "hierarchical", "stored"))
    ap.add_argument("--config", default="configs/experiment/bed_loo_elpd.yaml")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--checkpoint", default=None, help="exact: another finetuned checkpoint; needs --out-dir")
    ap.add_argument("--out-dir", default=None, help="write here instead of the config's out_dir")
    ap.add_argument("--device", default=None, help="exact: cpu or cuda instead of the stored run's device")
    ap.add_argument("--shard", default="0/1", help="i/n: every n-th curve from i")
    args = ap.parse_args()
    cfg = _yaml(args.config)
    if args.checkpoint and (not args.out_dir or not os.path.exists(args.checkpoint)):
        raise SystemExit("--checkpoint needs an existing file and its own --out-dir.")
    cfg["out_dir"] = args.out_dir or cfg["out_dir"]
    if args.dataset not in cfg["datasets"] or (args.stage == "exact" and args.model not in cfg["models"]):
        raise SystemExit(f"unknown dataset {args.dataset!r} or model {args.model!r}.")
    {"exact": exact, "hierarchical": hierarchical, "stored": stored}[args.stage](cfg, args)


if __name__ == "__main__":
    main()
