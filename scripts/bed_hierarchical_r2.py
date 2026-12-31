"""R^2 of hbMEP's hierarchical model on the stored random designs (configs/experiment/bed_hierarchical_r2.yaml).

``export`` freezes the pulses and sites of the stored runs in ``<out_dir>/inputs``; every later stage reads only those files, so a
fit running for days does not depend on the BED code. ``run`` fits every (dataset, count, repetition), each in its own process, and
skips finished ones; ``pilot`` does the same for the config's ``pilot`` fits. ``assemble`` writes ``tables/steps.csv``.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import yaml

BELOW_NORMAL_PRIORITY_CLASS: int = 0x4000   # Windows API constant


def _yaml(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def export(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    """Write ``pulses.csv`` (queried pulses, in order) and ``sites.csv`` (unit intensity, target) per dataset, checked against the tasks."""
    from pfns4neurostim.evaluation.reconstruction import unit_sites
    from pfns4neurostim.experiments.bed_reconstruction import _builder, select_tasks

    for name, block in cfg["datasets"].items():
        run = _yaml(os.path.join(block["run"], "config.yaml"))
        tasks = select_tasks(_builder(run["tasks"]["builder"])(run["data_root"], **run["tasks"]["args"]),
                             run["tasks"]["select"], run["tasks"]["max_tasks"])
        seq = pd.read_csv(os.path.join(block["run"], "tables", "sequences.csv"))
        seq = seq[seq["design_label"] == cfg["design"]].sort_values(["task_id", "rep", "query"])
        by_id = {t.task_id: t for t in tasks}
        if set(by_id) != set(seq["task_id"]):
            raise ValueError(f"{name}: the rebuilt tasks are not those of the stored run.")
        served = np.array([by_id[r.task_id].trials[r.site][r.trial] for r in seq.itertuples()])      # [Q]
        if not np.allclose(served, seq["value"], rtol=1e-12, atol=0.0):
            raise ValueError(f"{name}: stored responses differ from the rebuilt tasks.")
        if not (seq["value"] > 0.0).all():
            raise ValueError(f"{name}: {int((seq['value'] <= 0).sum())} non-positive responses; the Gamma likelihood needs > 0.")
        size = seq.groupby(["task_id", "rep"])["query"].agg(["size", "max"])
        if not ((size["size"] == int(run["budget"])) & (size["max"] == int(run["budget"]) - 1)).all():
            raise ValueError(f"{name}: a stored sequence does not hold {run['budget']} queries.")
        x = {t.task_id: unit_sites(t)[:, 0] for t in tasks}                                          # each [S]
        pulses = seq[["task_id", "rep", "query", "site", "value"]].assign(x=[x[r.task_id][r.site] for r in seq.itertuples()])
        sites = pd.concat([pd.DataFrame({"task_id": t.task_id, "site": range(len(x[t.task_id])), "x": x[t.task_id],
                                         "target": t.targets()}) for t in tasks], ignore_index=True)
        folder = os.path.join(cfg["out_dir"], "inputs", name)
        os.makedirs(folder, exist_ok=True)
        pulses.to_csv(os.path.join(folder, "pulses.csv"), index=False, float_format="%.17g")
        sites.to_csv(os.path.join(folder, "sites.csv"), index=False, float_format="%.17g")
        print(f"{name}: {len(tasks)} curves, {seq['rep'].nunique()} repetitions, {run['budget']} pulses", flush=True)


def fit(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    """One joint fit: posterior mean curve, its median and split R-hat at every site, and the sampler diagnostics."""
    from pfns4neurostim.models.baselines.hbmep_bayes import HbmepBayesJointFit

    folder = os.path.join(cfg["out_dir"], "inputs", args.dataset)
    pulses, sites = (pd.read_csv(os.path.join(folder, f"{f}.csv"), float_precision="round_trip") for f in ("pulses", "sites"))
    pulses = pulses[(pulses["rep"] == args.rep) & (pulses["query"] < args.n)]
    ids = sorted(pulses["task_id"].unique())
    groups = [pulses[pulses["task_id"] == i].sort_values("query") for i in ids]
    if any(len(g) != args.n for g in groups):
        raise ValueError(f"{args.dataset} rep {args.rep}: a curve has fewer than {args.n} pulses.")
    params = {**_yaml(cfg["model"])["params"], **cfg["sampler"], **json.loads(args.sampler)}
    engine = HbmepBayesJointFit(**params)
    engine.fit([g["x"].to_numpy() for g in groups], [g["value"].to_numpy() for g in groups], int(cfg["seed"]) + args.rep)
    rows = []
    for k, task_id in enumerate(ids):
        s = sites[sites["task_id"] == task_id]
        X = s["x"].to_numpy()                                                      # [S]
        mean, std = engine.predict(k, X)                                           # [S], [S] raw units
        mu, _ = engine._gamma_draws(k, X)                                          # [draws, S] model units
        rhat, _ = engine.scored_rhat(k, X)                                         # [S]
        rows.append(pd.DataFrame({"task_id": task_id, "site": s["site"], "target": s["target"], "pred": mean, "std": std,
                                  "pred_median": np.median(mu, axis=0) * engine.fit_diagnostics()["hb_y_scale"], "rhat": rhat}))
    out = pd.concat(rows, ignore_index=True)
    worst = out.groupby("task_id")["rhat"].max()                                   # a constant curve has R-hat NaN: not converged
    report = {"dataset": args.dataset, "rep": args.rep, "n": args.n, **engine.fit_diagnostics(), "scored_rhat_max": float(worst.max()),
              "curves_scored_converged": int((worst <= float(params["rhat_max"])).sum()), "curves": len(ids), "params": params}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out.to_csv(args.out + ".csv.part", index=False)
    os.replace(args.out + ".csv.part", args.out + ".csv")
    with open(args.out + ".json.part", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    os.replace(args.out + ".json.part", args.out + ".json")                        # written last: marks the fit as finished


def queue(cfg: dict[str, Any], only: list[str] | None = None, first_only: bool = False) -> list[tuple[str, int, int]]:
    """``(dataset, n, rep)`` in running order: the ``first`` counts of every dataset, then every other count from ``min_count``.

    ``only`` keeps the named datasets; ``first_only`` drops the second part.
    """
    if unknown := set(only or ()) - set(cfg["datasets"]):
        raise ValueError(f"unknown dataset(s) {sorted(unknown)}; the config has {list(cfg['datasets'])}.")
    first, rest = [], []
    for name, block in cfg["datasets"].items():
        if only and name not in only:
            continue
        p = pd.read_csv(os.path.join(cfg["out_dir"], "inputs", name, "pulses.csv"), usecols=["rep", "query"])
        reps, budget = sorted(p["rep"].unique()), int(p["query"].max()) + 1
        if not all(int(cfg["min_count"]) <= n <= budget for n in block["first"]):
            raise ValueError(f"{name}: first counts {block['first']} outside [{cfg['min_count']}, {budget}].")
        first += [(name, int(n), int(r)) for n in block["first"] for r in reps]
        rest += [(name, n, int(r)) for n in range(int(cfg["min_count"]), budget + 1) if n not in block["first"] for r in reps]
    return first if first_only else first + rest


def pin(cpus: list[int]) -> None:
    """Restrict this process, and the fits it starts, to ``cpus`` at below-normal priority."""
    if os.name != "nt":
        os.sched_setaffinity(0, cpus)
        return
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    kernel.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
    me = kernel.GetCurrentProcess()
    if not kernel.SetProcessAffinityMask(me, sum(1 << c for c in cpus)) or not kernel.SetPriorityClass(me, BELOW_NORMAL_PRIORITY_CLASS):
        raise ctypes.WinError(ctypes.get_last_error())


def run(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    """Run the pilot or the full queue, one fit at a time; a failed fit is reported and the others go on."""
    pin([int(c) for c in cfg["cpus"]])
    if args.stage == "pilot":
        jobs = [(p["dataset"], p["n"], p["rep"], p["sampler"], f"pilot/{i}_{p['dataset']}_n{p['n']}_rep{p['rep']}")
                for i, p in enumerate(cfg["pilot"])]
    else:
        if not cfg["sampler"]:
            raise SystemExit("set `sampler` from the pilot first.")
        jobs = [(d, n, r, {}, f"fits/{d}/n{n:02d}_rep{r}") for d, n, r in queue(cfg, args.only, args.first_only)]
    failed = 0
    for i, (dataset, n, rep, sampler, name) in enumerate(jobs, 1):
        out = os.path.join(cfg["out_dir"], name)
        if os.path.exists(out + ".json"):
            continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        start = time.time()
        with open(out + ".log", "w", encoding="utf-8") as log:
            code = subprocess.run([sys.executable, os.path.abspath(__file__), "fit", "--config", args.config, "--dataset", dataset, "--n", str(n),
                                   "--rep", str(rep), "--sampler", json.dumps(sampler), "--out", out], stdout=log, stderr=log).returncode
        if code or not os.path.exists(out + ".json"):
            failed += 1
            print(f"{i}/{len(jobs)} {name} FAILED (exit {code}), see {out}.log", flush=True)
            continue
        with open(out + ".json", encoding="utf-8") as f:
            r = json.load(f)
        print(f"{i}/{len(jobs)} {name} {time.time() - start:.0f} s, scored R-hat {r['scored_rhat_max']:.3f}, converged curves "
              f"{r['curves_scored_converged']}/{r['curves']}, max R-hat {r['hb_max_rhat']:.3f}, min ESS {r['hb_min_ess']:.0f}, "
              f"divergences {r['hb_divergences']:.0f}", flush=True)
    print(f"DONE, {failed} failed", flush=True)
    if failed:
        raise SystemExit(1)


def assemble(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    """``tables/steps.csv`` (one row per curve, repetition and count, scored like the BED runs) and ``tables/fits.csv``."""
    from pfns4neurostim.evaluation.reconstruction import READOUTS

    steps, fits, todo = [], [], queue(cfg)
    for dataset, n, rep in todo:
        base = os.path.join(cfg["out_dir"], "fits", dataset, f"n{n:02d}_rep{rep}")
        if not os.path.exists(base + ".json"):
            continue
        with open(base + ".json", encoding="utf-8") as f:
            report = json.load(f)
        params = report.pop("params")
        fits.append(report)
        for task_id, g in pd.read_csv(base + ".csv").groupby("task_id"):
            y, scale = g["target"].to_numpy(), float(np.ptp(g["target"]))          # [S]
            row = {"dataset": dataset, "task_id": task_id, "rep": rep, "design_label": cfg["design"], "reconstructor": cfg["name"], "n_queries": n}
            for suffix, column in (("", "pred"), ("_median", "pred_median")):
                for r in ("r2", "rmse_norm"):
                    row[f"{r}_all{suffix}"] = READOUTS[r](y, g[column].to_numpy(), g["std"].to_numpy(), scale, 0)
            steps.append({**row, "scored_rhat": g["rhat"].max(), "scored_converged": bool(g["rhat"].max() <= float(params["rhat_max"]))})
    if not fits:
        raise SystemExit("no finished fit yet.")
    folder = os.path.join(cfg["out_dir"], "tables")
    os.makedirs(folder, exist_ok=True)
    pd.DataFrame(steps).to_csv(os.path.join(folder, "steps.csv"), index=False)
    pd.DataFrame(fits).to_csv(os.path.join(folder, "fits.csv"), index=False)
    print(f"{len(fits)} of {len(todo)} fits -> {folder}")


def main() -> None:
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("export", "pilot", "run", "fit", "assemble"))
    ap.add_argument("--config", default="configs/experiment/bed_hierarchical_r2.yaml")
    ap.add_argument("--only", nargs="+", help="run only: restrict to these datasets")
    ap.add_argument("--first-only", action="store_true", help="run only: just the config's `first` counts")
    ap.add_argument("--dataset", help="fit only")
    ap.add_argument("--n", type=int, help="fit only: pulses per curve")
    ap.add_argument("--rep", type=int, help="fit only")
    ap.add_argument("--sampler", default="{}", help="fit only: JSON overrides of the sampler settings")
    ap.add_argument("--out", help="fit only: output path without extension")
    args = ap.parse_args()
    {"export": export, "pilot": run, "run": run, "fit": fit, "assemble": assemble}[args.stage](_yaml(args.config), args)


if __name__ == "__main__":
    main()
