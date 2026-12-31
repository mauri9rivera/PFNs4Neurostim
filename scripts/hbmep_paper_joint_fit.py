"""Fit the hbMEP paper's own rectified-logistic model jointly to every BED test curve at the final query count.

The model class (priors included) is imported unmodified from a checkout of github.com/hbmep/hbmep-paper
(notebooks/cross-validation/<rats|tms>/models.py, Tyagi et al. 2025); the sampler settings come from that study's own TOML. Only
the data table changes: the pulses of one stored BED design, in raw intensity and response units, one feature level per test
curve. Two stages, because the authors' library (hbmep 0.5) has its own environment:

  main env:   python scripts/hbmep_paper_joint_fit.py export --experiment <bed yaml> --run-dir <run> --data-root <dir> --design random --out <dir>
  paper env:  python scripts/hbmep_paper_joint_fit.py fit --repo <hbmep-paper checkout> --out <dir> --rep 0
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import sys
import time


#: The authors' sampler settings of each study.
STUDY_TOML: dict[str, str] = {"rats": "J_RCML_000.toml", "tms": "tms.toml"}


def export(args: argparse.Namespace) -> None:
    """Write ``observed.csv`` (queried pulses) and ``sites.csv`` (every recorded amplitude) for the fit stage."""
    import pandas as pd
    import yaml

    from pfns4neurostim.experiments.bed_reconstruction import TASK_BUILDERS

    with open(args.experiment, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    module, function = TASK_BUILDERS[cfg["tasks"]["builder"]].split(":")
    tasks = getattr(importlib.import_module(module), function)(args.data_root, **cfg["tasks"]["args"])
    axis = tasks[0].axes[0]
    seq = pd.read_csv(os.path.join(args.run_dir, "tables", "sequences.csv"))
    seq = seq[seq["design_label"] == args.design]
    if seq.empty:
        raise ValueError(f"design {args.design!r} is not in {args.run_dir}.")
    seq = seq.rename(columns={axis: "amplitude"})
    keep = set(seq["task_id"])
    sites = pd.DataFrame([{"task_id": t.task_id, "site": i, "amplitude": float(x), "value": float(v)}
                          for t in tasks if t.task_id in keep for i, (x, v) in enumerate(zip(t.X_sites[:, 0], t.targets()))])
    pulses = pd.DataFrame([{"task_id": t.task_id, "site": i, "trial": k, "amplitude": float(t.X_sites[i, 0]), "value": float(v)}
                           for t in tasks if t.task_id in keep for i, r in enumerate(t.trials) for k, v in enumerate(r)])
    if set(sites["task_id"]) != keep:
        raise ValueError("some stored tasks could not be rebuilt.")
    check = seq.merge(pulses, on=["task_id", "site", "trial"], suffixes=("", "_site"), validate="many_to_one")
    if len(check) != len(seq) or not ((check["amplitude"] - check["amplitude_site"]).abs() < 1e-6).all() \
            or not ((check["value"] - check["value_site"]).abs() < 1e-9).all():
        raise ValueError("stored queries do not match the rebuilt tasks.")
    os.makedirs(args.out, exist_ok=True)
    seq[["task_id", "rep", "query", "site", "amplitude", "value"]].to_csv(os.path.join(args.out, "observed.csv"), index=False)
    sites.to_csv(os.path.join(args.out, "sites.csv"), index=False)
    print(f"{len(keep)} curves, {len(seq)} queried pulses, {len(sites)} sites -> {args.out}")


def fit(args: argparse.Namespace) -> None:
    """Run the authors' model on one repetition; write per-site posterior means and the sampler diagnostics."""
    import numpyro

    numpyro.set_host_device_count(args.chains or 4)
    import arviz as az
    import numpy as np
    import pandas as pd
    from hbmep.config import Config
    from hbmep.model.utils import Site
    from hbmep.nn import functional as F

    spec = importlib.util.spec_from_file_location(
        "hbmep_paper_models", os.path.join(args.repo, "notebooks", "cross-validation", args.study, "models.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    obs = pd.read_csv(os.path.join(args.out, "observed.csv"))
    obs = obs[obs["rep"] == args.rep].sort_values(["task_id", "query"])
    sites = pd.read_csv(os.path.join(args.out, "sites.csv"))
    ids = sorted(obs["task_id"].unique())
    code = {t: i for i, t in enumerate(ids)}
    cfg = Config(toml_path=os.path.join(args.repo, "configs", "cross-validation", STUDY_TOML[args.study]))
    cfg.BUILD_DIR, cfg.FEATURES, cfg.RESPONSE = args.out, ["curve"], ["value"]
    for key, value in (("num_warmup", args.warmup), ("num_samples", args.samples), ("num_chains", args.chains)):
        if value:
            cfg.MCMC_PARAMS[key] = value
    model = module.RectifiedLogistic(config=cfg)
    df = pd.DataFrame({model.intensity: obs["amplitude"], "curve": obs["task_id"].map(code), "value": obs["value"]})
    print(f"rep {args.rep}: {df.shape[0]} pulses, {len(ids)} curves, {dict(model.mcmc_params)}", flush=True)
    start = time.time()
    mcmc, post = model.run_inference(df=df.reset_index(drop=True))
    seconds = time.time() - start

    names = (Site.a, Site.b, Site.L, Site.ell, Site.H)
    grouped = mcmc.get_samples(group_by_chain=True)
    s = sites[sites["task_id"].isin(code)].copy()
    c = s["task_id"].map(code).to_numpy()                                                    # [P]
    p = [np.asarray(grouped[n])[..., c, 0] for n in names]                                   # each [chain, draw, P]
    mu = np.asarray(F.rectified_logistic(s["amplitude"].to_numpy(), *p))                     # [chain, draw, P]
    if not np.isfinite(mu).all():
        raise RuntimeError("non-finite posterior curve.")
    s["pred"] = mu.mean(axis=(0, 1))
    s["pred_median"] = np.median(mu, axis=(0, 1))
    s["rhat_mu"] = az.rhat(az.convert_to_dataset(mu))["x"].to_numpy()
    s["rep"] = args.rep
    s.to_csv(os.path.join(args.out, f"pred_rep{args.rep}.csv"), index=False)
    raw = {k: np.asarray(v) for k, v in grouped.items() if k in names + (Site.c_1, Site.c_2) or k.endswith(("_scale", "_loc"))}
    d = az.summary(az.from_dict(posterior=raw), kind="diagnostics")
    r = {"rep": args.rep, "seconds": seconds, "n_pulses": int(df.shape[0]), "max_rhat": float(d.r_hat.max()),
         "share_rhat_gt_101": float((d.r_hat > 1.01).mean()), "min_ess": float(d.ess_bulk.min()),
         "divergences": int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum()),
         "share_sites_rhat_mu_gt_101": float((s["rhat_mu"] > 1.01).mean()), "mcmc": dict(model.mcmc_params)}
    with open(os.path.join(args.out, f"fit_rep{args.rep}.json"), "w", encoding="utf-8") as f:
        json.dump(r, f, indent=1)
    print(json.dumps(r), flush=True)


def main() -> None:
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    e = sub.add_parser("export")
    for name in ("--experiment", "--run-dir", "--data-root", "--out"):
        e.add_argument(name, required=True)
    e.add_argument("--design", default="random")
    f = sub.add_parser("fit")
    f.add_argument("--repo", required=True)
    f.add_argument("--study", choices=sorted(STUDY_TOML), default="rats")
    f.add_argument("--out", required=True)
    f.add_argument("--rep", type=int, required=True)
    for name in ("--warmup", "--samples", "--chains"):
        f.add_argument(name, type=int, default=None, help="default: the authors' value")
    args = ap.parse_args()
    (export if args.stage == "export" else fit)(args)


if __name__ == "__main__":
    sys.exit(main())
