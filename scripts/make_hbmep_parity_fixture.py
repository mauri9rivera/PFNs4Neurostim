"""Write the hbMEP parity fixture for the numpy curve ports (plan Step 2; run once, in ``pfns4neurostim-hbmep``).

The main environment cannot import ``hbmep`` (it needs Python >= 3.11 and jax), so the numpy ports in
``pfns4neurostim.data.recruitment_prior.families`` are tested against outputs of ``hbmep.functional`` stored here:
``tests/data/fixtures/hbmep_functional_parity.npz``. Inputs and outputs are float64 (``jax_enable_x64``). The parameter
sweep covers extreme growth, small and large ``v``, ``h`` far from 1, and intensities around the threshold, plus
``eps = 0`` and ``eps > 0`` for the rectified-logistic and the 4- and 5-parameter logistics.

Usage (single line):
    python scripts/make_hbmep_parity_fixture.py --out tests/data/fixtures/hbmep_functional_parity.npz --seed 42
"""
from __future__ import annotations

import argparse
import os

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from hbmep.functional import logistic4, logistic5, rectified_logistic  # noqa: E402
from hbmep.functional.util import get_inflection, get_threshold, threshold_inflection_delta  # noqa: E402


def sample_parameter_sets(rng: np.random.Generator, n_sets: int) -> dict[str, np.ndarray]:
    """Draw varied parameter sets, edge cases first.

    Args:
        rng: Random generator.
        n_sets: Number of sets.

    Returns:
        Dict of float arrays ``a, b, g, h, v_rect, v5`` each of shape [n_sets].
    """
    a = rng.uniform(-0.5, 1.5, n_sets)  # [P]
    b = np.exp(rng.uniform(np.log(0.1), np.log(1e4), n_sets))  # [P] extreme growth: 0.1 .. 1e4
    g = rng.uniform(0.0, 0.5, n_sets)  # [P]
    h = np.exp(rng.uniform(np.log(1e-3), np.log(10.0), n_sets))  # [P]
    v_rect = h * np.exp(rng.uniform(np.log(1e-2), np.log(20.0), n_sets))  # [P] v / h from 0.01 to 20
    v5 = np.exp(rng.uniform(np.log(0.02), np.log(20.0), n_sets))  # [P] small and large asymmetry
    edge = {"b": [1e4, 1e4, 0.1, 50.0], "h": [1.0, 1.0, 1.0, 1.0], "v_rect": [0.05, 5.0, 1.0, 1e-2],
            "v5": [0.02, 20.0, 1.0, 5.0]}
    for key, values in edge.items():
        arr = {"b": b, "h": h, "v_rect": v_rect, "v5": v5}[key]
        arr[: len(values)] = values
    return {"a": a, "b": b, "g": g, "h": h, "v_rect": v_rect, "v5": v5}


def intensity_grid(a: float, n_points: int) -> np.ndarray:
    """Intensities spanning the tested range and its surround, with extra points tightly around ``a``.

    Args:
        a: Centre (threshold or half-maximal intensity).
        n_points: Number of intensities.

    Returns:
        Array of shape [n_points].
    """
    n_dense = n_points // 4
    broad = np.linspace(-0.5, 1.5, n_points - n_dense)  # [n_points - n_dense]
    near = a + np.linspace(-1e-2, 1e-2, n_dense)  # [n_dense]
    return np.concatenate([broad, near])  # [n_points]


def main() -> None:
    """Evaluate ``hbmep.functional`` on the sweep and save inputs and outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="output .npz path")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-sets", type=int, default=300)
    parser.add_argument("--n-points", type=int, default=64)
    parser.add_argument("--eps", type=float, default=1.0e-3, help="rectifier smoothing of the eps > 0 case")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    p = sample_parameter_sets(rng, args.n_sets)
    x = np.stack([intensity_grid(a, args.n_points) for a in p["a"]])  # [P, n]
    out: dict[str, np.ndarray] = {"x": x, "eps": np.float64(args.eps), **{k: v for k, v in p.items()}}
    rect_eps, rect_hard, l5, l4 = [], [], [], []
    thr, infl, delta = [], [], []
    for i in range(args.n_sets):
        xi = jnp.asarray(x[i])
        a, b, g, h = (float(p[k][i]) for k in ("a", "b", "g", "h"))
        v, v5 = float(p["v_rect"][i]), float(p["v5"][i])
        rect_eps.append(np.asarray(rectified_logistic(xi, a, b, g, h, v, args.eps)))
        rect_hard.append(np.asarray(rectified_logistic(xi, a, b, g, h, v, 0.0)))
        l5.append(np.asarray(logistic5(xi, a, b, g, h, v5)))
        l4.append(np.asarray(logistic4(xi, a, b, g, h)))
        thr.append(float(get_threshold(a, b, g, h, v)))
        infl.append(float(get_inflection(a, b, g, h, v)))
        delta.append(float(threshold_inflection_delta(a, b, h, v)))
    out.update({
        "rect_eps": np.stack(rect_eps), "rect_hard": np.stack(rect_hard), "logistic5": np.stack(l5),
        "logistic4": np.stack(l4), "get_threshold": np.array(thr), "get_inflection": np.array(infl),
        "threshold_inflection_delta": np.array(delta),
    })
    for name, arr in out.items():
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"non-finite values in fixture entry {name!r}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **out)
    print(f"wrote {args.out}: {args.n_sets} parameter sets x {args.n_points} intensities")


if __name__ == "__main__":
    main()
