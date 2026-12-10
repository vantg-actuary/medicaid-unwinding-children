"""Resampling inference for the main dose model (arm V9, experiment E6).

For the dose by 2024-2025 coefficient of arm A1 and each main outcome:
  wild cluster bootstrap   restricted (null imposed), Rademacher weights by state, 999 draws,
                           p-value from the bootstrap distribution of the clustered t statistic
  randomisation inference  the dose is permuted across states 2000 times; p-value from the
                           distribution of the coefficient
  leave-one-state-out      the model is refitted without each state in turn
The first two are run per poverty-ratio implicate; the median and the largest p-value over the
six implicates are reported. Leave-one-out estimates are averaged over implicates.

Usage: python robust.py --seed <int> --out <run_dir> [--boot 999] [--perm 2000]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import estimate as E

TERM = "dose_x_post"
PERIODS = ["p1619", "p20", "p23", "post"]


def spec():
    return argparse.Namespace(spec="dose", group="low200", max_year=2025, contrast="main", dose_col="dose",
                              dose_form="cont", policy=0, drop_years=[], with_az=0, unweighted=0)


def wls(X, y, w):
    xtx = X.T @ (X * w[:, None])
    bread = np.linalg.pinv(xtx)
    return bread @ (X.T @ (w * y)), bread


def t_stat(a, w, resid, codes, g, beta_j):
    """Clustered t of one coefficient; `a` is X times the coefficient's row of the bread."""
    s = np.bincount(codes, weights=a * w * resid, minlength=g)
    return beta_j / np.sqrt((s ** 2).sum())


def wild(X, names, y, w, codes, g, draws, rng):
    j = names.index(TERM)
    beta, bread = wls(X, y, w)
    a = X @ bread[j]
    t_obs = t_stat(a, w, y - X @ beta, codes, g, beta[j])
    keep = [i for i in range(X.shape[1]) if i != j]
    beta_r, _ = wls(X[:, keep], y, w)
    fitted_r = X[:, keep] @ beta_r
    resid_r = y - fitted_r
    proj = bread @ X.T * w  # maps y to coefficients
    t_star = np.empty(draws)
    for b in range(draws):
        v = rng.choice([-1.0, 1.0], size=g)[codes]
        y_star = fitted_r + v * resid_r
        beta_s = proj @ y_star
        t_star[b] = t_stat(a, w, y_star - X @ beta_s, codes, g, beta_s[j])
    return float(t_obs), float((np.abs(t_star) >= abs(t_obs)).mean())


def permute(X, names, y, w, d, perms, rng):
    """Coefficient under permuted doses, through the state-by-period cells partialled on the controls."""
    inter = [i for i, n in enumerate(names) if n.startswith("dose_x_")]
    ctrl = [i for i in range(X.shape[1]) if i not in inter]
    C = X[:, ctrl]
    states = np.sort(d["state"].unique())
    periods = d["year"].map(E.PERIODS_MAIN).to_numpy()
    st = d["state"].to_numpy()
    Z = np.zeros((len(d), len(states) * len(PERIODS)))
    for si, s in enumerate(states):
        for pi, p in enumerate(PERIODS):
            Z[:, si * len(PERIODS) + pi] = (st == s) & (periods == p)
    ctc = np.linalg.pinv(C.T @ (C * w[:, None]))
    Zt = Z - C @ (ctc @ (C.T @ (Z * w[:, None])))
    yt = y - C @ (ctc @ (C.T @ (w * y)))
    G = Zt.T @ (Zt * w[:, None])
    h = Zt.T @ (w * yt)
    dose = d.drop_duplicates("state").set_index("state")["dose"].reindex(states).to_numpy()
    post = PERIODS.index("post")

    def coef(dv):
        A = np.kron(dv[:, None], np.eye(len(PERIODS)))
        return np.linalg.solve(A.T @ G @ A, A.T @ h)[post]

    obs = coef(dose)
    draws = np.array([coef(rng.permutation(dose)) for _ in range(perms)])
    return float(obs), float((np.abs(draws) >= abs(obs)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--boot", type=int, default=999)
    ap.add_argument("--perm", type=int, default=2000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    rng = np.random.default_rng(args.seed)
    a = spec()
    df = E.load(a)
    metrics, loo_rows = {}, []
    for outcome in E.MAIN_OUTCOMES:
        name = outcome[2:]
        wild_p, perm_p, perm_obs, loo = [], [], [], []
        dfo = df[~df["year"].isin(E.EXCLUDE.get(outcome, []))].reset_index(drop=True)
        for imp in E.IMPLICATES:
            Xs, names, d, _ = E.design(dfo, a, imp)
            y = d[outcome].to_numpy(dtype=float)
            ok = np.isfinite(y)
            X, y, w, d = Xs.toarray()[ok], y[ok], d["fwc"].to_numpy(dtype=float)[ok], d[ok]
            codes, _ = pd.factorize(d["state"])
            g = codes.max() + 1
            _, p = wild(X, names, y, w, codes, g, args.boot, rng)
            wild_p.append(p)
            obs, p = permute(X, names, y, w, d, args.perm, rng)
            perm_obs.append(obs), perm_p.append(p)
            j = names.index(TERM)
            st = d["state"].to_numpy()
            row = {}
            for s in np.unique(st):
                m = st != s
                cols = [i for i, n in enumerate(names) if n != f"st_{s}"]
                beta, _ = wls(X[m][:, cols], y[m], w[m])
                row[s] = beta[cols.index(j)]
            loo.append(row)
        loo = pd.DataFrame(loo).mean()
        loo_rows.append(loo.rename(name))
        metrics.update({
            f"test/{name}_wild_p": float(np.median(wild_p)), f"test/{name}_wild_p_max": float(np.max(wild_p)),
            f"test/{name}_perm_p": float(np.median(perm_p)), f"test/{name}_perm_p_max": float(np.max(perm_p)),
            f"test/{name}_perm_b": float(np.mean(perm_obs)),
            f"test/{name}_loo_min": float(loo.min()), f"test/{name}_loo_max": float(loo.max()),
        })
    pd.DataFrame(loo_rows).T.to_csv(out / "leave_one_out.csv")
    metrics["seconds"] = time.time() - start
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
