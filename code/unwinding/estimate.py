"""Estimate one arm of the Medicaid unwinding study and write its metrics.

Every specification is a weighted linear probability model with state-clustered (CR1) standard
errors, estimated once per poverty-ratio implicate and combined with Rubin's rules (plan.md
Setting). Outcomes are coded 0/100, so coefficients are percentage points; the dose is in units
of a 10-point larger decline in state child Medicaid and CHIP enrollment.

Usage:
  python estimate.py --spec dose|prepost|pubpriv|triple|sanity --out <run_dir>
         [--group low200|low300|high400] [--max-year 2022|2025] [--contrast main|pilot]
         [--dose-col dose] [--dose-form cont|thirds] [--policy 0|1] [--drop-years 2020,2023]
         [--with-az 0|1] [--unweighted 0|1]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats

ROOT = Path(__file__).resolve().parents[2]
IMPLICATES = [f"fpl_i{i}" for i in range(1, 7)]
MAIN_OUTCOMES = ["y_public", "y_preventive", "y_unmet", "y_gap", "y_uninsured"]
SECONDARY = ["y_bills", "y_sickplace", "y_er", "y_personal_doctor"]

# survey year -> period label; the reference period carries no dose interaction
PERIODS_MAIN = {2016: "p1619", 2017: "p1619", 2018: "p1619", 2019: "p1619", 2020: "p20",
                2021: "ref", 2022: "ref", 2023: "p23", 2024: "post", 2025: "post"}
# pilot E1: a placebo contrast inside the pre-pandemic years, same form as the main contrast
PERIODS_PILOT = {2016: "ref", 2017: "ref", 2018: "post", 2019: "post"}
REF_YEAR_EVENT = 2022
# The filter item S4Q01 was reworded in the 2018 survey only, which makes the 2018 preventive
# visit measure not comparable with other years (Data Resource Center, NPM and NOM changes
# 2016-2022). That survey year is left out of every model of this outcome.
EXCLUDE = {"y_preventive": [2018]}


def load(args):
    df = pd.read_parquet(ROOT / "data" / "nsch" / "analytic.parquet")
    dose = pd.read_csv(ROOT / "data" / "medicaid" / "dose.csv")
    col = "dose_with_az" if args.with_az else args.dose_col
    dose = dose[["state", col, "prior_ce"]].rename(columns={col: "dose"})
    df = df.merge(dose, on="state", how="left")
    df = df[df["year"] <= args.max_year]
    if args.contrast == "pilot":
        df = df[df["year"] <= 2019]
    if args.drop_years:
        df = df[~df["year"].isin(args.drop_years)]
    if args.spec != "pubpriv":
        df = df[df["dose"].notna()]
    return df.reset_index(drop=True)


def group_mask(df, group, implicate):
    fpl = df[implicate]
    if group == "low200":
        return fpl < 200
    if group == "low300":
        return fpl < 300
    if group == "high400":
        return fpl >= 400
    raise ValueError(group)


def dummies(series, prefix, drop_first=True):
    d = pd.get_dummies(series, prefix=prefix, dtype=float)
    return d.iloc[:, 1:] if drop_first else d


def covariates(df):
    return pd.concat([
        dummies(df["age"].astype(int), "age"),
        df[["female", "cshcn"]].astype(float),
        dummies(df["race"], "race"),
        dummies(df["educ"], "educ"),
    ], axis=1)


def fit(X, names, y, w, cluster):
    """WLS with CR1 cluster-robust covariance. X is sparse; returns coefficients and covariance."""
    ok = np.isfinite(y)
    X, y, w, cluster = X[ok], y[ok], w[ok], cluster[ok]
    Xw = X.multiply(w[:, None]).tocsr()
    xtx = (X.T @ Xw).toarray()
    beta, *_ = np.linalg.lstsq(xtx, X.T @ (w * y), rcond=None)
    resid = y - X @ beta
    codes, _ = pd.factorize(cluster)
    g = codes.max() + 1
    ind = sparse.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(g, len(codes)))
    scores = (ind @ Xw.multiply(resid[:, None]).tocsr()).toarray()
    bread = np.linalg.pinv(xtx)
    n, k = X.shape
    k_eff = np.linalg.matrix_rank(xtx)
    adj = (g / (g - 1)) * ((n - 1) / (n - k_eff))
    cov = adj * bread @ (scores.T @ scores) @ bread
    return pd.Series(beta, index=names), pd.DataFrame(cov, index=names, columns=names), int(n), int(g)


def design(df, args, implicate, event=False):
    """Design matrix for one implicate. Returns (X sparse, names, rows kept, terms of interest)."""
    if args.spec == "pubpriv":
        keep = ((df["ins_public_only"] == 1) | (df["ins_employer_private"] == 1)) & (df["year"] != 2020)
        d = df[keep]
        treated = d["ins_public_only"].to_numpy()
        post = (d["year"] >= 2021).to_numpy().astype(float)
        cols = [dummies(d["state"], "st", drop_first=False), dummies(d["year"], "yr"), covariates(d),
                pd.DataFrame({"treated": treated, "treated_x_post": treated * post}, index=d.index)]
        terms = ["treated_x_post"]
    elif args.spec == "triple":
        low = group_mask(df, "low200", implicate)
        d = df[low | group_mask(df, "high400", implicate)]
        low = low[d.index].to_numpy().astype(float)
        periods = d["year"].map(PERIODS_MAIN)
        cells = [dummies(d["state"] + "_" + d["year"].astype(str), "sy", drop_first=False),
                 dummies(d["state"], "low_st").mul(low, axis=0),
                 dummies(d["year"], "low_yr").mul(low, axis=0),
                 pd.DataFrame({"low": low}, index=d.index), covariates(d)]
        inter = {f"dose_x_{p}_x_low": d["dose"].to_numpy() * (periods == p).to_numpy() * low
                 for p in ["p1619", "p20", "p23", "post"]}
        cols = cells + [pd.DataFrame(inter, index=d.index)]
        terms = ["dose_x_post_x_low"]
    else:
        d = df[group_mask(df, args.group, implicate)]
        mapping = PERIODS_PILOT if args.contrast == "pilot" else PERIODS_MAIN
        periods = d["year"].map(mapping)
        cols = [dummies(d["state"], "st", drop_first=False), dummies(d["year"], "yr"), covariates(d)]
        inter, terms = {}, []
        if args.spec == "dose":
            if event:
                for yr in sorted(d["year"].unique()):
                    if yr != REF_YEAR_EVENT:
                        inter[f"dose_x_{yr}"] = d["dose"].to_numpy() * (d["year"] == yr).to_numpy()
                terms = list(inter)
            elif args.dose_form == "thirds":
                state_dose = d.drop_duplicates("state").set_index("state")["dose"]
                third = pd.qcut(state_dose, 3, labels=["low", "mid", "high"])
                level = d["state"].map(third)
                for lv in ["mid", "high"]:
                    for p in [q for q in ["p1619", "p20", "p23", "post"] if (periods == q).any()]:
                        inter[f"dose{lv}_x_{p}"] = ((level == lv) & (periods == p)).to_numpy().astype(float)
                terms = ["dosehigh_x_post", "dosemid_x_post"]
            else:
                for p in [q for q in ["p1619", "p20", "p23", "post"] if (periods == q).any()]:
                    inter[f"dose_x_{p}"] = d["dose"].to_numpy() * (periods == p).to_numpy()
                terms = ["dose_x_post"] + [t for t in inter if t != "dose_x_post"]
            if args.policy and not event:
                for p in [q for q in ["p1619", "p20", "p23", "post"] if (periods == q).any()]:
                    inter[f"ce_x_{p}"] = d["prior_ce"].to_numpy() * (periods == p).to_numpy()
                terms = terms + ["ce_x_post"]
        else:  # prepost: period indicators replace year effects
            cols = [dummies(d["state"], "st", drop_first=False), covariates(d)]
            for p in [q for q in ["p1619", "p20", "p23", "post"] if (periods == q).any()]:
                inter[f"period_{p}"] = (periods == p).to_numpy().astype(float)
            terms = ["period_post"] + [t for t in inter if t != "period_post"]
        cols.append(pd.DataFrame(inter, index=d.index))
    X = pd.concat(cols, axis=1)
    return sparse.csr_matrix(X.to_numpy(dtype=float)), list(X.columns), d, terms


def rubin(betas, covs, terms):
    """Combine per-implicate estimates of `terms`: pooled coefficients and total covariance."""
    b = np.array([bb[terms].to_numpy() for bb in betas])
    within = np.mean([cc.loc[terms, terms].to_numpy() for cc in covs], axis=0)
    m = len(betas)
    between = np.cov(b, rowvar=False, ddof=1).reshape(len(terms), len(terms)) if m > 1 else 0.0
    return b.mean(axis=0), within + (1 + 1 / m) * between


def estimate(df, args, outcome, event=False):
    df = df[~df["year"].isin(EXCLUDE.get(outcome, []))].reset_index(drop=True)
    betas, covs, ns = [], [], []
    for imp in IMPLICATES:
        X, names, d, terms = design(df, args, imp, event=event)
        w = np.ones(len(d)) if args.unweighted else d["fwc"].to_numpy(dtype=float)
        beta, cov, n, g = fit(X, names, d[outcome].to_numpy(dtype=float), w, d["state"].to_numpy())
        betas.append(beta), covs.append(cov), ns.append(n)
        if args.spec == "pubpriv":  # groups do not depend on the poverty ratio
            break
    b, total = rubin(betas, covs, terms)
    return terms, b, total, float(np.mean(ns)), g


def interval(b, se, df_t, level):
    q = stats.t.ppf(0.5 + level / 2, df_t)
    return b - q * se, b + q * se


def sanity(df, out):
    """E0: weighted national rates per year, 2016-2022 only, and structure checks. No dose is used."""
    m = {}
    ycols = MAIN_OUTCOMES + SECONDARY
    for y, g in df.groupby("year"):
        for c in ycols:
            ok = g[c].notna()
            m[f"rate/{c}_{y}"] = float(np.average(g.loc[ok, c], weights=g.loc[ok, "fwc"]))
        m[f"n/rows_{y}"] = float(len(g))
        m[f"n/states_{y}"] = float(g["state"].nunique())
        m[f"n/low200_{y}"] = float((g["fpl_i1"] < 200).sum())
        m[f"n/high400_{y}"] = float((g["fpl_i1"] >= 400).sum())
        m[f"n/weight_sum_millions_{y}"] = float(g["fwc"].sum() / 1e6)
    m["n/min_low200_per_state_year"] = float(
        df[df["fpl_i1"] < 200].groupby(["state", "year"]).size().min())
    m["test/max_year"] = float(df["year"].max())
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, choices=["dose", "prepost", "pubpriv", "triple", "sanity"])
    ap.add_argument("--group", default="low200", choices=["low200", "low300", "high400"])
    ap.add_argument("--max-year", type=int, default=2025)
    ap.add_argument("--contrast", default="main", choices=["main", "pilot"])
    ap.add_argument("--dose-col", default="dose")
    ap.add_argument("--dose-form", default="cont", choices=["cont", "thirds"])
    ap.add_argument("--policy", type=int, default=0)
    ap.add_argument("--drop-years", default="", help="comma-separated survey years to leave out")
    ap.add_argument("--with-az", type=int, default=0)
    ap.add_argument("--unweighted", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    args.drop_years = [int(y) for y in args.drop_years.split(",") if y.strip() and y.strip() != "none"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()

    if args.spec == "sanity":
        df = pd.read_parquet(ROOT / "data" / "nsch" / "analytic.parquet")
        df = df[df["year"] <= args.max_year]
        metrics = sanity(df, out)
        metrics["seconds"] = time.time() - start
        (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
        return

    df = load(args)
    metrics, rows = {}, []
    outcomes = ["y_gap"] if args.spec == "pubpriv" else MAIN_OUTCOMES + SECONDARY
    for outcome in outcomes:
        terms, b, total, n, g = estimate(df, args, outcome)
        df_t = g - 1
        se = np.sqrt(np.diag(total))
        for t, bb, ss in zip(terms, b, se):
            lo95, hi95 = interval(bb, ss, df_t, 0.95)
            lo975, hi975 = interval(bb, ss, df_t, 0.975)
            rows.append({"outcome": outcome, "term": t, "b": bb, "se": ss, "lo95": lo95, "hi95": hi95,
                         "lo975": lo975, "hi975": hi975, "n": n, "clusters": g})
        name = outcome[2:]
        lo95, hi95 = interval(b[0], se[0], df_t, 0.95)
        lo975, hi975 = interval(b[0], se[0], df_t, 0.975)
        metrics.update({f"test/{name}_b": b[0], f"test/{name}_se": se[0], f"test/{name}_lo95": lo95,
                        f"test/{name}_hi95": hi95, f"test/{name}_lo975": lo975, f"test/{name}_hi975": hi975,
                        f"n/{name}": n})
        if args.dose_form == "thirds" and args.spec == "dose":
            metrics[f"test/{name}_mid_b"] = b[1]
            metrics[f"test/{name}_mid_se"] = se[1]
        if args.policy:
            metrics[f"test/{name}_ce_b"] = b[terms.index("ce_x_post")]
            metrics[f"test/{name}_ce_se"] = se[terms.index("ce_x_post")]

        # event study and design check: main contrast of the continuous dose model only
        if args.spec == "dose" and args.contrast == "main" and args.dose_form == "cont" and not args.policy \
                and args.max_year >= 2025 and not args.drop_years:
            eterms, eb, etotal, _, _ = estimate(df, args, outcome, event=True)
            ese = np.sqrt(np.diag(etotal))
            for t, bb, ss in zip(eterms, eb, ese):
                lo, hi = interval(bb, ss, df_t, 0.95)
                rows.append({"outcome": outcome, "term": "event_" + t, "b": bb, "se": ss, "lo95": lo,
                             "hi95": hi, "lo975": np.nan, "hi975": np.nan, "n": n, "clusters": g})
                metrics[f"event/{name}_{t[-4:]}_b"] = bb
                metrics[f"event/{name}_{t[-4:]}_se"] = ss
            # restrictions: equal coefficients within the 2016-2019 years present, and 2021 = 0
            # (plan.md Analysis plan; three plus one, or two plus one where 2018 is left out)
            idx = {t: i for i, t in enumerate(eterms)}
            early = [yr for yr in [2017, 2018, 2019] if f"dose_x_{yr}" in idx]
            R = np.zeros((len(early) + 1, len(eterms)))
            for r, yr in enumerate(early):
                R[r, idx["dose_x_2016"]], R[r, idx[f"dose_x_{yr}"]] = 1, -1
            R[-1, idx["dose_x_2021"]] = 1
            rb = R @ eb
            q = R.shape[0]
            wald = float(rb @ np.linalg.solve(R @ etotal @ R.T, rb))
            metrics[f"test/{name}_design_F"] = wald / q
            metrics[f"test/{name}_design_q"] = float(q)
            metrics[f"test/{name}_design_p"] = float(stats.f.sf(wald / q, q, df_t))

    metrics["test/clusters"] = float(g)
    metrics["seconds"] = time.time() - start
    pd.DataFrame(rows).to_csv(out / "coefficients.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(pd.DataFrame(rows)[["outcome", "term", "n", "clusters"]].drop_duplicates("outcome").to_string())


if __name__ == "__main__":
    main()
