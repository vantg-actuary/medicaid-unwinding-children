"""Robustness checks R1a to R1i of the unwinding study (extension_protocol.md, Addendum R1, written first).

Every model reuses estimate.py and extend.py conventions: weighted linear probability, state and year fixed effects,
the plan's covariates, state-clustered CR1 errors, six poverty implicates combined by Rubin's rules, t reference with
(clusters - 1) degrees of freedom. Percentage points. All exploratory.

Usage: python extend2.py [--out <dir>] [--acs <dir with acsdt1y<year>-b27016.dat>]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.linear_model import LogisticRegression

import estimate as E
import extend as X
import robust as R

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "research" / "experiments" / "unwinding-child-care"
OUTS = ["y_gap", "y_uninsured", "y_public", "y_preventive", "y_unmet"]
PRE = [2016, 2017, 2018, 2019]


def low_default(df, imp):
    return df[imp] < 200


def high_default(df, imp):
    return df[imp] >= 400


def group_model(df, outcome, low_fn=low_default, high_fn=high_default, wfn=None, subset=None):
    """By-year low against high model. wfn(d, imp, low) returns extra weights for rows of d (or None)."""
    df = df[~df["year"].isin(E.EXCLUDE.get(outcome, []))].reset_index(drop=True)
    if subset is not None:
        df = df[subset(df)].reset_index(drop=True)
    betas, covs = [], []
    for imp in E.IMPLICATES:
        low, high = low_fn(df, imp), high_fn(df, imp)
        d = df[low | high]
        lowv = low[d.index].to_numpy().astype(float)
        keys = [y for y in sorted(d["year"].unique()) if y != E.REF_YEAR_EVENT]
        inter = {f"low_x_{y}": lowv * (d["year"] == y).to_numpy() for y in keys}
        Xd = pd.concat([E.dummies(d["state"], "st", drop_first=False), E.dummies(d["year"], "yr"),
                        E.covariates(d), pd.DataFrame({"low": lowv, **inter}, index=d.index)], axis=1)
        Xd = Xd.loc[:, Xd.abs().sum() > 0]
        w = d["fwc"].to_numpy(dtype=float)
        if wfn is not None:
            w = w * wfn(d, imp, lowv)
        beta, cov, n, g = E.fit(sparse.csr_matrix(Xd.to_numpy(dtype=float)), list(Xd.columns),
                                d[outcome].to_numpy(dtype=float), w, d["state"].to_numpy())
        betas.append(beta), covs.append(cov)
    terms = list(inter)
    b, total = E.rubin(betas, covs, terms)
    return terms, b, total, g


def lin(terms, coefs):
    v = np.zeros(len(terms))
    idx = {t: i for i, t in enumerate(terms)}
    for y, c in coefs.items():
        if y == 2022:
            continue  # reference year, coefficient fixed at 0
        if f"low_x_{y}" in idx:
            v[idx[f"low_x_{y}"]] += c
    return v


def summarise(terms, b, total, g, v):
    est = float(v @ b)
    se = float(np.sqrt(v @ total @ v))
    q = stats.t.ppf(0.975, g - 1)
    return {"b": est, "se": se, "lo95": est - q * se, "hi95": est + q * se,
            "p": float(2 * stats.t.sf(abs(est) / se, g - 1)) if se > 0 else np.nan}


def design_p(terms, b, total, g):
    idx = {t: i for i, t in enumerate(terms)}
    early = [y for y in [2017, 2018, 2019] if f"low_x_{y}" in idx]
    Rm = np.zeros((len(early) + 1, len(terms)))
    for r, y in enumerate(early):
        Rm[r, idx["low_x_2016"]], Rm[r, idx[f"low_x_{y}"]] = 1, -1
    Rm[-1, idx["low_x_2021"]] = 1
    rb = Rm @ b
    F = float(rb @ np.linalg.solve(Rm @ total @ Rm.T, rb)) / Rm.shape[0]
    return float(stats.f.sf(F, Rm.shape[0], g - 1))


def post_vec():
    return {2024: 0.5, 2025: 0.5}


# ---------------------------------------------------------------- R1a, R1b, R1i
def reference_rows(df, nlow):
    rows, rm = [], []
    for o in OUTS:
        terms, b, total, g = group_model(df, o)
        pre = [y for y in PRE if f"low_x_{y}" in terms]
        refs = {"2021-2022 (as reported)": {2021: 0.5, 2022: 0.5},
                "2016-2019": {y: 1 / len(pre) for y in pre},
                "2021 only": {2021: 1.0},
                "2019 only": {2019: 1.0}}
        for name, ref in refs.items():
            c = dict(post_vec())
            for y, wgt in ref.items():
                c[y] = c.get(y, 0) - wgt
            s = summarise(terms, b, total, g, lin(terms, c))
            rows.append({"outcome": o, "reference": name, **s, "children": s["b"] * nlow / 100,
                         "children_lo": s["lo95"] * nlow / 100, "children_hi": s["hi95"] * nlow / 100})
        # trend from 2016-2019 only, extrapolated: subtract slope x (2024.5 - 2021.5)
        x = np.array(pre, dtype=float) - np.mean(pre)
        slope = {y: xi / (x ** 2).sum() for y, xi in zip(pre, x)}
        c = dict(post_vec())
        c[2021] = c.get(2021, 0) - 0.5
        for y, sw in slope.items():
            c[y] = c.get(y, 0) - 3.0 * sw
        s = summarise(terms, b, total, g, lin(terms, c))
        rows.append({"outcome": o, "reference": "2021-2022, trend from 2016-2019", **s,
                     "children": s["b"] * nlow / 100, "children_lo": s["lo95"] * nlow / 100,
                     "children_hi": s["hi95"] * nlow / 100})
        # R1b relative-magnitude bound around the reported contrast
        base = summarise(terms, b, total, g, lin(terms, {2024: 0.5, 2025: 0.5, 2021: -0.5}))
        coef = {int(t[-4:]): bb for t, bb in zip(terms, b)}
        coef[2022] = 0.0
        pairs = [(a, c2) for a, c2 in zip(pre[:-1], pre[1:])] + [(2021, 2022)]
        maxd = max(abs(coef[c2] - coef[a]) for a, c2 in pairs)
        q = stats.t.ppf(0.975, g - 1)
        for mbar in [0.5, 1.0, 2.0]:
            rm.append({"outcome": o, "mbar": mbar, "max_pre_change": maxd, "b": base["b"],
                       "set_lo": base["b"] - mbar * maxd, "set_hi": base["b"] + mbar * maxd,
                       "ci_lo": base["b"] - mbar * maxd - q * base["se"],
                       "ci_hi": base["b"] + mbar * maxd + q * base["se"]})
        brk = (abs(base["b"]) - q * base["se"]) / maxd
        rm.append({"outcome": o, "mbar": "breakdown", "max_pre_change": maxd, "b": base["b"],
                   "set_lo": np.nan, "set_hi": np.nan, "ci_lo": np.nan, "ci_hi": np.nan,
                   "breakdown_mbar": max(brk, 0.0)})
    return pd.DataFrame(rows), pd.DataFrame(rm)


# ---------------------------------------------------------------- R1c composition
def dfl_weights(d, imp, lowv):
    """Low-income children of each year reweighted to the 2021-2022 low-income covariate mix (inverse odds)."""
    w = np.ones(len(d))
    low = lowv == 1
    Z = pd.concat([E.dummies(d["age"].astype(int), "age"), d[["female", "cshcn"]].astype(float),
                   E.dummies(d["race"], "race"), E.dummies(d["educ"], "educ")], axis=1).to_numpy(dtype=float)
    ref = low & d["year"].isin([2021, 2022]).to_numpy()
    for y in sorted(d["year"].unique()):
        if y in (2021, 2022):
            continue
        cur = low & (d["year"] == y).to_numpy()
        m = ref | cur
        lr = LogisticRegression(max_iter=2000, C=1e4)
        sw = d["fwc"].to_numpy()[m]
        lr.fit(Z[m], cur[m].astype(int), sample_weight=sw / sw.mean())
        p = lr.predict_proba(Z[cur])[:, 1]
        odds = (1 - p) / p
        prior = d["fwc"].to_numpy()[cur].sum() / d["fwc"].to_numpy()[ref].sum()
        w[cur] = odds * prior
    return w


def composition_rows(df):
    groups = {
        "Under 200%, reweighted to 2021-2022 mix": (low_default, high_default, dfl_weights),
        "Under 138%": (lambda d, i: d[i] < 138, high_default, None),
        "Under 250%": (lambda d, i: d[i] < 250, high_default, None),
        "200% to 399%": (lambda d, i: (d[i] >= 200) & (d[i] < 400), high_default, None),
    }
    rows = []
    for o in ["y_gap", "y_uninsured", "y_public"]:
        for name, (lf, hf, wf) in groups.items():
            terms, b, total, g = group_model(df, o, lf, hf, wf)
            s = summarise(terms, b, total, g, lin(terms, {2024: 0.5, 2025: 0.5, 2021: -0.5}))
            rows.append({"outcome": o, "group": name, **s, "design_p": design_p(terms, b, total, g)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- R1d first-stage benchmark
def benchmark(df):
    dose = pd.read_csv(ROOT / "data" / "medicaid" / "dose.csv")
    dose = dose[dose["dose"].notna()][["state", "dose", "child_202303"]]
    n = []
    for imp in E.IMPLICATES:
        d = df[(df[imp] < 200) & df["year"].isin([2021, 2022])]
        n.append(d.groupby("state")["fwc"].sum() / 2)
    nlow = pd.concat(n, axis=1).mean(axis=1).rename("n_low").reset_index()
    t = dose.merge(nlow, on="state")
    t["ratio"] = t["child_202303"] / t["n_low"]
    t["bench_per10"] = -10 * t["ratio"]  # points of low-income public coverage per 10-point dose, full pass-through
    bench = float(np.average(t["bench_per10"], weights=t["n_low"]))
    fit = pd.read_csv(EXP / "analysis" / "ext" / "x1_first_stage.csv").set_index("outcome").loc["y_public"]
    return t, {"benchmark_slope_per10": bench, "x1_slope": float(fit.slope), "x1_lo95": float(fit.lo95),
               "x1_hi95": float(fit.hi95), "share": float(fit.slope / bench),
               "share_lo": float(fit.hi95 / bench), "share_hi": float(fit.lo95 / bench),
               "ratio_median": float(t["ratio"].median()), "ratio_min": float(t["ratio"].min()),
               "ratio_max": float(t["ratio"].max())}


# ---------------------------------------------------------------- R1f young children, R1g heterogeneity
def young_rows(df):
    young = lambda d: d["age"] <= 5  # noqa: E731
    rows, years = [], []
    for o in ["y_preventive", "y_gap", "y_uninsured"]:
        terms, b, total, g = group_model(df, o, subset=young)
        s = summarise(terms, b, total, g, lin(terms, {2024: 0.5, 2025: 0.5, 2021: -0.5}))
        rows.append({"outcome": o, "design": "income, ages 0-5", **s, "design_p": design_p(terms, b, total, g)})
        q = stats.t.ppf(0.975, g - 1)
        se = np.sqrt(np.diag(total))
        for t, bb, ss in zip(terms, b, se):
            years.append({"outcome": o, "design": "income", "year": int(t[-4:]), "b": bb, "lo95": bb - q * ss,
                          "hi95": bb + q * ss})
        # dose design by year for ages 0-5
        args = X.argparse.Namespace(spec="dose", group="low200", max_year=2025, contrast="main", dose_col="dose",
                                    dose_form="cont", policy=0, drop_years=[], with_az=0, unweighted=0)
        dd = E.load(args)
        dd = dd[dd["age"] <= 5].reset_index(drop=True)
        et, eb, etot, _, gg = E.estimate(dd, args, o, event=True)
        ese = np.sqrt(np.diag(etot))
        qq = stats.t.ppf(0.975, gg - 1)
        for t, bb, ss in zip(et, eb, ese):
            years.append({"outcome": o, "design": "dose", "year": int(t[-4:]), "b": bb, "lo95": bb - qq * ss,
                          "hi95": bb + qq * ss})
        tp, bp, totp, _, gp = E.estimate(dd, args, o)
        sep = float(np.sqrt(totp[0, 0]))
        rows.append({"outcome": o, "design": "dose per 10 points, ages 0-5", "b": bp[0], "se": sep,
                     "lo95": bp[0] - stats.t.ppf(0.975, gp - 1) * sep, "hi95": bp[0] + stats.t.ppf(0.975, gp - 1) * sep,
                     "p": float(2 * stats.t.sf(abs(bp[0]) / sep, gp - 1)), "design_p": np.nan})
    # raw weighted preventive visit shares, ages 0-5, by year and income group (mean over implicates)
    raw = []
    d0 = df[(df["age"] <= 5) & (df["year"] != 2018) & df["y_preventive"].notna()]
    for y in sorted(d0["year"].unique()):
        for name, fn in [("under 200%", low_default), ("400% or more", high_default)]:
            vals = []
            for imp in E.IMPLICATES:
                g = d0[(d0["year"] == y) & fn(d0, imp)]
                vals.append(np.average(g["y_preventive"], weights=g["fwc"]))
            raw.append({"year": int(y), "group": name, "share": float(np.mean(vals))})
    return pd.DataFrame(rows), pd.DataFrame(years), pd.DataFrame(raw)


def heterogeneity(df):
    """One model per outcome: low by period by age group (reference ages 12-17), age group by year effects."""
    rows = []
    for o in ["y_gap", "y_uninsured", "y_preventive"]:
        dfo = df[~df["year"].isin(E.EXCLUDE.get(o, []))].reset_index(drop=True)
        ag = np.where(dfo["age"] <= 5, "a05", np.where(dfo["age"] <= 11, "a611", "a1217"))
        betas, covs = [], []
        for imp in E.IMPLICATES:
            low, high = low_default(dfo, imp), high_default(dfo, imp)
            d = dfo[low | high]
            a = pd.Series(ag, index=dfo.index)[d.index]
            lowv = low[d.index].to_numpy().astype(float)
            per = d["year"].map(E.PERIODS_MAIN)
            cols = {"low": lowv}
            for grp in ["a05", "a611"]:
                cols[f"low_{grp}"] = lowv * (a == grp).to_numpy()
            for p in ["p1619", "p20", "p23", "post"]:
                pm = (per == p).to_numpy()
                cols[f"low_x_{p}"] = lowv * pm
                for grp in ["a05", "a611"]:
                    cols[f"low_x_{p}_{grp}"] = lowv * pm * (a == grp).to_numpy()
            ay = E.dummies(a + "_" + d["year"].astype(str), "ay")
            Xd = pd.concat([E.dummies(d["state"], "st", drop_first=False), E.dummies(d["year"], "yr"), ay,
                            E.covariates(d), pd.DataFrame(cols, index=d.index)], axis=1)
            Xd = Xd.loc[:, Xd.abs().sum() > 0]
            beta, cov, n, g = E.fit(sparse.csr_matrix(Xd.to_numpy(dtype=float)), list(Xd.columns),
                                    d[o].to_numpy(dtype=float), d["fwc"].to_numpy(dtype=float), d["state"].to_numpy())
            betas.append(beta), covs.append(cov)
        terms = ["low_x_post_a05", "low_x_post_a611"]
        b, total = E.rubin(betas, covs, terms)
        se = np.sqrt(np.diag(total))
        for t, bb, ss in zip(terms, b, se):
            q = stats.t.ppf(0.975, g - 1)
            rows.append({"outcome": o, "contrast": ("0-5" if t.endswith("a05") else "6-11") + " minus 12-17",
                         "b": bb, "se": ss, "lo95": bb - q * ss, "hi95": bb + q * ss,
                         "p": float(2 * stats.t.sf(abs(bb) / ss, g - 1))})
    return pd.DataFrame(rows)


def holm(df_sub):
    p = 2 * stats.t.sf(np.abs(df_sub["b"] / df_sub["se"]), df_sub["clusters"] - 1)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    out = df_sub.copy()
    out["p"], out["p_holm"] = p, adj
    return out


# ---------------------------------------------------------------- R1h X2 robustness
def procedural_relaxed(min_months=12):
    r = pd.read_csv(ROOT / "data" / "medicaid" / "raw" / "renewal-dataset-september-2026-release.csv",
                    low_memory=False)
    r = r.rename(columns={"State Abbreviation": "state", "Reporting Period": "period", "Original or Updated": "ou",
                          "Beneficiaries with a Renewal Due": "due",
                          "Beneficiaries Disenrolled for Procedural Reasons at Renewal": "proc"})
    r = r[(r["period"] >= 202304) & (r["period"] <= 202406)]
    r = r.assign(pref=(r["ou"] == "U").astype(int)).sort_values("pref").drop_duplicates(["state", "period"], keep="last")
    r = r[r["due"].notna() & r["proc"].notna()]
    agg = r.groupby("state").agg(due=("due", "sum"), proc=("proc", "sum"), months=("period", "nunique"))
    agg = agg[agg["months"] >= min_months]
    agg["dose_proc"] = agg["proc"] / agg["due"] * 10
    return agg.reset_index()


def webb_wild(X_, names, y, w, codes, g, draws, rng, term="dose_x_post"):
    j = names.index(term)
    beta, bread = R.wls(X_, y, w)
    a = X_ @ bread[j]
    t_obs = R.t_stat(a, w, y - X_ @ beta, codes, g, beta[j])
    keep = [i for i in range(X_.shape[1]) if i != j]
    beta_r, _ = R.wls(X_[:, keep], y, w)
    fitted_r = X_[:, keep] @ beta_r
    resid_r = y - fitted_r
    proj = bread @ X_.T * w
    vals = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])
    t_star = np.empty(draws)
    for k in range(draws):
        v = rng.choice(vals, size=g)[codes]
        ys = fitted_r + v * resid_r
        bs = proj @ ys
        t_star[k] = R.t_stat(a, w, ys - X_ @ bs, codes, g, bs[j])
    return float((np.abs(t_star) >= abs(t_obs)).mean())


def x2_rows(df, seed):
    dose = pd.read_csv(ROOT / "data" / "medicaid" / "dose.csv")[["state", "dose"]].dropna()
    strict, _ = X.procedural_dose()
    samples = {"complete 15 months": strict[strict["complete"]][["state", "dose_proc"]],
               "at least 12 of 15 months": procedural_relaxed(12)[["state", "dose_proc"]]}
    rng = np.random.default_rng(seed)
    args = X.argparse.Namespace(spec="dose", group="low200", max_year=2025, contrast="main", dose_col="dose",
                                dose_form="cont", policy=0, drop_years=[], with_az=0, unweighted=0)
    rows, states = [], {}
    for name, s in samples.items():
        s = s[s["state"].isin(dose["state"])]
        states[name] = sorted(s["state"])
        d2 = df.merge(s, on="state").rename(columns={"dose_proc": "dose"}).reset_index(drop=True)
        d2["prior_ce"] = 0
        res = X.a1_with(d2, "dose")
        for o in ["y_gap", "y_uninsured", "y_public", "y_preventive", "y_unmet"]:
            dfo = d2[~d2["year"].isin(E.EXCLUDE.get(o, []))].reset_index(drop=True)
            ps = []
            for imp in E.IMPLICATES:
                Xs, names, d, _ = E.design(dfo, args, imp)
                yv = d[o].to_numpy(dtype=float)
                ok = np.isfinite(yv)
                Xd, yv, w, dd = Xs.toarray()[ok], yv[ok], d["fwc"].to_numpy(dtype=float)[ok], d[ok]
                codes, _ = pd.factorize(dd["state"])
                ps.append(webb_wild(Xd, names, yv, w, codes, codes.max() + 1, 999, rng))
            r0 = res[res["outcome"] == o].iloc[0]
            rows.append({"sample": name, "outcome": o, "states": int(s["state"].nunique()), "b": r0.b,
                         "lo95": r0.lo95, "hi95": r0.hi95, "webb_p_median": float(np.median(ps)),
                         "webb_p_max": float(np.max(ps))})
    return pd.DataFrame(rows), states


def multiplier_range(df):
    vals = []
    for imp in E.IMPLICATES:
        d = df[(df[imp] < 200) & df["year"].isin([2024, 2025])]
        vals.append(d.groupby("year")["fwc"].sum().mean())
    pre = []
    for imp in E.IMPLICATES:
        d = df[(df[imp] < 200) & df["year"].isin([2021, 2022])]
        pre.append(d.groupby("year")["fwc"].sum().mean())
    return {"post_mean": float(np.mean(vals)), "post_min": float(np.min(vals)), "post_max": float(np.max(vals)),
            "ref_mean": float(np.mean(pre))}


def fmt(b, lo, hi, d=2):
    return f"{b:.{d}f} ({lo:.{d}f} to {hi:.{d}f})"


NAMES = X.NAMES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EXP / "analysis" / "ext2"))
    ap.add_argument("--seed", type=int, default=20261023)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df = pd.read_parquet(ROOT / "data" / "nsch" / "analytic.parquet")
    md = ["# Robustness checks R1a to R1i (exploratory)", "",
          "Generated by `code/unwinding/extend2.py` from `extension_protocol.md`, Addendum R1. Percentage points, "
          "95% intervals.", ""]
    summ = {}

    mult = multiplier_range(df)
    summ["multiplier"] = mult
    refs, rm = reference_rows(df, mult["post_mean"])
    refs.to_csv(out / "r1a_references.csv", index=False)
    rm.to_csv(out / "r1b_relative_magnitude.csv", index=False)
    md += ["## R1a Reference period and trend (low against higher income), with R1i head counts", "",
           "| Outcome | Reference | Contrast | Children (thousands) |", "|---|---|---|---|"]
    for r in refs.itertuples():
        md.append(f"| {NAMES[r.outcome]} | {r.reference} | {fmt(r.b, r.lo95, r.hi95)} | "
                  f"{r.children / 1e3:,.0f} ({r.children_lo / 1e3:,.0f} to {r.children_hi / 1e3:,.0f}) |")
    md += ["", f"Multiplier (weighted children under 200%, 2024-2025): mean {mult['post_mean'] / 1e6:.2f} million, "
               f"range over implicates {mult['post_min'] / 1e6:.2f} to {mult['post_max'] / 1e6:.2f}; 2021-2022 mean "
               f"{mult['ref_mean'] / 1e6:.2f} million.", "",
           "## R1b Relative-magnitude bound (approximation)", "",
           "| Outcome | Largest pre-period change | Mbar 0.5 | Mbar 1 | Mbar 2 | Breakdown Mbar |", "|---|---|---|---|---|---|"]
    for o in OUTS:
        g = rm[rm["outcome"] == o]
        cells = []
        for mb in [0.5, 1.0, 2.0]:
            r = g[g["mbar"] == mb].iloc[0]
            cells.append(f"{r.ci_lo:.2f} to {r.ci_hi:.2f}")
        brk = g[g["mbar"] == "breakdown"].iloc[0]["breakdown_mbar"]
        md.append(f"| {NAMES[o]} | {g.iloc[0]['max_pre_change']:.2f} | " + " | ".join(cells) + f" | {brk:.2f} |")
    md.append("")
    print("R1a/b done", time.time() - t0, flush=True)

    comp = composition_rows(df)
    comp.to_csv(out / "r1c_composition.csv", index=False)
    md += ["## R1c Composition and income groups (against 400% or more, post against 2021-2022)", "",
           "| Outcome | Group | Contrast | Design check p |", "|---|---|---|---|"]
    for r in comp.itertuples():
        md.append(f"| {NAMES[r.outcome]} | {r.group} | {fmt(r.b, r.lo95, r.hi95)} | {r.design_p:.3f} |")
    md.append("")
    print("R1c done", time.time() - t0, flush=True)

    t, bm = benchmark(df)
    t.to_csv(out / "r1d_benchmark_states.csv", index=False)
    summ["benchmark"] = bm
    md += ["## R1d First-stage benchmark", "",
           f"Full pass-through slope (weighted mean over states): {bm['benchmark_slope_per10']:.2f} points of low-income "
           f"public coverage per 10-point dose (ratio of March 2023 child enrollment to low-income children: median "
           f"{bm['ratio_median']:.2f}, range {bm['ratio_min']:.2f} to {bm['ratio_max']:.2f}). X1 slope "
           f"{bm['x1_slope']:.2f} ({bm['x1_lo95']:.2f} to {bm['x1_hi95']:.2f}), i.e. {100 * bm['share']:.0f}% of the "
           f"benchmark ({100 * bm['share_lo']:.0f}% to {100 * bm['share_hi']:.0f}%).", ""]

    yr, yy, raw = young_rows(df)
    yr.to_csv(out / "r1f_young.csv", index=False)
    yy.to_csv(out / "r1f_young_years.csv", index=False)
    raw.to_csv(out / "r1f_young_raw_preventive.csv", index=False)
    md += ["## R1f Children aged 0 to 5", "", "| Outcome | Design | Estimate | Design check p |", "|---|---|---|---|"]
    for r in yr.itertuples():
        dp = "" if pd.isna(r.design_p) else f"{r.design_p:.3f}"
        md.append(f"| {NAMES[r.outcome]} | {r.design} | {fmt(r.b, r.lo95, r.hi95)} | {dp} |")
    md += ["", "Raw weighted preventive visit share, ages 0-5:", "", "| Year | Under 200% | 400% or more |", "|---|---|---|"]
    for y, g in raw.groupby("year"):
        s = g.set_index("group")["share"]
        md.append(f"| {y} | {s['under 200%']:.1f} | {s['400% or more']:.1f} |")
    md.append("")
    print("R1f done", time.time() - t0, flush=True)

    het = heterogeneity(df)
    het.to_csv(out / "r1g_heterogeneity.csv", index=False)
    sub = pd.read_csv(EXP / "analysis" / "ext" / "x3_subgroups.csv")
    sub = holm(sub[sub["subgroup"] != "All children"].reset_index(drop=True))
    sub.to_csv(out / "r1g_subgroups_holm.csv", index=False)
    md += ["## R1g Age heterogeneity and Holm adjustment", "", "| Outcome | Contrast | Difference | p |", "|---|---|---|---|"]
    for r in het.itertuples():
        md.append(f"| {NAMES[r.outcome]} | {r.contrast} | {fmt(r.b, r.lo95, r.hi95)} | {r.p:.3f} |")
    md += ["", f"Subgroup estimates (X3, {len(sub)}): Holm-adjusted p below 0.05 for "
               f"{int((sub['p_holm'] < 0.05).sum())}:", ""]
    for r in sub.sort_values("p_holm").itertuples():
        if r.p_holm < 0.05:
            md.append(f"- {NAMES[r.outcome]}, {r.subgroup}: {r.b:.2f}, p = {r.p:.4f}, Holm {r.p_holm:.4f}")
    md.append("")
    print("R1g done", time.time() - t0, flush=True)

    x2, states = x2_rows(df, a.seed)
    x2.to_csv(out / "r1h_x2.csv", index=False)
    summ["x2_states"] = states
    md += ["## R1h Procedural exposure: relaxed completeness and Webb wild bootstrap", ""]
    for k, v in states.items():
        md.append(f"- {k}: {len(v)} states ({', '.join(v)})")
    md += ["", "| Sample | Outcome | Coefficient per 10 points | Webb wild p (median, largest) |", "|---|---|---|---|"]
    for r in x2.itertuples():
        md.append(f"| {r.sample} | {NAMES[r.outcome]} | {fmt(r.b, r.lo95, r.hi95)} | "
                  f"{r.webb_p_median:.3f}, {r.webb_p_max:.3f} |")
    md.append("")
    summ["seconds"] = time.time() - t0
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    (out / "report_r1.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
