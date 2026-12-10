"""Exploratory extensions X1 to X5 of the unwinding study (extension_protocol.md, written before this ran).

Every model reuses estimate.py: weighted linear probability, state and year fixed effects, the plan's
covariates, state-clustered CR1 errors, six poverty implicates combined by Rubin's rules, t reference with
(clusters - 1) degrees of freedom. Coefficients are percentage points.

Usage: python extend.py --out <dir>      (default: research/experiments/unwinding-child-care/analysis/ext)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats

import estimate as E

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "research" / "experiments" / "unwinding-child-care"
REF, POST = (2021, 2022), (2024, 2025)
PERIODS = ["p1619", "p20", "p23", "post"]
NAMES = {"y_public": "Public coverage", "y_preventive": "Preventive visit", "y_unmet": "Unmet need",
         "y_gap": "Insurance gap, past 12 months", "y_uninsured": "Uninsured now"}


def tq(level, g):
    return stats.t.ppf(0.5 + level / 2, g - 1)


# ---------------------------------------------------------------- X1 state-level first stage
def state_changes(df, dose):
    rows = []
    for imp in E.IMPLICATES:
        low = df[df[imp] < 200]
        for o in E.MAIN_OUTCOMES:
            ok = low[o].notna() & low["year"].isin(REF + POST)
            g = low[ok]
            per = np.where(g["year"].isin(POST), "post", "ref")
            t = (g.assign(per=per, wy=g[o] * g["fwc"])
                 .groupby(["state", "per"]).agg(wy=("wy", "sum"), w=("fwc", "sum"), n=("fwc", "size")))
            m = (t["wy"] / t["w"]).unstack("per")
            n = t["n"].unstack("per").sum(axis=1)
            rows.append(pd.DataFrame({"state": m.index, "outcome": o, "imp": imp,
                                      "change": (m["post"] - m["ref"]).to_numpy(), "n": n.to_numpy()}))
    ch = (pd.concat(rows).groupby(["state", "outcome"], as_index=False)
          .agg(change=("change", "mean"), n=("n", "mean")))
    ch = ch.merge(dose, on="state", how="inner")
    fits = []
    for o, g in ch.groupby("outcome"):
        X = np.column_stack([np.ones(len(g)), g["dose"].to_numpy()])
        w = g["n"].to_numpy(dtype=float)
        y = g["change"].to_numpy()
        xtwx = X.T @ (X * w[:, None])
        beta = np.linalg.solve(xtwx, X.T @ (w * y))
        e = y - X @ beta
        meat = (X * (w * e)[:, None]).T @ (X * (w * e)[:, None])
        k, n = 2, len(g)
        cov = np.linalg.inv(xtwx) @ meat @ np.linalg.inv(xtwx) * n / (n - k)
        se = float(np.sqrt(cov[1, 1]))
        q = stats.t.ppf(0.975, n - k)
        r = float(np.corrcoef(g["dose"], g["change"])[0, 1])
        fits.append({"outcome": o, "slope": beta[1], "se": se, "lo95": beta[1] - q * se,
                     "hi95": beta[1] + q * se, "intercept": beta[0], "pearson_r": r, "states": n})
    return ch, pd.DataFrame(fits)


# ---------------------------------------------------------------- X2 procedural disenrollment exposure
def procedural_dose():
    r = pd.read_csv(ROOT / "data" / "medicaid" / "raw" / "renewal-dataset-september-2026-release.csv",
                    low_memory=False)
    r = r.rename(columns={"State Abbreviation": "state", "Reporting Period": "period",
                          "Original or Updated": "ou", "Beneficiaries with a Renewal Due": "due",
                          "Beneficiaries Disenrolled for Procedural Reasons at Renewal": "proc"})
    r = r[(r["period"] >= 202304) & (r["period"] <= 202406)]
    r = r.assign(pref=(r["ou"] == "U").astype(int)).sort_values("pref")
    r = r.drop_duplicates(["state", "period"], keep="last")  # updated row where one exists
    months = r["period"].nunique()
    agg = r.groupby("state").agg(due=("due", "sum"), proc=("proc", "sum"), months=("period", "nunique"),
                                 miss_due=("due", lambda s: int(s.isna().sum())),
                                 miss_proc=("proc", lambda s: int(s.isna().sum())))
    agg["complete"] = (agg["months"] == months) & (agg["miss_due"] == 0) & (agg["miss_proc"] == 0)
    agg["proc_rate"] = agg["proc"] / agg["due"]
    agg["dose_proc"] = agg["proc_rate"] * 10  # one unit = 10 points of procedural disenrollment rate
    return agg.reset_index(), months


def a1_with(df, dose_col):
    """Arm A1 (dose by period, low-income group) with another state exposure; returns one row per outcome."""
    args = argparse.Namespace(spec="dose", group="low200", max_year=2025, contrast="main", dose_col=dose_col,
                              dose_form="cont", policy=0, drop_years=[], with_az=0, unweighted=0)
    out = []
    for o in E.MAIN_OUTCOMES:
        terms, b, total, n, g = E.estimate(df, args, o)
        se = float(np.sqrt(total[0, 0]))
        q = tq(0.95, g)
        out.append({"outcome": o, "b": b[0], "se": se, "lo95": b[0] - q * se, "hi95": b[0] + q * se,
                    "n": n, "clusters": g})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- X3 low-income against higher-income
def income_model(df, outcome, by, subset=None):
    df = df[~df["year"].isin(E.EXCLUDE.get(outcome, []))].reset_index(drop=True)
    if subset is not None:
        df = df[subset(df)].reset_index(drop=True)
    betas, covs, ns = [], [], []
    for imp in E.IMPLICATES:
        low = df[imp] < 200
        d = df[low | (df[imp] >= 400)]
        lowv = low[d.index].to_numpy().astype(float)
        if by == "year":
            keys = [y for y in sorted(d["year"].unique()) if y != E.REF_YEAR_EVENT]
            inter = {f"low_x_{y}": lowv * (d["year"] == y).to_numpy() for y in keys}
        else:
            per = d["year"].map(E.PERIODS_MAIN)
            inter = {f"low_x_{p}": lowv * (per == p).to_numpy() for p in PERIODS}
        X = pd.concat([E.dummies(d["state"], "st", drop_first=False), E.dummies(d["year"], "yr"),
                       E.covariates(d), pd.DataFrame({"low": lowv, **inter}, index=d.index)], axis=1)
        X = X.loc[:, X.abs().sum() > 0]  # a subgroup can empty an age dummy
        beta, cov, n, g = E.fit(sparse.csr_matrix(X.to_numpy(dtype=float)), list(X.columns),
                                d[outcome].to_numpy(dtype=float), d["fwc"].to_numpy(dtype=float),
                                d["state"].to_numpy())
        betas.append(beta), covs.append(cov), ns.append(n)
    terms = list(inter)
    b, total = E.rubin(betas, covs, terms)
    return terms, b, total, float(np.mean(ns)), g


def design_and_trend(df, outcome):
    terms, b, total, n, g = income_model(df, outcome, "year")
    idx = {t: i for i, t in enumerate(terms)}
    early = [y for y in [2017, 2018, 2019] if f"low_x_{y}" in idx]
    R = np.zeros((len(early) + 1, len(terms)))
    for r, y in enumerate(early):
        R[r, idx["low_x_2016"]], R[r, idx[f"low_x_{y}"]] = 1, -1
    R[-1, idx["low_x_2021"]] = 1
    rb = R @ b
    q = R.shape[0]
    F = float(rb @ np.linalg.solve(R @ total @ R.T, rb)) / q
    p_design = float(stats.f.sf(F, q, g - 1))
    # raw post contrast in the by-year model: mean(2024, 2025) - mean(2021, 2022), with b_2022 = 0
    raw = np.zeros(len(terms))
    raw[idx["low_x_2024"]] = raw[idx["low_x_2025"]] = 0.5
    raw[idx["low_x_2021"]] = -0.5
    # linear trend through the pre-period points (2016-2019 present, 2021, and 2022 fixed at 0; 2020 left out)
    pre_years = [y for y in [2016, 2017, 2018, 2019, 2021] if f"low_x_{y}" in idx] + [2022]
    x = np.array(pre_years, dtype=float) - np.mean(pre_years)
    slope = np.zeros(len(terms))  # slope = sum x_k b_k / sum x_k^2 (b_2022 = 0 drops out)
    for y, xk in zip(pre_years, x):
        if y != 2022:
            slope[idx[f"low_x_{y}"]] = xk / (x ** 2).sum()
    gap = np.mean(POST) - np.mean(REF)  # 3 years between period midpoints
    adj = raw - gap * slope
    out = {"outcome": outcome, "design_F": F, "design_q": q, "design_p": p_design,
           "raw_b": float(raw @ b), "raw_se": float(np.sqrt(raw @ total @ raw)),
           "trend_per_year": float(slope @ b), "trend_se": float(np.sqrt(slope @ total @ slope)),
           "adj_b": float(adj @ b), "adj_se": float(np.sqrt(adj @ total @ adj)), "clusters": g}
    qq = tq(0.95, g)
    for k in ["raw", "adj"]:
        out[f"{k}_lo95"] = out[f"{k}_b"] - qq * out[f"{k}_se"]
        out[f"{k}_hi95"] = out[f"{k}_b"] + qq * out[f"{k}_se"]
    years = pd.DataFrame({"outcome": outcome, "year": [int(t[-4:]) for t in terms], "b": b,
                          "se": np.sqrt(np.diag(total))})
    years = pd.concat([years, pd.DataFrame({"outcome": [outcome], "year": [2022], "b": [0.0], "se": [0.0]})])
    years["lo95"], years["hi95"] = years["b"] - qq * years["se"], years["b"] + qq * years["se"]
    return out, years.sort_values("year")


SUBGROUPS = {
    "Age 0-5": lambda d: d["age"] <= 5,
    "Age 6-11": lambda d: (d["age"] >= 6) & (d["age"] <= 11),
    "Age 12-17": lambda d: d["age"] >= 12,
    "Special health care needs": lambda d: d["cshcn"] == 1,
    "No special health care needs": lambda d: d["cshcn"] == 0,
}


def subgroup_rows(df):
    rows = []
    for o in E.MAIN_OUTCOMES:
        for name, f in [("All children", None)] + list(SUBGROUPS.items()):
            terms, b, total, n, g = income_model(df, o, "period", subset=f)
            j = terms.index("low_x_post")
            se = float(np.sqrt(total[j, j]))
            q = tq(0.95, g)
            rows.append({"outcome": o, "subgroup": name, "b": b[j], "se": se, "lo95": b[j] - q * se,
                         "hi95": b[j] + q * se, "n": n, "clusters": g})
    return pd.DataFrame(rows)


def low_income_children(df):
    """Weighted number of children under 200% of poverty, mean of 2024 and 2025, mean over implicates."""
    vals = []
    for imp in E.IMPLICATES:
        d = df[(df[imp] < 200) & df["year"].isin(POST)]
        vals.append(d.groupby("year")["fwc"].sum().mean())
    return float(np.mean(vals))


def fmt(b, lo, hi, d=2):
    return f"{b:.{d}f} ({lo:.{d}f} to {hi:.{d}f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EXP / "analysis" / "ext"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df = pd.read_parquet(ROOT / "data" / "nsch" / "analytic.parquet")
    dose = pd.read_csv(ROOT / "data" / "medicaid" / "dose.csv")[["state", "dose"]].dropna()
    md = ["# Exploratory extensions X1 to X5", "",
          "Generated by `code/unwinding/extend.py` from the protocol `extension_protocol.md`; every number is "
          "exploratory. Percentage points; 95% intervals.", ""]
    res = {}

    # X1
    ch, fits = state_changes(df, dose)
    ch.to_csv(out / "x1_state_changes.csv", index=False)
    fits.to_csv(out / "x1_first_stage.csv", index=False)
    md += ["## X1 State-level change (2021-2022 to 2024-2025, children under 200% of poverty) against the dose", "",
           "| Outcome | Slope per 10-point dose (95% interval) | Pearson r | States |", "|---|---|---|---|"]
    for r in fits.itertuples():
        md.append(f"| {NAMES[r.outcome]} | {fmt(r.slope, r.lo95, r.hi95)} | {r.pearson_r:.2f} | {r.states} |")
    md.append("")

    # X2
    proc, months = procedural_dose()
    proc.to_csv(out / "x2_procedural_dose.csv", index=False)
    good = proc[proc["complete"]][["state", "dose_proc", "proc_rate"]]
    dropped = sorted(set(proc["state"]) - set(good["state"]))
    d2 = df.merge(good[["state", "dose_proc"]], on="state", how="inner")
    d2 = d2.merge(dose.rename(columns={"dose": "dose_enrol"}), on="state", how="left")
    d2 = d2[d2["dose_enrol"].notna()]
    d2 = d2.rename(columns={"dose_proc": "dose"}).reset_index(drop=True)
    d2["prior_ce"] = 0
    x2 = a1_with(d2, "dose")
    x2.to_csv(out / "x2_procedural_a1.csv", index=False)
    both = good.merge(dose, on="state")
    r_doses = float(np.corrcoef(both["dose_proc"], both["dose"])[0, 1])
    md += [f"## X2 Arm A1 with procedural disenrollment rate as the exposure (per 10 points)", "",
           f"Window 202304 to 202406 ({months} reporting periods), all ages. States with a complete series and an "
           f"enrollment dose: {d2['state'].nunique()}. Left out (incomplete series or no dose): "
           f"{', '.join(dropped) if dropped else 'none'}. Procedural rate: median "
           f"{100 * good['proc_rate'].median():.1f}%, range {100 * good['proc_rate'].min():.1f}% to "
           f"{100 * good['proc_rate'].max():.1f}%. Correlation with the enrollment dose: {r_doses:.2f}.", "",
           "| Outcome | Coefficient (95% interval) | SE | Children | States |", "|---|---|---|---|---|"]
    for r in x2.itertuples():
        md.append(f"| {NAMES[r.outcome]} | {fmt(r.b, r.lo95, r.hi95)} | {r.se:.2f} | {r.n:.0f} | {r.clusters} |")
    md.append("")
    res["x2_states"] = int(d2["state"].nunique())
    res["x2_corr_with_dose"] = r_doses

    # X3
    dt, years = [], []
    for o in E.MAIN_OUTCOMES:
        r, y = design_and_trend(df, o)
        dt.append(r), years.append(y)
    dt = pd.DataFrame(dt)
    dt.to_csv(out / "x3_design_trend.csv", index=False)
    pd.concat(years).to_csv(out / "x3_event_years.csv", index=False)
    sub = subgroup_rows(df)
    sub.to_csv(out / "x3_subgroups.csv", index=False)
    md += ["## X3 Children under 200% against children at 400% or more of poverty, no dose", "",
           "Post contrast = mean(2024, 2025) minus mean(2021, 2022) in the by-year model. Trend-adjusted: minus 3 "
           "times the linear pre-period trend (2016-2019 and 2021, with 2022 at 0; 2020 left out).", "",
           "| Outcome | Post contrast | Design check p (restrictions) | Pre-trend per year | Trend-adjusted |",
           "|---|---|---|---|---|"]
    for r in dt.itertuples():
        md.append(f"| {NAMES[r.outcome]} | {fmt(r.raw_b, r.raw_lo95, r.raw_hi95)} | {r.design_p:.3f} ({r.design_q}) "
                  f"| {r.trend_per_year:.2f} (SE {r.trend_se:.2f}) | {fmt(r.adj_b, r.adj_lo95, r.adj_hi95)} |")
    md += ["", "Subgroups (period model, low-income by 2024-2025 coefficient):", "",
           "| Outcome | Subgroup | Coefficient (95% interval) | Children |", "|---|---|---|---|"]
    for r in sub.itertuples():
        md.append(f"| {NAMES[r.outcome]} | {r.subgroup} | {fmt(r.b, r.lo95, r.hi95)} | {r.n:.0f} |")
    md.append("")

    # X4
    nlow = low_income_children(df)
    res["low_income_children_2024_2025"] = nlow
    md += ["## X4 Size in children", "",
           f"Weighted children under 200% of poverty, 2024-2025: {nlow / 1e6:.2f} million.", ""]
    x4 = []
    for r in dt.itertuples():
        if r.raw_lo95 > 0 or r.raw_hi95 < 0:
            if r.design_p >= 0.05:
                k = nlow / 100
                x4.append({"outcome": r.outcome, "children": r.raw_b * k, "lo95": r.raw_lo95 * k,
                           "hi95": r.raw_hi95 * k})
                md.append(f"- {NAMES[r.outcome]}: {r.raw_b * k / 1e3:,.0f} thousand children "
                          f"({r.raw_lo95 * k / 1e3:,.0f} to {r.raw_hi95 * k / 1e3:,.0f} thousand).")
            else:
                md.append(f"- {NAMES[r.outcome]}: interval excludes 0 but the design check rejects "
                          f"(p = {r.design_p:.3f}); not scaled.")
    pd.DataFrame(x4).to_csv(out / "x4_children.csv", index=False)
    md.append("")

    # X5
    m = json.loads((EXP / "runs" / "E3-A1-D1-s0" / "a1" / "metrics.json").read_text())
    x5 = []
    for o in E.MAIN_OUTCOMES:
        se_a1 = m[f"test/{o[2:]}_se"]
        se_inc = float(dt.loc[dt.outcome == o, "raw_se"].iloc[0])
        x5.append({"outcome": o, "se_dose": se_a1, "mde_dose_95": 2.80 * se_a1, "mde_dose_975": 3.10 * se_a1,
                   "se_income": se_inc, "mde_income_95": 2.80 * se_inc})
    x5 = pd.DataFrame(x5)
    x5.to_csv(out / "x5_detectable.csv", index=False)
    md += ["## X5 Minimum detectable effect (alpha 0.05 two-sided, power 0.8; 3.1 x SE for 97.5%)", "",
           "| Outcome | Dose design SE | MDE per 10-point dose (95% / 97.5%) | Income comparison SE | MDE |",
           "|---|---|---|---|---|"]
    for r in x5.itertuples():
        md.append(f"| {NAMES[r.outcome]} | {r.se_dose:.2f} | {r.mde_dose_95:.2f} / {r.mde_dose_975:.2f} | "
                  f"{r.se_income:.2f} | {r.mde_income_95:.2f} |")
    md.append("")
    res["seconds"] = time.time() - t0
    (out / "ext_summary.json").write_text(json.dumps(res, indent=1))
    (out / "report_ext.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
