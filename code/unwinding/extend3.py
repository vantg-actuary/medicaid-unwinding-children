"""Further robustness checks R2a to R2e of the unwinding study (extension_protocol.md, Addendum R2, written first).

Usage: python extend3.py [--out <dir>]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import estimate as E
import extend as X
import extend2 as X2

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "research" / "experiments" / "unwinding-child-care"
ENROLL = "Medicaid and CHIP Child Enrollment"


def low_public_share(df, years=(2021, 2022)):
    vals = []
    for imp in E.IMPLICATES:
        d = df[(df[imp] < 200) & df["year"].isin(years) & df["y_public"].notna()]
        vals.append(d.groupby("state").apply(lambda g: np.average(g["y_public"], weights=g["fwc"]), include_groups=False))
    return pd.concat(vals, axis=1).mean(axis=1).rename("public_share").reset_index()


def first_stage(df, expo, label, share):
    """X1 slope of survey public coverage change on an exposure (10-point units), against the proportional benchmark."""
    ch, fits = X.state_changes(df, expo[["state", "dose"]])
    f = fits.set_index("outcome").loc["y_public"]
    g = ch[ch["outcome"] == "y_public"].merge(share, on="state")
    # share is in points (0-100); a 10% proportional fall in coverage removes share/10 points
    bench = float(np.average(-g["public_share"] / 10, weights=g["n"]))
    return {"exposure": label, "states": int(f.states), "slope": float(f.slope), "lo95": float(f.lo95),
            "hi95": float(f.hi95), "benchmark": bench, "share": float(f.slope / bench),
            "share_lo": float(f.hi95 / bench), "share_hi": float(f.lo95 / bench)}


def window_exposure():
    d = pd.read_csv(ROOT / "data" / "medicaid" / "raw" / "pi-dataset-september-2026-release.csv", low_memory=False)
    d = d[d["Preliminary or Updated"] == "U"][["State Abbreviation", "Reporting Period", ENROLL]]
    d.columns = ["state", "period", "enroll"]
    d["enroll"] = pd.to_numeric(d["enroll"].astype(str).str.replace(",", ""), errors="coerce")
    d = d[d["enroll"] > 0].drop_duplicates(["state", "period"], keep="last")
    w1 = [y * 100 + m for y in (2021, 2022) for m in range(1, 13)]
    w2 = [y * 100 + m for y in (2024, 2025) for m in range(1, 13)]
    rows, dropped = [], []
    for st, g in d.groupby("state"):
        s = g.set_index("period")["enroll"]
        if not (set(w1) <= set(s.index) and set(w2) <= set(s.index)):
            dropped.append(st)
            continue
        a, b = s.loc[w1].mean(), s.loc[w2].mean()
        rows.append({"state": st, "enroll_2122": a, "enroll_2425": b, "dose": -(b / a - 1) * 10})
    return pd.DataFrame(rows), sorted(dropped)


def rm_cumulative(df):
    rows = []
    for o in ["y_gap", "y_uninsured", "y_public", "y_preventive", "y_unmet"]:
        terms, b, total, g = X2.group_model(df, o)
        base = X2.summarise(terms, b, total, g, X2.lin(terms, {2024: 0.5, 2025: 0.5, 2021: -0.5}))
        coef = {int(t[-4:]): bb for t, bb in zip(terms, b)}
        coef[2022] = 0.0
        pre = [y for y in X2.PRE if y in coef]
        pairs = list(zip(pre[:-1], pre[1:])) + [(2021, 2022)]
        maxd = max(abs(coef[c] - coef[a]) for a, c in pairs)
        q = stats.t.ppf(0.975, g - 1)
        k = 2.5  # mean number of post-2022 steps of 2024 (2) and 2025 (3)
        for mbar in [0.25, 0.5, 1.0]:
            rows.append({"outcome": o, "mbar": mbar, "b": base["b"], "se": base["se"], "max_pre_change": maxd,
                         "ci_lo": base["b"] - k * mbar * maxd - q * base["se"],
                         "ci_hi": base["b"] + k * mbar * maxd + q * base["se"]})
        rows.append({"outcome": o, "mbar": "breakdown", "b": base["b"], "se": base["se"], "max_pre_change": maxd,
                     "ci_lo": np.nan, "ci_hi": np.nan,
                     "breakdown_mbar": max((abs(base["b"]) - q * base["se"]) / (k * maxd), 0.0)})
    return pd.DataFrame(rows)


def young_refs(df):
    young = lambda d: d["age"] <= 5  # noqa: E731
    rows = []
    for o in ["y_preventive", "y_gap", "y_uninsured"]:
        terms, b, total, g = X2.group_model(df, o, subset=young)
        pre = [y for y in X2.PRE if f"low_x_{y}" in terms]
        refs = {"2021-2022": {2021: 0.5, 2022: 0.5}, "2016-2019": {y: 1 / len(pre) for y in pre},
                "2021 only": {2021: 1.0}}
        for name, ref in refs.items():
            c = {2024: 0.5, 2025: 0.5}
            for y, w in ref.items():
                c[y] = c.get(y, 0) - w
            rows.append({"outcome": o, "comparison": "400% or more", "reference": name,
                         **X2.summarise(terms, b, total, g, X2.lin(terms, c))})
        x = np.array(pre, dtype=float) - np.mean(pre)
        c = {2024: 0.5, 2025: 0.5, 2021: -0.5}
        for y, xi in zip(pre, x):
            c[y] = c.get(y, 0) - 3.0 * xi / (x ** 2).sum()
        rows.append({"outcome": o, "comparison": "400% or more", "reference": "2021-2022, trend from 2016-2019",
                     **X2.summarise(terms, b, total, g, X2.lin(terms, c))})
    mid = lambda d, i: (d[i] >= 200) & (d[i] < 400)  # noqa: E731
    terms, b, total, g = X2.group_model(df, "y_preventive", high_fn=mid, subset=young)
    rows.append({"outcome": "y_preventive", "comparison": "200% to 399%", "reference": "2021-2022",
                 **X2.summarise(terms, b, total, g, X2.lin(terms, {2024: 0.5, 2025: 0.5, 2021: -0.5})),
                 "design_p": X2.design_p(terms, b, total, g)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EXP / "analysis" / "ext3"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df = pd.read_parquet(ROOT / "data" / "nsch" / "analytic.parquet")
    share = low_public_share(df)
    share.to_csv(out / "r2a_low_public_share.csv", index=False)
    dose = pd.read_csv(ROOT / "data" / "medicaid" / "dose.csv")[["state", "dose"]].dropna()
    win, dropped = window_exposure()
    win.to_csv(out / "r2a_window_exposure.csv", index=False)
    fs_rows = [first_stage(df, dose, "planned dose, Mar 2023 to Jun 2024", share),
               first_stage(df, win[win["state"].isin(dose["state"])], "window-matched, 2021-2022 to 2024-2025", share)]
    corr = float(np.corrcoef(*dose.merge(win, on="state")[["dose_x", "dose_y"]].to_numpy().T)[0, 1])
    # R2b placebo first stage on pre-period changes
    X.REF, X.POST = (2016, 2017), (2018, 2019)
    ch, fits = X.state_changes(df, dose)
    X.REF, X.POST = (2021, 2022), (2024, 2025)
    pf = fits.set_index("outcome").loc["y_public"]
    fs = pd.DataFrame(fs_rows)
    fs.to_csv(out / "r2a_first_stage.csv", index=False)
    placebo = {"slope": float(pf.slope), "lo95": float(pf.lo95), "hi95": float(pf.hi95), "states": int(pf.states)}
    print("R2a/b done", time.time() - t0, flush=True)

    rm = rm_cumulative(df)
    rm.to_csv(out / "r2c_rm_cumulative.csv", index=False)
    print("R2c done", time.time() - t0, flush=True)
    yr = young_refs(df)
    yr.to_csv(out / "r2d_young_references.csv", index=False)
    print("R2d done", time.time() - t0, flush=True)

    ref = pd.read_csv(EXP / "analysis" / "ext2" / "r1a_references.csv")
    keep = ["2021-2022 (as reported)", "2016-2019", "2021-2022, trend from 2016-2019"]
    hc = ref[ref["reference"].isin(keep) & ref["outcome"].isin(["y_gap", "y_uninsured"])]
    hc = hc[["outcome", "reference", "b", "lo95", "hi95", "children", "children_lo", "children_hi"]]
    hc.to_csv(out / "r2e_headcount.csv", index=False)

    n = X.NAMES
    md = ["# Further robustness checks R2a to R2e (exploratory)", "",
          "Generated by `code/unwinding/extend3.py` from `extension_protocol.md`, Addendum R2.", "",
          "## R2a Proportional benchmark", "",
          "| Exposure | States | X1 slope (95%) | Proportional benchmark | Share of benchmark |", "|---|---|---|---|---|"]
    for r in fs.itertuples():
        md.append(f"| {r.exposure} | {r.states} | {r.slope:.2f} ({r.lo95:.2f} to {r.hi95:.2f}) | {r.benchmark:.2f} | "
                  f"{100 * r.share:.0f}% ({100 * r.share_lo:.0f}% to {100 * r.share_hi:.0f}%) |")
    md += ["", f"Window-matched exposure: states dropped for missing months: {', '.join(dropped) if dropped else 'none'}; "
               f"correlation with the planned dose {corr:.2f}; median decline "
               f"{win['dose'].median() * 10:.1f}% (range {win['dose'].min() * 10:.1f}% to {win['dose'].max() * 10:.1f}%).", "",
           "## R2b Placebo first stage (2016-2017 to 2018-2019 against the planned dose)", "",
           f"Slope {placebo['slope']:.2f} ({placebo['lo95']:.2f} to {placebo['hi95']:.2f}), {placebo['states']} states.", "",
           "## R2c Cumulative relative-magnitude bound (income comparison, 2024-2025 against 2021-2022)", "",
           "| Outcome | Estimate | Mbar 0.25 | Mbar 0.5 | Mbar 1 | Breakdown Mbar |", "|---|---|---|---|---|---|"]
    for o in ["y_gap", "y_uninsured", "y_public", "y_preventive", "y_unmet"]:
        g = rm[rm["outcome"] == o]
        cells = [f"{g[g['mbar'] == m].iloc[0].ci_lo:.2f} to {g[g['mbar'] == m].iloc[0].ci_hi:.2f}" for m in [0.25, 0.5, 1.0]]
        brk = g[g["mbar"] == "breakdown"].iloc[0]["breakdown_mbar"]
        md.append(f"| {n[o]} | {g.iloc[0].b:.2f} | " + " | ".join(cells) + f" | {brk:.2f} |")
    md += ["", "## R2d Ages 0-5, reference sensitivity", "", "| Outcome | Comparison | Reference | Estimate (95%) | p |",
           "|---|---|---|---|---|"]
    for r in yr.itertuples():
        md.append(f"| {n[r.outcome]} | {r.comparison} | {r.reference} | {r.b:.2f} ({r.lo95:.2f} to {r.hi95:.2f}) | {r.p:.4f} |")
    dp = yr[yr["comparison"] == "200% to 399%"]["design_p"].iloc[0]
    md += ["", f"Design check p, ages 0-5 against 200% to 399%: {dp:.3f}.", "",
           "## R2e Head counts across the three references of Table 3 (thousands)", "",
           "| Outcome | Reference | Estimate | Children |", "|---|---|---|---|"]
    for r in hc.itertuples():
        md.append(f"| {n[r.outcome]} | {r.reference} | {r.b:.2f} ({r.lo95:.2f} to {r.hi95:.2f}) | "
                  f"{r.children / 1e3:,.0f} ({r.children_lo / 1e3:,.0f} to {r.children_hi / 1e3:,.0f}) |")
    (out / "summary.json").write_text(json.dumps({"placebo_first_stage": placebo, "window_dropped": dropped,
                                                  "window_corr_with_dose": corr, "seconds": time.time() - t0}, indent=1))
    (out / "report_r2.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
