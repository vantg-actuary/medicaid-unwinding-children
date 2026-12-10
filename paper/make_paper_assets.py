"""Tables and figures of the unwinding paper, from the analysis files and the analytic table.

Usage (from paper/): python make_paper_assets.py
Reads   ../research/experiments/unwinding-child-care/{analysis, runs}, ../data/nsch/analytic.parquet,
        ../data/medicaid/dose.csv
Writes  tables/*.tex, figures/*.pdf|png, numbers.json (every number the text quotes that is not in a table)
Run figures with the house style module in figstyle/figstyle.py (set FIGSTYLE_DIR to that folder).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXP = ROOT / "research" / "experiments" / "unwinding-child-care"
AN = EXP / "analysis"
EXT = AN / "ext"
EXT2 = AN / "ext2"
sys.path.insert(0, os.environ.get("FIGSTYLE_DIR", str(Path(__file__).resolve().parent / "figstyle")))  # folder holding figstyle.py (house plotting style)
import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402

IMPL = [f"fpl_i{i}" for i in range(1, 7)]
OUT_NAMES = {"y_public": "Public coverage", "y_uninsured": "Uninsured now", "y_gap": "Insurance gap",
             "y_preventive": "Preventive visit", "y_unmet": "Unmet need"}
ORDER = ["y_public", "y_uninsured", "y_gap", "y_preventive", "y_unmet"]
NUM = {}


def ci(b, lo, hi, d=2):
    return f"${b:.{d}f}$ (${lo:.{d}f}$, ${hi:.{d}f}$)".replace("$-", "$-")


def r2(x):
    """Two decimals, half up (0.495 prints 0.50)."""
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(repr(float(x))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def metrics(run, att="a1"):
    return json.loads((EXP / "runs" / run / att / "metrics.json").read_text())


def last_done(run):
    best = None
    for p in sorted((EXP / "runs" / run).glob("a*/run.json"), key=lambda p: int(p.parent.name[1:])):
        r = json.loads(p.read_text())
        if r.get("state") == "done" and not r.get("void") and (p.parent / "metrics.json").exists():
            best = p.parent.name
    return best


# ---------------------------------------------------------------- Table 1: sample by period and income group
def table1():
    d = pd.read_parquet(ROOT / "data" / "nsch" / "analytic.parquet")
    periods = {"2016--2019": [2016, 2017, 2018, 2019], "2021--2022": [2021, 2022], "2024--2025": [2024, 2025]}
    rows = {}
    for label, years in periods.items():
        for grp in ["low", "high"]:
            vals = {k: [] for k in ["n", "age05", "cshcn", "hisp", "black"] + ORDER}
            for imp in IMPL:
                g = d[d["year"].isin(years)]
                g = g[g[imp] < 200] if grp == "low" else g[g[imp] >= 400]
                w = g["fwc"]
                vals["n"].append(len(g))
                vals["age05"].append(100 * np.average(g["age"] <= 5, weights=w))
                vals["cshcn"].append(100 * np.average(g["cshcn"], weights=w))
                vals["hisp"].append(100 * np.average(g["race"] == "hispanic", weights=w))
                vals["black"].append(100 * np.average(g["race"] == "black", weights=w))
                for o in ORDER:
                    gg = g[g[o].notna()]
                    if o == "y_preventive":
                        gg = gg[gg["year"] != 2018]
                    vals[o].append(np.average(gg[o], weights=gg["fwc"]))
            rows[(label, grp)] = {k: float(np.mean(v)) for k, v in vals.items()}
    cols = [(p, g) for p in periods for g in ["low", "high"]]
    spec = [("Children (unweighted)", "n", "{:,.0f}"), ("Age 0--5 (\\%)", "age05", "{:.1f}"),
            ("Special health care needs (\\%)", "cshcn", "{:.1f}"), ("Hispanic (\\%)", "hisp", "{:.1f}"),
            ("Black, non-Hispanic (\\%)", "black", "{:.1f}")]
    out = ["\\begin{tabular}{l" + "rr" * len(periods) + "}", "\\toprule",
           " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{p}}}" for p in periods) + " \\\\",
           " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(periods))),
           " & " + " & ".join(["$<$200\\%", "$\\ge$400\\%"] * len(periods)) + " \\\\", "\\midrule"]
    for name, k, f in spec:
        out.append(name + " & " + " & ".join(f.format(rows[c][k]).replace(",", "{,}") for c in cols) + " \\\\")
    out += ["\\midrule", "\\multicolumn{7}{l}{\\emph{Weighted share of children (\\%)}} \\\\"]
    for o in ORDER:
        out.append("\\quad " + OUT_NAMES[o] + " & " + " & ".join(f"{rows[c][o]:.1f}" for c in cols) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    (HERE / "tables" / "sample.tex").write_text("\n".join(out), encoding="utf-8")
    NUM["sample_rows_total"] = int(len(d))
    NUM["sample_states"] = int(d["state"].nunique())
    NUM["low_post_uninsured"] = rows[("2024--2025", "low")]["y_uninsured"]
    NUM["low_ref_uninsured"] = rows[("2021--2022", "low")]["y_uninsured"]
    NUM["low_post_gap"] = rows[("2024--2025", "low")]["y_gap"]
    NUM["low_ref_gap"] = rows[("2021--2022", "low")]["y_gap"]


# ---------------------------------------------------------------- Table 2: planned claims
def table2():
    m3 = metrics("E3-A1-D1-s0")
    m5 = metrics("E4b-A5-D2-s0")
    m4 = metrics("E4-A4-D1-s0")
    x5 = pd.read_csv(EXT / "x5_detectable.csv").set_index("outcome")
    e6att = last_done("E6-V9-D1-s0")
    m6 = metrics("E6-V9-D1-s0", e6att) if e6att else None
    claim = {"y_public": "C0$^a$", "y_preventive": "C1", "y_unmet": "C2$^a$", "y_gap": "C3", "y_uninsured": "C3"}
    out = ["\\begin{tabular}{lrrrrr}", "\\toprule",
           "Outcome (claim) & Dose coefficient & Design & Wild & Perm. & MDE \\\\",
           " & per 10 points & check $p$ & $p$ & $p$ & \\\\", "\\midrule"]
    for o in ORDER:
        n = o[2:]
        conf = o in ("y_preventive", "y_unmet")
        lo, hi = (m3[f"test/{n}_lo975"], m3[f"test/{n}_hi975"]) if conf else (m3[f"test/{n}_lo95"], m3[f"test/{n}_hi95"])
        wild = r2(m6[f"test/{n}_wild_p"]) if m6 else "--"
        perm = r2(m6[f"test/{n}_perm_p"]) if m6 else "--"
        mde = x5.loc[o, "mde_dose_975"] if conf else x5.loc[o, "mde_dose_95"]
        out.append(f"{OUT_NAMES[o]} ({claim[o]}) & {ci(m3[f'test/{n}_b'], lo, hi)} & "
                   f"{m3[f'test/{n}_design_p']:.3f} & {wild} & {perm} & {mde:.1f} \\\\")
    out += ["\\midrule",
            "\\multicolumn{6}{l}{\\emph{Placebo group, $\\ge$400\\% of poverty (C4), 95\\% intervals}} \\\\",
            f"\\quad Insurance gap & {ci(m5['test/gap_b'], m5['test/gap_lo95'], m5['test/gap_hi95'])} & & & & \\\\",
            f"\\quad Preventive visit & {ci(m5['test/preventive_b'], m5['test/preventive_lo95'], m5['test/preventive_hi95'])} & & & & \\\\",
            f"\\quad Unmet need & {ci(m5['test/unmet_b'], m5['test/unmet_lo95'], m5['test/unmet_hi95'])} & & & & \\\\",
            "\\multicolumn{6}{l}{\\emph{Triple difference, both income groups, state-by-year effects, 95\\%}} \\\\",
            f"\\quad Unmet need (C2$^a$) & {ci(m4['test/unmet_b'], m4['test/unmet_lo95'], m4['test/unmet_hi95'])} & & & & \\\\",
            "\\bottomrule", "\\end{tabular}"]
    (HERE / "tables" / "planned.tex").write_text("\n".join(out), encoding="utf-8")
    NUM["e6_attempt"] = e6att
    if m6:
        NUM["e6"] = {k: v for k, v in m6.items() if k.startswith("test/")}


# ---------------------------------------------------------------- Table 3: income comparison
def table3():
    dt = pd.read_csv(EXT / "x3_design_trend.csv").set_index("outcome")
    ref = pd.read_csv(EXT2 / "r1a_references.csv")
    rm = pd.read_csv(AN / "ext3" / "r2c_rm_cumulative.csv")
    cols = ["2021-2022 (as reported)", "2016-2019", "2021-2022, trend from 2016-2019"]
    out = ["\\begin{tabular}{lrrrrr}", "\\toprule",
           " & \\multicolumn{3}{c}{Difference against reference} & Design & Breakdown \\\\",
           "\\cmidrule(lr){2-4}",
           "Outcome & 2021--2022 & 2016--2019 & Trend-adj. & check $p$ & $\\bar{M}$ \\\\", "\\midrule"]
    for o in ["y_gap", "y_uninsured", "y_public", "y_preventive", "y_unmet"]:
        g = ref[ref["outcome"] == o].set_index("reference")
        brk = rm[(rm["outcome"] == o) & (rm["mbar"] == "breakdown")]["breakdown_mbar"].iloc[0]
        est = " & ".join(f"${g.loc[c, 'b']:.2f}$" for c in cols)
        iv = " & ".join(f"\\scriptsize(${g.loc[c, 'lo95']:.2f}$, ${g.loc[c, 'hi95']:.2f}$)" for c in cols)
        out.append(f"{OUT_NAMES[o]} & {est} & {dt.loc[o, 'design_p']:.3f} & {brk:.2f} \\\\")
        out.append(f" & {iv} & & \\\\[2pt]")
    out += ["\\bottomrule", "\\end{tabular}"]
    (HERE / "tables" / "income.tex").write_text("\n".join(out), encoding="utf-8")


# ---------------------------------------------------------------- figures
TILES = {"AK": (0, 0), "ME": (11, 0), "VT": (10, 1), "NH": (11, 1),
         "WA": (1, 2), "ID": (2, 2), "MT": (3, 2), "ND": (4, 2), "MN": (5, 2), "IL": (6, 2), "WI": (7, 2),
         "MI": (8, 2), "NY": (9, 2), "RI": (10, 2), "MA": (11, 2),
         "OR": (1, 3), "NV": (2, 3), "WY": (3, 3), "SD": (4, 3), "IA": (5, 3), "IN": (6, 3), "OH": (7, 3),
         "PA": (8, 3), "NJ": (9, 3), "CT": (10, 3),
         "CA": (1, 4), "UT": (2, 4), "CO": (3, 4), "NE": (4, 4), "MO": (5, 4), "KY": (6, 4), "WV": (7, 4),
         "VA": (8, 4), "MD": (9, 4), "DE": (10, 4),
         "AZ": (2, 5), "NM": (3, 5), "KS": (4, 5), "AR": (5, 5), "TN": (6, 5), "NC": (7, 5), "SC": (8, 5),
         "DC": (9, 5),
         "OK": (4, 6), "LA": (5, 6), "MS": (6, 6), "AL": (7, 6), "GA": (8, 6),
         "HI": (0, 7), "TX": (4, 7), "FL": (9, 7)}


def fig_exposure():
    dose = pd.read_csv(ROOT / "data" / "medicaid" / "dose.csv").set_index("state")["dose"] * 10
    ch = pd.read_csv(EXT / "x1_state_changes.csv")
    fit = pd.read_csv(EXT / "x1_first_stage.csv").set_index("outcome")
    fig = plt.figure(figsize=(fs.WIDTHS["lncs"], 2.05))
    axm = fig.add_axes([0.0, 0.10, 0.50, 0.84])
    axc = fig.add_axes([0.08, 0.04, 0.34, 0.035])
    axs = fig.add_axes([0.645, 0.20, 0.345, 0.70])
    norm = Normalize(vmin=-5, vmax=float(np.ceil(dose.max() / 5) * 5))
    cmap = plt.get_cmap("house_seq")
    for st, (c, r) in TILES.items():
        v = dose.get(st, np.nan)
        face = "#EFEFEF" if not np.isfinite(v) else cmap(norm(v))
        axm.add_patch(plt.Rectangle((c, -r), 0.92, 0.92, facecolor=face, edgecolor="#C8C8C8", lw=0.4,
                                    hatch="////" if not np.isfinite(v) else None))
        txt = "#FFFFFF" if np.isfinite(v) and norm(v) > 0.55 else fs.PALETTE["ink"]
        axm.text(c + 0.46, -r + 0.46, st, ha="center", va="center", fontsize=6.8, color=txt)
    axm.set_xlim(-0.1, 12.0)
    axm.set_ylim(-7.15, 1.9)
    axm.set_aspect("equal")
    axm.axis("off")
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=axc, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.solids.set_rasterized(False)  # keep the figure fully vector
    cb.ax.tick_params(labelsize=6.5, length=2)
    cb.set_label("Child enrollment decline, Mar 2023 to Jun 2024 (%)", fontsize=6.8)
    axm.text(0.0, 1.0, "(a)", transform=axm.transAxes, va="top", fontsize=8)

    g = ch[ch["outcome"] == "y_public"].copy()
    g["pct"] = g["dose"] * 10
    s = 6 + 40 * g["n"] / g["n"].max()
    axs.scatter(g["pct"], g["change"], s=s, color=fs.PALETTE["main"], alpha=0.55, edgecolor="white", lw=0.4, zorder=3)
    f = fit.loc["y_public"]
    xs = np.linspace(0, g["pct"].max(), 50)
    axs.plot(xs, f.intercept + f.slope * xs / 10, color=fs.PALETTE["deep"], lw=1.1, zorder=4)
    axs.axhline(0, color=fs.PALETTE["neutral"], lw=0.7, zorder=1)
    for _, r in g.reindex(g["pct"].sort_values().index).iloc[[-1, -2]].iterrows():
        axs.annotate(r["state"], (r["pct"], r["change"]), xytext=(3, 2), textcoords="offset points", fontsize=6)
    axs.set_xlabel("Enrollment decline (%)")
    axs.set_ylabel("Public coverage change (points)")
    fig.text(0.535, 0.985, "(b)", va="top", fontsize=8)
    for t in axs.get_xticklabels() + axs.get_yticklabels():
        t.set_fontsize(7)
    fs.apply_title_case(axs)
    fig.savefig(HERE / "figures" / "fig_exposure.pdf")
    fig.savefig(HERE / "figures" / "fig_exposure.png", dpi=300)
    plt.close(fig)
    NUM["dose_pct_min"] = float(dose.min())
    NUM["dose_pct_max"] = float(dose.max())
    NUM["dose_pct_q1"], NUM["dose_pct_q3"] = (float(x) for x in dose.quantile([0.25, 0.75]))


def fig_event():
    ev = pd.read_csv(AN / "event_study.csv")
    inc = pd.read_csv(EXT / "x3_event_years.csv")
    outs = ["y_uninsured", "y_gap", "y_preventive", "y_unmet"]
    fig, axes = fs.subplots(2, 4, width="lncs", height=2.9, sharex=True)
    rows = [("Dose design, per 10 points", ev, fs.PALETTE["slate"]),
            ("Low against higher income", inc, fs.PALETTE["main"])]
    for i, (label, data, col) in enumerate(rows):
        for j, o in enumerate(outs):
            ax = axes[i, j]
            g = data[data["outcome"] == o][["year", "b", "lo95", "hi95"]].copy()
            if 2022 not in set(g["year"]):
                g = pd.concat([g, pd.DataFrame({"year": [2022], "b": [0.0], "lo95": [0.0], "hi95": [0.0]})])
            g = g.sort_values("year")
            ax.axvspan(2023.5, 2025.5, color=fs.PALETTE["lilac"], alpha=0.22, lw=0, zorder=0)
            ax.axvspan(2022.5, 2023.5, color=fs.PALETTE["lilac"], alpha=0.09, lw=0, zorder=0)
            ax.axhline(0, color=fs.PALETTE["neutral"], lw=0.7, zorder=1)
            ax.vlines(g["year"], g["lo95"], g["hi95"], color=col, lw=0.9, zorder=2)
            ref = g["year"] == 2022
            ax.plot(g.loc[~ref, "year"], g.loc[~ref, "b"], "o", ms=2.8, color=col, zorder=3)
            ax.plot(g.loc[ref, "year"], g.loc[ref, "b"], "o", ms=2.8, mfc="white", mec=col, mew=0.8, zorder=3)
            ax.set_xlim(2015.4, 2025.6)
            ax.set_xticks([2016, 2019, 2022, 2025])
            ax.set_xticklabels(["'16", "'19", "'22", "'25"])
            ax.tick_params(labelsize=7)
            if i == 0:
                ax.set_title(OUT_NAMES[o], fontsize=7.5)
            if j == 0:
                ax.set_ylabel(label, fontsize=6.8)
        lim = max(abs(a.get_ylim()[k]) for a in axes[i] for k in (0, 1))
        for a in axes[i]:
            a.set_ylim(-lim, lim)
    fig.text(0.5, -0.045, "Survey year (reference 2022; shaded: unwinding exposure)", ha="center", fontsize=7)
    fs.finalize(fig, HERE / "figures" / "fig_event")


def fig_subgroups():
    sub = pd.read_csv(EXT / "x3_subgroups.csv")
    outs = ["y_public", "y_uninsured", "y_gap", "y_preventive"]
    groups = ["All children", "Age 0-5", "Age 6-11", "Age 12-17", "Special health care needs",
              "No special health care needs"]
    labels = ["All children", "Age 0 to 5", "Age 6 to 11", "Age 12 to 17", "Special health care needs",
              "No special health care needs"]
    fig, axes = fs.subplots(1, 4, width="lncs", height=2.0, sharey=True)
    ypos = np.array([5.6, 4.2, 3.2, 2.2, 0.9, -0.1])
    for j, o in enumerate(outs):
        ax = axes[j]
        g = sub[sub["outcome"] == o].set_index("subgroup").loc[groups]
        ax.axvline(0, color=fs.PALETTE["neutral"], lw=0.7)
        cols = [fs.PALETTE["deep"]] + [fs.PALETTE["main"]] * 3 + [fs.PALETTE["teal"]] * 2
        for y, (_, r), c in zip(ypos, g.iterrows(), cols):
            ax.hlines(y, r["lo95"], r["hi95"], color=c, lw=1.0)
            ax.plot(r["b"], y, "D" if c == fs.PALETTE["deep"] else "o", ms=3.2, color=c)
        ax.set_title(OUT_NAMES[o].replace(" ", "\n", 1), fontsize=7.2)
        ax.tick_params(labelsize=7)
        if o in ("y_public", "y_preventive"):
            ax.text(0.5, -0.17, "design check fails", transform=ax.transAxes, ha="center", fontsize=6.6, color=fs.PALETTE["coral"])
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=4))
    fig.text(0.62, -0.075, "Difference, children under 200% against 400% or more of poverty (points)", ha="center", fontsize=7.2)
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels(labels, fontsize=6.8)
    axes[0].tick_params(axis="y", length=0)
    fs.finalize(fig, HERE / "figures" / "fig_subgroups")


def fig_robust():
    """Planned estimate against every planned variant in the same units (V1, in thirds, is left out)."""
    specs = [("Planned (A1)", "E3-A1-D1-s0"), ("Under 300% of poverty (V2)", "E5-V2-D1-s0"),
             ("Dose to Dec 2023 (V3)", "E5-V3-D1-s0"), ("Dose to Dec 2024 (V4)", "E5-V4-D1-s0"),
             ("Change since Feb 2020 (V5)", "E5-V5-D1-s0"), ("Without 2020, 2023 (V6)", "E5-V6-D1-s0"),
             ("With Arizona (V7)", "E5-V7-D1-s0"), ("Unweighted (V8)", "E5-V8-D1-s0"),
             ("Triple difference (A4)", "E4-A4-D1-s0"), ("Prior policy control (A6)", "E4-A6-D1-s0")]
    outs = ["y_public", "y_uninsured", "y_gap", "y_preventive", "y_unmet"]
    fig, axes = fs.subplots(1, 5, width="lncs", height=2.35, sharey=True)
    y = np.arange(len(specs))[::-1].astype(float)
    y[1:] -= 0.5  # gap under the planned estimate
    rows = []
    for j, o in enumerate(outs):
        ax = axes[j]
        n = o[2:]
        ax.axvline(0, color=fs.PALETTE["neutral"], lw=0.7)
        for yy, (label, run) in zip(y, specs):
            m = metrics(run)
            b, lo, hi = m[f"test/{n}_b"], m[f"test/{n}_lo95"], m[f"test/{n}_hi95"]
            rows.append({"outcome": o, "spec": label, "run": run, "b": b, "lo95": lo, "hi95": hi})
            col = fs.PALETTE["main"] if run.startswith("E3") else fs.PALETTE["slate"]
            ax.hlines(yy, lo, hi, color=col, lw=0.9)
            ax.plot(b, yy, "D" if run.startswith("E3") else "o", ms=3.0, color=col)
        ax.set_title(OUT_NAMES[o].replace(" ", "\n", 1), fontsize=7.2)
        ax.tick_params(labelsize=7)
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=3))
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([s[0] for s in specs], fontsize=6.6)
    axes[0].tick_params(axis="y", length=0)
    fig.text(0.62, -0.02, "Dose coefficient per 10-point larger enrollment decline", ha="center", fontsize=7.2)
    pd.DataFrame(rows).to_csv(HERE / "figures" / "fig_robust_data.csv", index=False)
    fs.finalize(fig, HERE / "figures" / "fig_robust")


def main():
    (HERE / "tables").mkdir(exist_ok=True)
    (HERE / "figures").mkdir(exist_ok=True)
    fs.apply_house_style(font_size=7.5)
    table1()
    table2()
    table3()
    fig_exposure()
    fig_event()
    fig_subgroups()
    fig_robust()
    x1 = pd.read_csv(EXT / "x1_first_stage.csv").set_index("outcome")
    NUM["x1"] = x1.to_dict(orient="index")
    NUM["ext_summary"] = json.loads((EXT / "ext_summary.json").read_text())
    (HERE / "numbers.json").write_text(json.dumps(NUM, indent=1, default=float), encoding="utf-8")
    print(json.dumps(NUM, indent=1, default=float)[:3000])


if __name__ == "__main__":
    main()
