"""Apply the decision rules of claims.csv to the recorded runs, exactly as the plan words them.

The claims of this study are single regression coefficients with state-clustered intervals,
which the generic test script does not model (claims.csv: `not modelled`). This script reads only the
metrics.json files of the finished runs, applies each rule as written in claims.csv and in the
Analysis plan, and writes plan_rules.md, plan_rules.json and the result tables. It was written
and committed before the first run that reads a survey year after 2022 was looked at.

Usage: python plan_rules.py   (from anywhere; paths are relative to this file)
"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
OUTCOMES = {"public": "Public coverage", "preventive": "Preventive visit", "unmet": "Unmet need",
            "gap": "Insurance gap, past 12 months", "uninsured": "Uninsured now"}
SECONDARY = {"bills": "Problems paying medical bills", "sickplace": "Usual place for sick care",
             "er": "Any emergency room visit", "personal_doctor": "Personal doctor or nurse"}
REPORTED_R0 = -3.1  # doi:10.1542/peds.2025-072529, insurance gaps
TOL_R0 = 1.5


def run(run_id):
    """Metrics of the last finished attempt of a run, with the path they came from."""
    attempts = sorted((EXP / "runs" / run_id).glob("a*/metrics.json"),
                      key=lambda p: int(p.parent.name[1:]))
    if not attempts:
        raise SystemExit(f"no metrics for {run_id}")
    return json.loads(attempts[-1].read_text()), str(attempts[-1].relative_to(EXP)).replace("\\", "/")


def est(m, name, level="95"):
    return m[f"test/{name}_b"], m[f"test/{name}_lo{level}"], m[f"test/{name}_hi{level}"]


def fmt(b, lo, hi):
    return f"{b:.2f} ({lo:.2f} to {hi:.2f})"


def inside(lo, hi, margin=1.0):
    return lo > -margin and hi < margin


def main():
    a1, src_a1 = run("E3-A1-D1-s0")
    a2, _ = run("E3-A2-D1-s0")
    a3, src_a3 = run("E2-A3-D0-s0")
    a4, src_a4 = run("E4-A4-D1-s0")
    a5, src_a5 = run("E4b-A5-D2-s0")
    a6, src_a6 = run("E4-A6-D1-s0")
    verdicts, lines = {}, []

    def record(cid, verdict, status, text, source):
        verdicts[cid] = {"verdict": verdict, "status": status, "evidence": text, "source": source}
        lines.append(f"- **{cid}**: {verdict} ({status}). {text} Source: `{source}`.")

    # R0
    b, lo, hi = est(a3, "gap")
    diff = b - REPORTED_R0
    v = "supports" if abs(diff) <= TOL_R0 else ("inconclusive" if b * REPORTED_R0 > 0 else "counts against")
    record("R0", v, "reproduction", f"Measured {fmt(b, lo, hi)} against the reported {REPORTED_R0}; "
           f"difference {diff:.2f}, tolerance {TOL_R0}.", src_a3)

    # design check, per outcome
    design = {n: a1[f"test/{n}_design_p"] for n in OUTCOMES}

    # C0
    b, lo, hi = est(a1, "public")
    v = "supports" if (b <= -2.0 and hi < 0) else ("counts against" if lo > -1.0 else "inconclusive")
    record("C0", v, "premise, not confirmatory", f"Dose coefficient on public coverage {fmt(b, lo, hi)} "
           f"points per 10-point larger decline (95% interval); design check p = {design['public']:.3f}.", src_a1)

    # C1 and C2: confirmatory family, 97.5% intervals
    for cid, name, sign in [("C1", "preventive", -1), ("C2", "unmet", 1)]:
        b, lo, hi = est(a1, name, "975")
        if sign < 0:
            sup = b <= -1.0 and hi < 0
        else:
            sup = b >= 1.0 and lo > 0
        v = "supports" if sup else ("counts against" if inside(lo, hi) else "inconclusive")
        status = "confirmatory"
        extra = ""
        if design[name] < 0.05:
            status = "exploratory: design check rejected, A1 not credible for this outcome"
            tb, tlo, thi = est(a4, name)
            extra = f" Triple difference A4 (95% interval): {fmt(tb, tlo, thi)} (`{src_a4}`)."
        record(cid, v, status, f"Dose coefficient on {OUTCOMES[name].lower()} {fmt(b, lo, hi)} points per "
               f"10-point larger decline (97.5% interval); standard error {a1[f'test/{name}_se']:.2f}; "
               f"design check p = {design[name]:.3f} ({int(a1[f'test/{name}_design_q'])} restrictions).{extra}",
               src_a1)

    # C3
    parts, sup, ins = [], False, True
    for name in ["gap", "uninsured"]:
        b, lo, hi = est(a1, name)
        sup = sup or (b >= 1.0 and lo > 0)
        ins = ins and inside(lo, hi)
        parts.append(f"{OUTCOMES[name].lower()} {fmt(b, lo, hi)}, design check p = {design[name]:.3f}")
    v = "supports" if sup else ("counts against" if ins else "inconclusive")
    record("C3", v, "mechanism, not confirmatory", "Dose coefficients (95% intervals): " + "; ".join(parts) + ".",
           src_a1)

    # C4
    parts, ok, bad = [], True, False
    for name in ["preventive", "unmet"]:
        b, lo, hi = est(a5, name)
        ok = ok and inside(lo, hi)
        bad = bad or (abs(b) > 1.0 and (lo > 0 or hi < 0))
        parts.append(f"{OUTCOMES[name].lower()} {fmt(b, lo, hi)}")
    v = "supports" if ok else ("counts against" if bad else "inconclusive")
    record("C4", v, "equivalence, not confirmatory",
           "Placebo group (400% of poverty or more), dose coefficients (95% intervals): " + "; ".join(parts) + ".",
           src_a5)

    # C5: only for outcomes on which the A1 association was found (the claim that covers them is supported)
    covered = {"public": "C0", "preventive": "C1", "unmet": "C2", "gap": "C3", "uninsured": "C3"}
    parts, vs = [], []
    for name, cid in covered.items():
        if verdicts[cid]["verdict"] != "supports":
            continue
        b1, lo1, hi1 = est(a1, name)
        if cid == "C3" and not (b1 >= 1.0 and lo1 > 0):
            continue
        b6, lo6, hi6 = est(a6, name)
        ratio = b6 / b1
        vs.append("supports" if ratio >= 0.5 else ("counts against" if ratio < 0.25 else "inconclusive"))
        parts.append(f"{OUTCOMES[name].lower()}: A6 {fmt(b6, lo6, hi6)} against A1 {fmt(b1, lo1, hi1)}, ratio {ratio:.2f}")
    if not parts:
        record("C5", "moot", "mechanism", "No outcome showed the association under A1, so there is no "
               "association whose source could be separated; the A6 coefficients are in table T4.", src_a6)
    else:
        v = "supports" if all(x == "supports" for x in vs) else (
            "counts against" if any(x == "counts against" for x in vs) else "inconclusive")
        record("C5", v, "mechanism, not confirmatory", "; ".join(parts) + ".", src_a6)

    # tables
    def row(m, name, level="95"):
        return fmt(*est(m, name, level))

    t3 = ["| Outcome | Dose coefficient A1 (95% interval) | SE | Children | Design check p | Pre-post change A2 (95% interval) |",
          "|---|---|---|---|---|---|"]
    for n, label in {**OUTCOMES, **SECONDARY}.items():
        dp = f"{a1[f'test/{n}_design_p']:.3f}"
        t3.append(f"| {label} | {row(a1, n)} | {a1[f'test/{n}_se']:.2f} | {a1[f'n/{n}']:.0f} | {dp} | {row(a2, n)} |")
    t4 = ["| Outcome | A1 low-income | A5 placebo group | A4 triple difference | A6 with prior policy | Prior policy by post, in A6 |",
          "|---|---|---|---|---|---|"]
    for n, label in OUTCOMES.items():
        ce = f"{a6[f'test/{n}_ce_b']:.2f} (SE {a6[f'test/{n}_ce_se']:.2f})"
        t4.append(f"| {label} | {row(a1, n)} | {row(a5, n)} | {row(a4, n)} | {row(a6, n)} | {ce} |")
    names = {"V1": "Top against bottom third of states", "V2": "Under 300% of poverty", "V3": "Dose to December 2023",
             "V4": "Dose to December 2024", "V5": "Net change since February 2020", "V6": "Without 2020 and 2023",
             "V7": "With Arizona", "V8": "Unweighted"}
    t5 = ["| Variant | " + " | ".join(OUTCOMES.values()) + " |", "|---|" + "---|" * len(OUTCOMES),
          "| A1 as planned | " + " | ".join(row(a1, n) for n in OUTCOMES) + " |"]
    for vid, label in names.items():
        p = EXP / "runs" / f"E5-{vid}-D1-s0"
        if p.exists() and list(p.glob("a*/metrics.json")):
            m, _ = run(f"E5-{vid}-D1-s0")
            t5.append(f"| {vid} {label} | " + " | ".join(row(m, n) for n in OUTCOMES) + " |")
    t6 = []
    if list((EXP / "runs" / "E6-V9-D1-s0").glob("a*/metrics.json")):
        r, _ = run("E6-V9-D1-s0")
        t6 = ["| Outcome | A1 coefficient | Wild bootstrap p (median, largest over implicates) | Permutation p (median, largest) | Leave-one-state-out range |",
              "|---|---|---|---|---|"]
        for n, label in OUTCOMES.items():
            t6.append(f"| {label} | {a1[f'test/{n}_b']:.2f} | {r[f'test/{n}_wild_p']:.3f}, {r[f'test/{n}_wild_p_max']:.3f} | "
                      f"{r[f'test/{n}_perm_p']:.3f}, {r[f'test/{n}_perm_p_max']:.3f} | "
                      f"{r[f'test/{n}_loo_min']:.2f} to {r[f'test/{n}_loo_max']:.2f} |")
    ev = pd.read_csv(Path(EXP / src_a1).parent / "coefficients.csv")
    ev = ev[ev["term"].str.startswith("event_")].copy()
    ev["year"] = ev["term"].str[-4:].astype(int)
    ev.to_csv(HERE / "event_study.csv", index=False)
    piv = ev.assign(cell=[f"{b:.2f} ({s:.2f})" for b, s in zip(ev.b, ev.se)]).pivot(
        index="year", columns="outcome", values="cell")
    period = pd.read_csv(Path(EXP / src_a1).parent / "coefficients.csv")
    period = period[period["term"].str.startswith("dose_x_")]
    period.to_csv(HERE / "period_coefficients.csv", index=False)

    text = ["# Decision rules applied to the recorded runs", "",
            "Generated by `plan_rules.py` from the runs' metrics.json files; do not edit.",
            "Units: percentage points per 10-point larger decline in state child Medicaid and CHIP enrollment "
            "(March 2023 to June 2024), survey years 2024-2025 against 2021-2022, unless stated.", "",
            "## Verdicts", ""] + lines + [
            "", "## T3 Main coefficients (E3)", ""] + t3 + [
            "", "Design check: joint test that the dose by year coefficients are equal within 2016-2019 and that the "
            "2021 coefficient is zero.",
            "", "## T4 Placebo group, triple difference and prior-policy control (E4, E4b)", ""] + t4 + [
            "", "## T5 Sensitivity (E5), dose coefficients with 95% intervals", ""] + t5 + [
            "", "V1 shows the top-third against bottom-third coefficient, which is not in dose units.",
            "", "## T6 Resampling inference (E6)", ""] + (t6 or ["E6 not finished."]) + [
            "", "## Event study: dose by survey year coefficients, reference 2022 (standard error)", "",
            "| Year | " + " | ".join(piv.columns) + " |", "|---|" + "---|" * len(piv.columns)] + [
            f"| {y} | " + " | ".join(str(c) for c in r) + " |" for y, r in zip(piv.index, piv.to_numpy())] + [""]
    (HERE / "plan_rules.md").write_text("\n".join(text), encoding="utf-8")
    (HERE / "plan_rules.json").write_text(json.dumps(verdicts, indent=1), encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
