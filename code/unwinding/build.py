"""Build the analytic table and the state dose table for the Medicaid unwinding study.

Inputs (checksums in the download logs next to them):
  data/nsch/dta/nsch_<year>e_topical.dta   NSCH topical public-use files, 2016-2025
  data/medicaid/raw/pi-dataset-*.csv       CMS monthly state enrollment (updated reports are used)
  data/medicaid/raw/continuous-eligibility.csv  CMS table of 12-month continuous eligibility (2018)

Outputs:
  data/nsch/analytic.parquet   one row per child: design variables, covariates, outcomes coded 0/100
  data/medicaid/dose.csv       one row per state: enrollment by reference month and the dose variants
  <report>                     build_report.json with row counts per year and missingness

Usage: python build.py [--report <path>]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
YEARS = range(2016, 2026)
ENROLL = "Medicaid and CHIP Child Enrollment"
TOTAL = "Total Medicaid and CHIP Enrollment"
# months the dose variants need (plan.md Setting and arms V3 to V5)
MONTHS = [202002, 202303, 202312, 202406, 202412]

FIPS = {
    1: "AL", 2: "AK", 4: "AZ", 5: "AR", 6: "CA", 8: "CO", 9: "CT", 10: "DE", 11: "DC", 12: "FL",
    13: "GA", 15: "HI", 16: "ID", 17: "IL", 18: "IN", 19: "IA", 20: "KS", 21: "KY", 22: "LA",
    23: "ME", 24: "MD", 25: "MA", 26: "MI", 27: "MN", 28: "MS", 29: "MO", 30: "MT", 31: "NE",
    32: "NV", 33: "NH", 34: "NJ", 35: "NM", 36: "NY", 37: "NC", 38: "ND", 39: "OH", 40: "OK",
    41: "OR", 42: "PA", 44: "RI", 45: "SC", 46: "SD", 47: "TN", 48: "TX", 49: "UT", 50: "VT",
    51: "VA", 53: "WA", 54: "WV", 55: "WI", 56: "WY",
}

KEEP = [
    "fipsst", "stratum", "hhid", "fwc", "sc_age_years", "sc_sex", "sc_race_r", "sc_hispanic_r",
    "sc_cshcn", "higrade_tvis", "fpl_i1", "fpl_i2", "fpl_i3", "fpl_i4", "fpl_i5", "fpl_i6",
    "s4q01", "k4q20r", "k4q27", "insgap", "currins", "instype", "k12q03", "k12q12", "k3q25",
    "k4q01", "hospitaler", "k4q04_r",
]


def yes_no(s, yes=(1,), no=(2,)):
    """0/100 indicator; anything outside yes and no (item non-response) is missing."""
    out = pd.Series(np.nan, index=s.index)
    out[s.isin(yes)] = 100.0
    out[s.isin(no)] = 0.0
    return out


def read_year(year):
    path = ROOT / "data" / "nsch" / "dta" / f"nsch_{year}e_topical.dta"
    reader = pd.read_stata(path, iterator=True, convert_categoricals=False)
    names = {c.lower(): c for c in reader.variable_labels()}
    missing = [k for k in KEEP if k not in names]
    if missing:
        raise SystemExit(f"{year}: variables not in file: {missing}")
    df = pd.read_stata(path, convert_categoricals=False, columns=[names[k] for k in KEEP])
    df.columns = [c.lower() for c in df.columns]
    df["year"] = year
    return df


def nsch():
    df = pd.concat([read_year(y) for y in YEARS], ignore_index=True)
    df["fipsst"] = pd.to_numeric(df["fipsst"]).astype(int)
    df["state"] = df["fipsst"].map(FIPS)
    if df["state"].isna().any():
        raise SystemExit("unmapped state FIPS codes: %s" % sorted(df.loc[df.state.isna(), "fipsst"].unique()))

    out = df[["year", "state", "fipsst", "stratum", "hhid", "fwc"] + [f"fpl_i{i}" for i in range(1, 7)]].copy()
    # stored as text in some years and as numbers in others
    out["stratum"] = out["stratum"].astype(str).str.strip()
    out["hhid"] = out["hhid"].astype(str).str.strip()
    out["age"] = df["sc_age_years"]
    out["female"] = (df["sc_sex"] == 2).astype(float).where(df["sc_sex"].isin([1, 2]))
    race = pd.Series("other", index=df.index)
    race[df["sc_race_r"] == 1] = "white"
    race[df["sc_race_r"] == 2] = "black"
    race[df["sc_race_r"] == 4] = "asian"
    race[df["sc_hispanic_r"] == 1] = "hispanic"
    race[df["sc_race_r"].isna() | df["sc_hispanic_r"].isna()] = "missing"
    out["race"] = race
    out["educ"] = df["higrade_tvis"].where(df["higrade_tvis"].isin([1, 2, 3, 4]), 9).astype(int)
    out["cshcn"] = (df["sc_cshcn"] == 1).astype(float).where(df["sc_cshcn"].isin([1, 2]))

    # outcomes, 0 or 100 (plan.md Setting)
    prev = pd.Series(np.nan, index=df.index)
    prev[(df["s4q01"] == 1) & df["k4q20r"].isin([2, 3])] = 100.0
    prev[(df["s4q01"] == 2) | ((df["s4q01"] == 1) & (df["k4q20r"] == 1))] = 0.0
    out["y_preventive"] = prev
    out["y_unmet"] = yes_no(df["k4q27"])
    out["y_gap"] = yes_no(df["insgap"], yes=(2, 3), no=(1,))
    out["y_uninsured"] = yes_no(df["currins"], yes=(2,), no=(1,))
    out["y_public"] = yes_no(df["instype"], yes=(1, 3), no=(2, 4, 5))
    out["y_bills"] = yes_no(df["k3q25"])
    out["y_sickplace"] = yes_no(df["k4q01"])
    out["y_er"] = yes_no(df["hospitaler"], yes=(2, 3, 4), no=(1,))
    out["y_personal_doctor"] = yes_no(df["k4q04_r"], yes=(1, 2), no=(3,))
    # for the reproduction arm A3: public only against private only with employer-sponsored coverage
    out["ins_public_only"] = (df["instype"] == 1).astype(float)
    out["ins_employer_private"] = ((df["instype"] == 2) & (df["k12q03"] == 1)).astype(float)
    return out


def dose():
    files = sorted((ROOT / "data" / "medicaid" / "raw").glob("pi-dataset-*.csv"))
    if len(files) != 1:
        raise SystemExit(f"expected one CMS enrollment file, found {len(files)}")
    d = pd.read_csv(files[0], low_memory=False)
    d = d[d["Preliminary or Updated"] == "U"]
    rows = {}
    for col, tag in [(ENROLL, "child"), (TOTAL, "total")]:
        p = d.pivot(index="State Abbreviation", columns="Reporting Period", values=col)[MONTHS]
        p = p.where(p > 0)  # a reported 0 is a missing report
        rows.update({f"{tag}_{m}": p[m] for m in MONTHS})
    t = pd.DataFrame(rows)
    t.index.name = "state"

    def decline(tag, start, end):
        # 10-point units of enrollment decline: positive means a larger fall
        return -(t[f"{tag}_{end}"] / t[f"{tag}_{start}"] - 1) * 10

    t["dose"] = decline("child", 202303, 202406)
    t["dose_end202312"] = decline("child", 202303, 202312)
    t["dose_end202412"] = decline("child", 202303, 202412)
    t["dose_start202002"] = decline("child", 202002, 202406)
    # substitute for states without child enrollment (Arizona): total enrollment, variant V7 only
    t["dose_total"] = decline("total", 202303, 202406)
    t["dose_with_az"] = t["dose"].fillna(t["dose_total"])

    pol = pd.read_csv(ROOT / "data" / "medicaid" / "raw" / "continuous-eligibility.csv")
    name_to_abbr = d.drop_duplicates("State Name").set_index("State Name")["State Abbreviation"]
    pol["state"] = pol["State"].map(name_to_abbr)
    if pol["state"].isna().any():
        raise SystemExit("unmapped state names in the policy table: %s" % list(pol.loc[pol.state.isna(), "State"]))
    both = pol[(pol["CHIP"] == True) & (pol["Medicaid"] == True)]["state"]  # noqa: E712
    t["prior_ce"] = t.index.isin(both).astype(int)
    return t.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    table = nsch()
    doses = dose()
    table.to_parquet(ROOT / "data" / "nsch" / "analytic.parquet", index=False)
    doses.to_csv(ROOT / "data" / "medicaid" / "dose.csv", index=False)

    ycols = [c for c in table.columns if c.startswith("y_")]
    report = {
        "rows": int(len(table)),
        "rows_by_year": {int(k): int(v) for k, v in table.groupby("year").size().items()},
        "states": int(table["state"].nunique()),
        "weight_missing_or_nonpositive": int((~(table["fwc"] > 0)).sum()),
        "fpl_missing": {f"fpl_i{i}": int(table[f"fpl_i{i}"].isna().sum()) for i in range(1, 7)},
        "covariate_missing": {c: int(table[c].isna().sum()) for c in ["age", "female", "cshcn"]},
        "race_missing": int((table["race"] == "missing").sum()),
        "educ_missing": int((table["educ"] == 9).sum()),
        # item non-response only: no outcome level is reported here
        "outcome_missing_share_by_year": {
            c: {int(y): round(float(v), 4) for y, v in table[c].isna().groupby(table["year"]).mean().items()}
            for c in ycols
        },
        "dose_states": int(doses["dose"].notna().sum()),
        "dose_missing_states": sorted(doses.loc[doses["dose"].isna(), "state"]),
        "dose_min": round(float(doses["dose"].min()), 3),
        "dose_max": round(float(doses["dose"].max()), 3),
        "prior_ce_states": int(doses["prior_ce"].sum()),
    }
    text = json.dumps(report, indent=1)
    if args.report:
        Path(args.report).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
