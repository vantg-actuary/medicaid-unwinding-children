# What State Disenrollment Counts Miss: Children's Coverage and Care After the Medicaid Unwinding, 2016-2025

Code, analysis plan outputs and results for the paper

> D. Q. Nguyen, G. V. To, T.-M. Nguyen, K. Vu. *What State Disenrollment Counts Miss: Children's Coverage and Care After the Medicaid Unwinding, 2016-2025.* TAIMMA 2027 (Springer CCIS).

**[Read the paper (PDF)](paper/paper.pdf)**

The study links state child enrollment in Medicaid and CHIP (CMS) to coverage and care of low-income children in the National Survey of Children's Health (NSCH), 2016-2025, and compares income groups within states as an exploratory design.

## Contents

| Path | What it holds |
|---|---|
| `code/unwinding/build.py` | Builds the analytic table and the state dose table from the public files |
| `code/unwinding/estimate.py`, `robust.py`, `bound.py` | Planned models, robustness and bounds |
| `code/unwinding/extend*.py` | Exploratory analyses (income comparison, benchmarks, sensitivity checks) |
| `data/medicaid/dose.csv` | State enrollment by reference month and the dose variants |
| `data/*/raw/download_log.tsv` | URL, size and SHA-256 of every downloaded file |
| `research/experiments/unwinding-child-care/` | Arms and claims, run outputs (`runs/`) and every analysis output (`analysis/`, `analysis/ext*/`); `analysis/plan_rules.md` applies the pre-specified decision rules |
| `paper/` | The paper (`paper.pdf`), its LaTeX source, tables, figures and `make_paper_assets.py`, which builds them from the analysis files |
| `requirements.lock.txt` | Exact Python package versions |

## Data

NSCH topical public-use files (U.S. Census Bureau) and Medicaid and CHIP enrollment and renewal data (CMS, data.medicaid.gov) are public and de-identified. They are not redistributed here; the download logs give the URL and SHA-256 of each file.

## Reproducing

Python 3.13; `pip install -r requirements.lock.txt`. Put the downloaded files where `build.py` expects them (see its docstring), then

```
python code/unwinding/build.py
python code/unwinding/estimate.py --help
python research/experiments/unwinding-child-care/analysis/plan_rules.py
python code/unwinding/extend.py; python code/unwinding/extend2.py; python code/unwinding/extend3.py
python paper/make_paper_assets.py
```

## Ethics

Secondary analysis of public, de-identified data; no ethics review required.

## License

Code: MIT (see `LICENSE`). Paper text and figures: copyright of the authors and the publisher.
