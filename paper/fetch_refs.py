"""Fetch the BibTeX record of every reference from doi.org and write references.bib.

No field is typed by hand: keys are ours; titles keep the publisher's capitalisation (braced); Unicode
punctuation is converted to LaTeX. Usage: python fetch_refs.py
"""
import json
import re
import urllib.request
from pathlib import Path

DOIS = {
    "mcintyre2025unwinding": "10.1001/jamahealthforum.2025.3887",
    "lyu2025continuous": "10.1111/1475-6773.70034",
    "maccallum2025continuous": "10.1542/peds.2025-072529",
    "eliason2025continuous": "10.1001/jamahealthforum.2025.1376",
    "bensken2025unwinding": "10.1001/jamanetworkopen.2024.58155",
    "bensken2026care": "10.1016/j.acap.2026.103263",
    "chua2025medication": "10.1542/peds.2024-070380",
    "rome2026medication": "10.1001/jamahealthforum.2025.5890",
    "eliason2025chip": "10.1377/hlthaff.2024.01099",
    "eliason2025chipenroll": "10.1111/1475-6773.70078",
    "ding2024undercount": "10.1377/hlthaff.2023.01069",
    "ramos2026thresholds": "10.1377/hlthaff.2025.01634",
    "cameron2008bootstrap": "10.1162/rest.90.3.414",
    "roth2022pretest": "10.1257/aeri.20210236",
    "ghandour2018nsch": "10.1007/s10995-018-2526-x",
    "rubin1987multiple": "10.1002/9780470316696",
    "rambachan2023credible": "10.1093/restud/rdad018",
    "dasgupta2025ending": "10.1111/1475-6773.70021",
    "mcintyre2024access": "10.1001/jamahealthforum.2024.2193",
    "eliason2026development": "10.1016/j.acap.2026.103463",
    "callaway2024continuous": "10.48550/arXiv.2107.02637",
}
SUBS = {"’": "'", "‘": "'", "“": "``", "”": "''", "–": "--", "—": "--",
        " ": " ", " ": " ", "é": "{\\'e}", "á": "{\\'a}", "ö": "{\\\"o}",
        "ü": "{\\\"u}", "í": "{\\'i}", "ó": "{\\'o}", "ç": "{\\c c}", "ñ": "{\\~n}"}


def clean(s):
    for a, b in SUBS.items():
        s = s.replace(a, b)
    s = re.sub(r"\s+", " ", s)
    s = s.replace("&amp;", "\\&")
    s = re.sub(r"(?<!\\)&", r"\\&", s)
    return s


def fetch(doi):
    req = urllib.request.Request(f"https://doi.org/{doi}", headers={"Accept": "application/x-bibtex"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8")


def crossref(doi):
    """Crossref JSON record, or {} for DOIs Crossref does not hold (arXiv DOIs are DataCite)."""
    try:
        with urllib.request.urlopen(f"https://api.crossref.org/works/{doi}", timeout=60) as r:
            return json.loads(r.read().decode("utf-8"))["message"]
    except Exception:
        return {}


def set_field(b, name, value):
    if re.search(rf"\b{name}=\{{", b):
        return re.sub(rf"\b{name}=\{{[^}}]*\}}", f"{name}={{{value}}}", b)
    return re.sub(r"\}\s*$", f", {name}={{{value}}} }}", b)


def main():
    out = []
    for key, doi in DOIS.items():
        b = clean(fetch(doi).strip())
        b = re.sub(r"\s*=\s*\{", "={", b)  # DataCite records space out "field = {"
        b = re.sub(r"^@(\w+)\{\s*[^,]+,", lambda m: f"@{m.group(1)}{{{key},", b)
        if doi.lower().startswith("10.48550/arxiv."):
            # Documented correction: arXiv records come from DataCite with keywords and copyright fields that
            # splncs04 does not need; keep the arXiv identifier as the venue.
            b = re.sub(r",?\s*(keywords|copyright|publisher)=\{[^}]*\}", "", b)
            b = set_field(b, "howpublished", f"arXiv:{doi.split('arXiv.')[-1].split('ARXIV.')[-1]}")
        cr = crossref(doi)
        # Documented corrections from the Crossref JSON of the same DOI: the year of the printed issue when the
        # BibTeX gives the online-first year, and the article number when the BibTeX has none or a placeholder.
        issue = (cr.get("published-print") or cr.get("journal-issue", {}).get("published-print") or {}).get("date-parts")
        if issue and issue[0] and issue[0][0]:
            b = set_field(b, "year", str(issue[0][0])).replace("year={" + str(issue[0][0]) + "}", "year={" + str(issue[0][0]) + "}")
        if cr.get("article-number"):
            b = set_field(b, "pages", cr["article-number"])
        # Documented corrections: Crossref appends the Health Affairs teaser ("Article examines ...",
        # "Study examines ...") to the title, and leaves an HTML small-caps tag in one title.
        b = re.sub(r": (Article|Study) examines [^}]*\}", "}", b)
        b = re.sub(r"\(\s*<scp>(.*?)</scp>\s*\)", r"(\1)", b)
        b = re.sub(r"title=\{(.*?)\}, ", lambda m: f"title={{{{{m.group(1)}}}}}, ", b, count=1)
        b = re.sub(r",?\s*month=\w+(?=\s*[,}])", "", b)  # splncs04 prints no month; avoids undefined strings
        b = re.sub(r",?\s*url=\{[^}]*\}", "", b)  # the DOI is printed once, from the doi field
        b = re.sub(r",\s*(?=\w+=)", ",\n  ", b)
        out.append(b)
        print(key, "ok")
    Path(__file__).with_name("references.bib").write_text("\n\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
