"""Check every included review study against its PubMed / Europe PMC record:
 title and year exist, and whether each reported AUROC value appears in the abstract.
Also searches Crossref for the accepted Correspondence (final DOI, if already issued)."""
import re, time, requests, pandas as pd, xml.etree.ElementTree as ET
r = pd.read_csv("review/review_extraction.csv", dtype=str).fillna("")
inc = r[r.include == "yes"].copy()
E = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
pm = [p for p in inc.pmid if p.isdigit()]; rec = {}
for i in range(0, len(pm), 50):
    x = requests.get(E, params=dict(db="pubmed", id=",".join(pm[i:i + 50]), retmode="xml"), timeout=120).text
    for a in ET.fromstring(x).findall(".//PubmedArticle"):
        pid = a.findtext(".//PMID"); t = "".join(a.find(".//ArticleTitle").itertext()) if a.find(".//ArticleTitle") is not None else ""
        ab = " ".join("".join(e.itertext()) for e in a.findall(".//AbstractText"))
        yr = a.findtext(".//PubDate/Year") or a.findtext(".//ArticleDate/Year") or ""
        rec[pid] = dict(title=t, abstract=ab, year=yr)
    time.sleep(0.5)
for p in inc.pmid:
    if not p.isdigit():
        j = requests.get("https://www.ebi.ac.uk/europepmc/webservices/rest/search", params=dict(query=p, format="json", resultType="core"), timeout=60).json()
        h = j["resultList"]["result"][0] if j["resultList"]["result"] else {}
        rec[p] = dict(title=h.get("title", ""), abstract=h.get("abstractText", "") or "", year=h.get("pubYear", ""))
rows = []
for x in inc.itertuples():
    g = rec.get(x.pmid, {}); ab = g.get("abstract", "")
    nums = re.findall(r"0\.\d{2,3}", x.reported_auroc)
    found = [n for n in nums if n in ab or n.rstrip("0") in ab]
    rows.append(dict(pmid=x.pmid, found_record=bool(g), year_sheet=x.year, year_record=g.get("year", ""),
                     title=g.get("title", "")[:120], reported_auroc_sheet=x.reported_auroc,
                     auroc_values_in_abstract=";".join(found), auroc_values_not_in_abstract=";".join(n for n in nums if n not in found),
                     abstract_has_auc=bool(re.search(r"\bAUC|AUROC|area under|C-index|c-statistic", ab, re.I))))
out = pd.DataFrame(rows); out.to_csv("review/verify_review.csv", index=False)
print(out.drop(columns="title").to_string())
print("records found", out.found_record.sum(), "of", len(out), "| AUROC values not found in abstract:", (out.auroc_values_not_in_abstract != "").sum())
# Correspondence
q = "Elapsed time alone achieves event-level discrimination similar to a published ROSC prediction model"
j = requests.get("https://api.crossref.org/works", params={"query.bibliographic": q, "rows": 5, "filter": "from-pub-date:2026-11-01"}, timeout=60).json()
with open("review/verify_correspondence.txt", "w") as f:
    for it in j["message"]["items"]:
        f.write(f"{it.get('DOI')} | {(it.get('title') or [''])[0]} | {it.get('container-title')} | {it.get('published', {}).get('date-parts')}\n")
print(open("review/verify_correspondence.txt").read())
