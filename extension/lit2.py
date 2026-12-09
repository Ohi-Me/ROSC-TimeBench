"""Second database: Europe PMC search with the PubMed concepts; lists records not already retrieved from PubMed."""
import requests, pandas as pd, time
Q = ('(TITLE_ABS:"return of spontaneous circulation" OR TITLE_ABS:"ROSC" OR TITLE_ABS:"termination of resuscitation" OR TITLE_ABS:"resuscitation outcome") '
     'AND (TITLE_ABS:predict* OR TITLE_ABS:prognos* OR TITLE_ABS:classif*) '
     'AND (TITLE_ABS:"machine learning" OR TITLE_ABS:"deep learning" OR TITLE_ABS:"neural network" OR TITLE_ABS:"artificial intelligence" '
     'OR TITLE_ABS:"real-time" OR TITLE_ABS:"real time" OR TITLE_ABS:"intra-arrest" OR TITLE_ABS:"during cardiopulmonary resuscitation" '
     'OR TITLE_ABS:"during CPR" OR TITLE_ABS:"end-tidal" OR TITLE_ABS:capnograph* OR TITLE_ABS:waveform OR TITLE_ABS:"time-adaptive" '
     'OR TITLE_ABS:"resuscitation duration" OR TITLE_ABS:"duration of resuscitation" OR TITLE_ABS:"duration of cardiopulmonary resuscitation" OR TITLE_ABS:"CPR duration") '
     'AND PUB_YEAR:[2010 TO 2026] AND LANG:"eng"')
U = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"; cur = "*"; recs = []
while True:
    j = requests.get(U, params=dict(query=Q, format="json", pageSize=1000, cursorMark=cur, resultType="core"), timeout=120).json()
    for r in j["resultList"]["result"]:
        recs.append(dict(source=r.get("source"), id=r.get("id"), pmid=r.get("pmid", ""), doi=r.get("doi", ""), year=r.get("pubYear"),
                         journal=r.get("journalInfo", {}).get("journal", {}).get("isoabbreviation", r.get("bookOrReportDetails", {}).get("publisher", "")),
                         title=r.get("title", ""), abstract=(r.get("abstractText") or "")[:3000]))
    if j.get("nextCursorMark") in (None, cur) or not j["resultList"]["result"]: break
    cur = j["nextCursorMark"]; time.sleep(0.5)
d = pd.DataFrame(recs); pm = set(pd.read_csv("review/pubmed_pmids.csv", dtype=str).pmid.astype(str))
d["in_pubmed_set"] = d.pmid.astype(str).isin(pm); new = d[~d.in_pubmed_set]
open("review/europepmc_search.txt", "w").write(Q + "\nretrieved %s count %d; not in PubMed set %d\n" % (time.strftime("%Y-%m-%d"), len(d), len(new)))
d.drop(columns="abstract").to_csv("review/europepmc_hits.csv", index=False)
with open("review/europepmc_new_records.txt", "w") as f:
    for r in new.itertuples(): f.write(f"### {r.source}:{r.id} | pmid {r.pmid} | {r.year} | {r.journal} | {r.title}\n{r.abstract}\n\n")
print("Europe PMC records", len(d), "| already in PubMed set", int(d.in_pubmed_set.sum()), "| new", len(new), "| new by source", new.source.value_counts().to_dict())
