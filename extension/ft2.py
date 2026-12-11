"""Full-text recheck of included survey studies (open-access full text via PMC / Europe PMC).
For each included study, flags text about the prediction time and design (landmark, time-dependent, each cycle,
measurements after ROSC excluded, time-adaptive, etc.) and about duration features, for manual re-coding.
Output: results/ft2_flags.csv (one row per study) and ft2_snippets.txt (matched sentences, kept locally, not released)."""
import requests, time, re, pandas as pd, xml.etree.ElementTree as ET
E = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"; EP = "https://www.ebi.ac.uk/europepmc/webservices/rest/"
d = pd.read_csv("review/review_extraction.csv", dtype=str).fillna("")
d = d[d.include == "yes"]
def get(u, p=None):
    for i in range(5):
        try:
            r = requests.get(u, params=p, timeout=60)
            if r.status_code == 404: return None
            r.raise_for_status(); return r
        except Exception: time.sleep(3 * (i + 1))
    return None
DESIGN = re.compile(r"landmark|time[- ]dependent|time[- ]varying|time[- ]adaptive|each (cycle|minute|time ?point|interval)|every (cycle|minute|2 ?min)|"
                    r"prediction (time|point|window|horizon)|risk[- ]set|still (under|in|receiving) (active )?(CPR|resuscitation)|remain(ed)? (in|under) (CPR|cardiac arrest|resuscitation)|"
                    r"(after|following) (ROSC|termination)[^.]{0,60}(excluded|removed)|(excluded|removed)[^.]{0,60}(after|following) (ROSC|termination)|"
                    r"before (ROSC|the occurrence of ROSC)|prior to ROSC|last (value|measurement|reading)|final (value|measurement)|maximum|minimum|average|mean (value|ETCO2|EtCO2|PETCO2)|"
                    r"sliding window|cross-validation by patient|time-to-event|Cox|survival analysis|duration", re.I)
TIMEBASE = re.compile(r"time[- ]only|elapsed time alone|duration alone|baseline model", re.I)
rows = []; out = open("ft2_snippets.txt", "w")
for _, s in d.iterrows():
    pm = s.pmid; pmc = ""
    if pm.startswith("PMC"): pmc = pm[3:]
    else:
        r = get(E + "elink.fcgi", dict(dbfrom="pubmed", db="pmc", id=pm, retmode="json", linkname="pubmed_pmc"))
        try:
            for ls in r.json()["linksets"]:
                for db in ls.get("linksetdbs", []): pmc = str(db["links"][0])
        except Exception: pass
    txt = ""; src = ""
    if pmc:
        x = get(EP + f"PMC{pmc}/fullTextXML")
        if x is not None:
            try: txt = " ".join(" ".join("".join(e.itertext()).split()) for e in ET.fromstring(x.content).iter() if e.tag in ("p", "td", "th", "caption", "title")); src = "europepmc"
            except ET.ParseError: pass
        if not txt:
            x = get(E + "efetch.fcgi", dict(db="pmc", id=pmc, retmode="xml"))
            if x is not None:
                try: txt = " ".join(" ".join("".join(e.itertext()).split()) for e in ET.fromstring(x.content).iter() if e.tag in ("p", "td", "th", "caption", "title")); src = "pmc"
                except ET.ParseError: pass
    sents = re.split(r"(?<=[.;])\s+", txt)
    hits = [x for x in sents if DESIGN.search(x) and len(x) < 600]
    tb = [x for x in sents if TIMEBASE.search(x) and len(x) < 600]
    kw = sorted({m.group(0).lower() for x in hits for m in DESIGN.finditer(x)})
    rows.append(dict(pmid=pm, pmc=pmc, fulltext=bool(txt), source=src, n_chars=len(txt), coded_risk=s.leak_risk,
                     europepmc_row="Europe PMC" in s.notes, landmark_flag=bool(re.search(r"landmark|time[- ]adaptive|risk[- ]set|still (under|in)", txt, re.I)),
                     post_rosc_excluded_flag=bool(re.search(r"(after|following) (ROSC|termination)[^.]{0,60}(excluded|removed)|(excluded|removed)[^.]{0,60}(after|following) (ROSC|termination)", txt, re.I)),
                     timebase_flag=bool(tb), keywords=";".join(kw)[:400]))
    out.write(f"\n######## {pm} PMC{pmc} coded={s.leak_risk} src={src} chars={len(txt)}\n")
    for x in hits[:40]: out.write("[D] " + x[:500] + "\n")
    for x in tb[:5]: out.write("[T] " + x[:500] + "\n")
    time.sleep(0.4)
out.close()
f = pd.DataFrame(rows); f.to_csv("results/ft2_flags.csv", index=False)
print(f.fulltext.sum(), "of", len(f), "with open full text"); print(f.groupby(["coded_risk", "fulltext"]).size().to_string())
print(f[f.landmark_flag | f.post_rosc_excluded_flag][["pmid", "coded_risk", "landmark_flag", "post_rosc_excluded_flag", "europepmc_row"]].to_string())
