"""Download and read the ICU in-hospital cardiac arrest dataset (Kailasam K, Zenodo, doi:10.5281/zenodo.20578205, CC BY 4.0)."""
import os, requests, pandas as pd
URL = "https://zenodo.org/records/20578205/files/IHCA-data.xlsx?download=1"


def load_ihca(data):
    os.makedirs(data, exist_ok=True); p = os.path.join(data, "zenodo_20578205_IHCA-data.xlsx")
    if not os.path.exists(p):
        r = requests.get(URL, timeout=120); r.raise_for_status(); open(p, "wb").write(r.content)
    return pd.read_excel(p, sheet_name=0)
