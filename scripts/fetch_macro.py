"""
Quantitative series Q_n and the forecasting target for Stage 3 (spec §4.3, §5.4).

Every series comes from the publisher's own open endpoint (no API key). FRED was the first
choice; it refuses scripted downloads (HTTP 403), so the primary publishers are used instead.
Sources, units and timing are listed in docs/DATA_SOURCES.md §4.

  usdmyr  BNM KL USD/MYR Reference Rate, daily (MYR per USD)  api.bnm.gov.my/public/kl-usd-reference-rate
  opr     BNM Overnight Policy Rate decisions (%)            api.bnm.gov.my/public/opr/year/{y}
  cpi     DOSM headline CPI index, overall (2010 = 100)      api.data.gov.my/data-catalogue?id=cpi_headline
  effr    NY Fed effective fed funds rate + FOMC target range (%)  markets.newyorkfed.org/api/rates/unsecured/effr
  brent   EIA Europe Brent spot price FOB, daily (USD/bbl)   www.eia.gov/dnav/pet/hist_xls/RBRTEd.xls

`fetch` saves each response verbatim under data/macro/raw/ and records URL, retrieval time
(UTC), size and sha256 in data/macro/raw/manifest.json. `build` reads only those raw files, so
the monthly table can be rebuilt offline and checked against the manifest.

Monthly table data/macro/q_monthly.csv, one row per month 2020-01..2025-12. Every value for
month n is known before month n+1 starts (spec §4.3 item 3):
  Q_usdmyr_end, Q_usdmyr_avg   last / mean daily reference rate in month n
  Q_opr                        OPR in force on the last day of month n
  Q_fed_target_mid             midpoint of the FOMC target range on the last business day of n
  Q_effr_avg                   mean EFFR over the business days of n (the last day's value is
                               published the next morning, so this one is known on day 1 of n+1)
  Q_rate_diff                  Q_opr - Q_fed_target_mid
  Q_brent_end, Q_brent_avg     last / mean daily Brent price in month n
  Q_cpi_my_yoy                 Malaysian CPI inflation, % year on year, of month n-1 (DOSM
                               publishes month m about 3-4 weeks after it ends, so month n's own
                               CPI is not known at the end of n); cpi_ref_month names it
Targets (month n+1, from the same reference-rate series):
  target_usdmyr_end_next, target_usdmyr_avg_next, target_logret_next = ln(end_{n+1} / end_n),
  target_direction_next = 1 if end_{n+1} < end_n (ringgit up, spec §5.4) else 0.

Usage: python3 scripts/fetch_macro.py fetch      # download raw files (about 80 requests)
       python3 scripts/fetch_macro.py build      # rebuild q_monthly.csv from data/macro/raw/
"""
import argparse
import datetime as dt
import hashlib
import io
import json
import os
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(REPO, "data/macro/raw")
OUT = os.path.join(REPO, "data/macro/q_monthly.csv")
MONTHS = pd.period_range("2020-01", "2025-12", freq="M")
FX_MONTHS = pd.period_range("2020-01", "2026-01", freq="M")  # 2026-01 = target of 2025-12
BNM_ACCEPT = "application/vnd.BNM.API.v1+json"
UA = "molefx-research-data-fetch/1.0 (python urllib)"

SOURCES = {
    "usdmyr": {"publisher": "Bank Negara Malaysia", "series": "KL USD/MYR Reference Rate (daily, MYR per USD)",
               "page": "https://www.bnm.gov.my/kl-usd-reference-rate",
               "api_docs": "https://apikijangportal.bnm.gov.my/"},
    "opr": {"publisher": "Bank Negara Malaysia", "series": "Overnight Policy Rate decisions (%)",
            "page": "https://www.bnm.gov.my/monetary-stability/opr-decisions",
            "api_docs": "https://apikijangportal.bnm.gov.my/"},
    "cpi": {"publisher": "Department of Statistics Malaysia (DOSM), via data.gov.my",
            "series": "Headline CPI index, division 'overall' (2010 = 100), monthly",
            "page": "https://data.gov.my/data-catalogue/cpi_headline",
            "api_docs": "https://developer.data.gov.my/"},
    "effr": {"publisher": "Federal Reserve Bank of New York",
             "series": "Effective Federal Funds Rate (daily, %) with FOMC target range",
             "page": "https://www.newyorkfed.org/markets/reference-rates/effr",
             "api_docs": "https://markets.newyorkfed.org/static/docs/markets-api.html"},
    "brent": {"publisher": "U.S. Energy Information Administration (EIA)",
              "series": "Europe Brent Spot Price FOB (daily, USD per barrel), source key RBRTE",
              "page": "https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?n=PET&s=RBRTE&f=D",
              "api_docs": "https://www.eia.gov/dnav/pet/hist_xls/RBRTEd.xls"},
}


def get(url, accept=None):
    req = urllib.request.Request(url, headers={"User-Agent": UA, **({"Accept": accept} if accept else {})})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:  # network hiccup: retry with backoff
            if attempt == 3:
                raise SystemExit(f"download failed: {url}: {e}")
            time.sleep(2 * (attempt + 1))


def save(manifest, key, name, url, body):
    path = os.path.join(RAW, name)
    with open(path, "wb") as f:
        f.write(body)
    manifest["files"][name] = {"source": key, "url": url, "bytes": len(body),
                               "sha256": hashlib.sha256(body).hexdigest(),
                               "retrieved_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}


def cmd_fetch(_args):
    os.makedirs(RAW, exist_ok=True)
    manifest = {"sources": SOURCES, "files": {}}
    for p in FX_MONTHS:
        url = f"https://api.bnm.gov.my/public/kl-usd-reference-rate/year/{p.year}/month/{p.month}"
        save(manifest, "usdmyr", f"bnm_kl_usd_ref_{p}.json", url, get(url, BNM_ACCEPT))
        time.sleep(0.4)
    for y in range(2018, 2027):
        url = f"https://api.bnm.gov.my/public/opr/year/{y}"
        save(manifest, "opr", f"bnm_opr_{y}.json", url, get(url, BNM_ACCEPT))
        time.sleep(0.4)
    url = "https://api.data.gov.my/data-catalogue?id=cpi_headline&filter=overall@division"
    save(manifest, "cpi", "dosm_cpi_headline_overall.json", url, get(url))
    url = ("https://markets.newyorkfed.org/api/rates/unsecured/effr/search.json"
           "?startDate=2019-12-01&endDate=2026-01-31")
    save(manifest, "effr", "nyfed_effr_2019-12_2026-01.json", url, get(url))
    url = "https://www.eia.gov/dnav/pet/hist_xls/RBRTEd.xls"
    save(manifest, "brent", "eia_brent_RBRTEd.xls", url, get(url))
    with open(os.path.join(RAW, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"saved {len(manifest['files'])} raw files to {RAW}")


def read_raw(name, manifest):
    path = os.path.join(RAW, name)
    body = open(path, "rb").read()
    want = manifest["files"][name]["sha256"]
    assert hashlib.sha256(body).hexdigest() == want, f"{name}: sha256 differs from manifest"
    return body


def load_series(manifest):
    files = manifest["files"]
    fx = []
    for name in sorted(n for n in files if n.startswith("bnm_kl_usd_ref_")):
        fx += json.loads(read_raw(name, manifest))["data"]
    fx = pd.DataFrame(fx).assign(date=lambda d: pd.to_datetime(d["date"])).sort_values("date")
    fx = fx.drop_duplicates("date").set_index("date")["rate"].astype(float)

    opr = []
    for name in sorted(n for n in files if n.startswith("bnm_opr_")):
        d = json.loads(read_raw(name, manifest))["data"]
        opr += d if isinstance(d, list) else [d]
    opr = pd.DataFrame(opr).assign(date=lambda d: pd.to_datetime(d["date"])).sort_values("date")
    opr = opr.drop_duplicates("date").set_index("date")["new_opr_level"].astype(float)

    cpi = pd.DataFrame(json.loads(read_raw("dosm_cpi_headline_overall.json", manifest)))
    cpi = cpi[cpi["division"] == "overall"]
    cpi = cpi.assign(m=pd.to_datetime(cpi["date"]).dt.to_period("M")).set_index("m")["index"].astype(float)
    assert cpi.index.is_unique

    effr = pd.DataFrame(json.loads(read_raw("nyfed_effr_2019-12_2026-01.json", manifest))["refRates"])
    effr = effr.assign(date=pd.to_datetime(effr["effectiveDate"])).sort_values("date").set_index("date")
    effr = effr[["percentRate", "targetRateFrom", "targetRateTo"]].astype(float)

    xls = pd.read_excel(io.BytesIO(read_raw("eia_brent_RBRTEd.xls", manifest)), sheet_name="Data 1", header=2)
    xls.columns = ["date", "brent"]
    brent = xls.dropna().assign(date=lambda d: pd.to_datetime(d["date"])).set_index("date")["brent"].astype(float)
    return fx, opr, cpi, effr, brent


def cmd_build(_args):
    manifest = json.load(open(os.path.join(RAW, "manifest.json")))
    fx, opr, cpi, effr, brent = load_series(manifest)
    m = lambda s: s.index.to_period("M")  # noqa: E731

    q = pd.DataFrame(index=FX_MONTHS)
    q["Q_usdmyr_end"] = fx.groupby(m(fx)).last()
    q["Q_usdmyr_avg"] = fx.groupby(m(fx)).mean()
    q["usdmyr_days"] = fx.groupby(m(fx)).size()
    # OPR in force on the last calendar day of each month: last decision dated on or before it.
    ends = FX_MONTHS.to_timestamp(how="end").normalize()
    q["Q_opr"] = [opr[opr.index <= e].iloc[-1] for e in ends]
    q["Q_fed_target_mid"] = ((effr.targetRateFrom + effr.targetRateTo) / 2).groupby(m(effr)).last()
    q["Q_effr_avg"] = effr.percentRate.groupby(m(effr)).mean()
    q["Q_rate_diff"] = q.Q_opr - q.Q_fed_target_mid
    q["Q_brent_end"] = brent.groupby(m(brent)).last()
    q["Q_brent_avg"] = brent.groupby(m(brent)).mean()
    yoy = (cpi / cpi.shift(12, freq="M") - 1) * 100
    q["cpi_ref_month"] = (q.index - 1).astype(str)
    q["Q_cpi_my_yoy"] = [yoy.get(p - 1, np.nan) for p in q.index]

    q["target_usdmyr_end_next"] = q.Q_usdmyr_end.shift(-1)
    q["target_usdmyr_avg_next"] = q.Q_usdmyr_avg.shift(-1)
    q["target_logret_next"] = np.log(q.target_usdmyr_end_next / q.Q_usdmyr_end)
    q["target_direction_next"] = (q.target_usdmyr_end_next < q.Q_usdmyr_end).astype(int)
    q = q.loc[MONTHS].copy()
    q.index = q.index.astype(str)
    q.index.name = "year_month"
    q.insert(0, "period", np.where(q.index <= "2023-12", "train", "test"))
    need = [c for c in q.columns if c not in ("period", "cpi_ref_month")]
    missing = q[need].isna().sum()
    assert missing.sum() == 0, f"missing values:\n{missing[missing > 0]}"
    assert (q.usdmyr_days >= 15).all(), "a month has fewer than 15 reference-rate days"
    q.round(6).to_csv(OUT)
    print(f"wrote {OUT}: {len(q)} months, {q.columns.size} columns")
    print(q.describe().T[["mean", "std", "min", "max"]].round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch")
    sub.add_parser("build")
    args = ap.parse_args()
    {"fetch": cmd_fetch, "build": cmd_build}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
