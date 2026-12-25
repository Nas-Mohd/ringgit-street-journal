#!/usr/bin/env python3
"""
MoLE FX news monitor: keep the headline feed and the monthly topic scores up to date from
2026-01 on, and write a static page that shows them next to the 2020-25 history.

It describes the news. It makes no exchange-rate forecast (Stage 3: no model beat the random walk).
Nothing here writes to the locked Stage-1 master, the splits, Stage 2 or Stage 3. Everything goes
to data/monitor/ (gitignored). Decision: PROJECT_STATE decision log, 2026-12-23.

Same method as 2020-25, so the months are comparable:
  fetch  scripts/gdelt_bigquery_scraper.py per calendar month: same rules, same cap of 300 per
         topic per month. The current month is re-queried from day 1 every time, because the cap
         is monthly: adding up daily pulls would give a different sample.
         A month is final once it has been queried at least GRACE_DAYS after it ended.
  fx     BNM KL USD/MYR reference rate for 2026 (2020-25 comes from data/macro/raw/).
  label  scripts/dedup.py on all monitor months together (85% / 48 h), then arm R_s0, the shipped
         model, "balanced" rule, as for 2024-25 (D15). Labels are cached by id and text.
         sure_<topic> is the calibrated probability (own prior and temperature, spec §4.5 item 7)
         of the label given, the same number as in classifier_labels.csv. It is how likely the
         label is to be right, not how strong the news is. The page draws it; the scores ignore it.
  build  S = (POS - NEG) / (POS + NEU + NEG) per topic and month (spec §4.2) and the page.

Usage:
  python3 scripts/monitor.py update --project GCP_PROJECT   # everything; run this daily
  python3 scripts/monitor.py fetch --project ...  | fx | label | build
  python3 scripts/monitor.py check                           # local relabelling vs the Kaggle labels
  python3 scripts/monitor.py export                          # folder for the online copy (below)

Online copy (2026-12-25): `export` writes data/monitor/online/, a folder that can live in its own
GitHub repository and refresh itself daily (scripts/monitor_online/refresh.yml). It holds these
scripts, the 2026 headlines and labels, and history/: the 2020-25 months as the page shows them.
There, `build` reads history/ instead of the study files. The model comes from Hugging Face.
Output page: data/monitor/site/index.html (opens by double-click; no server needed).
"""
import argparse
import calendar
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fetch_macro import BNM_ACCEPT, RAW as MACRO_RAW, get  # noqa: E402
from m2_common import ASPECT_NAMES, REPO, SLUGS, load_split  # noqa: E402

START = "2026-01"          # first month after the locked master
GRACE_DAYS = 2             # GDELT rows for the last evening of a month can arrive late
MAX_TB = 0.02              # per monthly query; a full month scans about 0.005 TiB
THIN = 30                  # fewer relevant headlines than this: score is flagged (Stage 2 rule)
OUT = os.path.join(REPO, "data/monitor")
RAW = os.path.join(OUT, "raw")
SITE = os.path.join(OUT, "site")
STATE = os.path.join(OUT, "state.json")
DEDUP = os.path.join(OUT, "headlines_dedup.csv")
LABELS = os.path.join(OUT, "labels.csv")
FX = os.path.join(OUT, "fx_daily.csv")
LOCAL_MODEL = os.path.join(REPO, "data/m2/runs/kaggle_s1/runs/R_s0/package")
MODEL = os.environ.get("MOLEFX_MODEL") or (LOCAL_MODEL if os.path.isdir(LOCAL_MODEL) else "dummfak/molefx-heads")
HISTORY = os.path.join(REPO, "history")          # only in the online copy
ONLINE = os.path.join(OUT, "online")
ONLINE_SRC = os.path.join(REPO, "scripts/monitor_online")
PAGE = os.path.join(REPO, "scripts/monitor_page.html")
MASTER = os.path.join(REPO, "data/deduped/gdelt_master_2020_2025_dedup.csv")
HIST_LABELS = os.path.join(REPO, "data/m2/labels/classifier_labels.csv")
STAGE2 = os.path.join(REPO, "data/stage2/stage2_monthly.csv")
PRED = [f"pred_{s}" for s in SLUGS]
SURE = [f"sure_{s}" for s in SLUGS]


def now():
    return dt.datetime.now(dt.timezone.utc)


def load_state():
    return json.load(open(STATE)) if os.path.exists(STATE) else {"months": {}}


def save_state(st):
    tmp = STATE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f, indent=1)
    os.replace(tmp, STATE)


def months_to_date():
    return [str(p) for p in pd.period_range(START, now().strftime("%Y-%m"), freq="M")]


def month_end(m):
    y, k = map(int, m.split("-"))
    return dt.date(y, k, calendar.monthrange(y, k)[1])


# ------------------------------------------------------------------------------------- fetch

def cmd_fetch(args):
    """Query every month that is not final. A failed query leaves the previous file in place."""
    if not args.project:
        sys.exit("fetch needs --project (Google Cloud project used for the BigQuery quota)")
    os.makedirs(RAW, exist_ok=True)
    st = load_state()
    for m in months_to_date():
        if st["months"].get(m, {}).get("final"):
            continue
        end = min(month_end(m), now().date())
        tmp = os.path.join(RAW, f".tmp_{m}.csv")
        r = subprocess.run([sys.executable, os.path.join(REPO, "scripts/gdelt_bigquery_scraper.py"),
                            "--project", args.project, "--start", f"{m}-01", "--end", str(end),
                            "--output", tmp, "--max-tb", str(MAX_TB), "--yes"],
                           capture_output=True, text=True)
        if r.returncode:
            sys.exit(f"{m}: query failed, nothing replaced\n{r.stdout[-500:]}\n{r.stderr[-1500:]}")
        d = pd.read_csv(tmp, dtype=str)
        if d.empty and m == now().strftime("%Y-%m"):
            print(f"{m}: no headlines yet")  # first hours of a new month
            continue
        if d.empty or not (d.published_at.str[:7] == m).all():
            sys.exit(f"{m}: query returned no rows, or rows from another month; nothing replaced")
        os.replace(tmp, os.path.join(RAW, f"{m}.csv"))
        os.replace(tmp.replace(".csv", "_raw_counts.csv"), os.path.join(RAW, f"{m}_raw_counts.csv"))
        final = now().date() >= month_end(m) + dt.timedelta(days=GRACE_DAYS)
        scan = next((x for x in r.stdout.splitlines() if x.startswith("Estimated scan")), "")
        st["months"][m] = {"queried_at_utc": now().isoformat(timespec="seconds"), "to": str(end),
                           "rows": len(d), "last_headline_utc": d.published_at.max(), "final": final,
                           "scan": scan.replace("Estimated scan: ", ""),
                           "sha256": hashlib.sha256(open(os.path.join(RAW, f"{m}.csv"), "rb").read()).hexdigest()}
        save_state(st)
        print(f"{m}: {len(d):,} rows to {d.published_at.max()} UTC{' (final)' if final else ''}  {scan}", flush=True)


# ------------------------------------------------------------------------------------- exchange rate

def cmd_fx(_args):
    """Daily reference rate from START to today. Months already complete are not fetched again."""
    old = pd.read_csv(FX, dtype={"date": str}) if os.path.exists(FX) else pd.DataFrame(columns=["date", "rate"])
    have = set(old.date.str[:7])
    this = now().strftime("%Y-%m")
    last = max(have) if have else ""
    rows = [old]
    for m in months_to_date():
        if m in have and m < last and m != this:
            continue
        y, k = map(int, m.split("-"))
        try:
            body = json.loads(get(f"https://api.bnm.gov.my/public/kl-usd-reference-rate/year/{y}/month/{k}", BNM_ACCEPT))
        except SystemExit as e:
            if m != this:
                raise
            print(f"fx: no rate for {m} yet ({e})")  # before the first business day of a month
            continue
        d = pd.DataFrame(body["data"])
        if len(d):
            rows.append(d[["date", "rate"]])
        time.sleep(0.4)
    fx = pd.concat(rows, ignore_index=True)
    fx["rate"] = fx.rate.astype(float)
    fx = fx.drop_duplicates("date", keep="last").sort_values("date")
    assert fx.rate.between(2, 7).all(), "reference rate outside 2-7 MYR per USD: check the source"
    fx.to_csv(FX, index=False)
    print(f"fx: {len(fx)} days, last {fx.date.iloc[-1]} = {fx.rate.iloc[-1]}")


# ------------------------------------------------------------------------------------- labels

def load_model():
    import torch
    sys.path.insert(0, os.path.join(REPO, "app"))
    from molefx import MoleFX
    dev = os.environ.get("MOLEFX_DEVICE") or (
        "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    m = MoleFX.load(MODEL, device=dev)
    assert [a["slug"] for a in m.aspects] == SLUGS and m.cfg["decision_rule"] == "balanced"
    return m, dev


def label_texts(model, texts):
    """-> labels (n, 7) by the balanced rule, and the calibrated probability of each label (n, 7)."""
    z = model.logits(texts, batch_size=128)
    lab = z.argmax(-1)
    prior = np.array([a["prior"] for a in model.aspects])
    temp = np.array([a["temperature"] for a in model.aspects])
    z = (z + np.log(np.clip(prior, 1e-12, None))[None]) / temp[None, :, None]
    e = np.exp(z - z.max(-1, keepdims=True))
    return lab, np.take_along_axis(e / e.sum(-1, keepdims=True), lab[..., None], -1)[..., 0]


def cmd_label(_args):
    # The current month may have no headlines yet; every earlier month must be there.
    this = now().strftime("%Y-%m")
    files = [f for m in months_to_date() if os.path.exists(f := os.path.join(RAW, f"{m}.csv")) or m != this]
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        sys.exit(f"run fetch first; missing {missing}")
    allraw = os.path.join(OUT, "raw_all.csv")
    pd.concat([pd.read_csv(f, dtype=str) for f in files], ignore_index=True).to_csv(allraw, index=False)
    subprocess.run([sys.executable, os.path.join(REPO, "scripts/dedup.py"), "--input", allraw,
                    "--output", DEDUP], check=True, stdout=subprocess.DEVNULL)
    d = pd.read_csv(DEDUP, dtype=str)
    # One row per headline, as in scripts/make_splits.py (an article can match several topics).
    h = d.groupby("id", sort=False).agg(published_at=("published_at", "first"), headline=("headline_text", "first"),
                                        source_name=("source_name", "first"), url=("url", "first")).reset_index()
    old = pd.read_csv(LABELS, dtype={"id": str}) if os.path.exists(LABELS) else pd.DataFrame()
    if set(PRED + SURE) <= set(old.columns):
        old = old[["id", "headline"] + PRED + SURE]
        h = h.merge(old, on=["id", "headline"], how="left", validate="one_to_one")
    else:
        h = h.reindex(columns=list(h.columns) + PRED + SURE)
    todo = h[PRED[0]].isna().to_numpy()
    if todo.any():
        model, dev = load_model()
        t0 = time.time()
        lab, sure = label_texts(model, h.headline[todo].tolist())
        h.loc[todo, PRED] = lab
        h.loc[todo, SURE] = sure.round(5)
        print(f"labelled {todo.sum():,} new headlines on {dev} in {time.time() - t0:.0f} s")
    h[PRED] = h[PRED].astype(int)
    assert h.id.is_unique and h[PRED].isin([0, 1, 2, 3]).all().all() and h[SURE].notna().all().all()
    h.sort_values(["published_at", "id"]).to_csv(LABELS, index=False)
    print(f"labels: {len(h):,} headlines, {len(d):,} rows after dedup")


def cmd_check(args):
    """Relabel a random sample of 2024-25 test headlines here and compare with the Kaggle output."""
    h = with_sure(pd.read_csv(HIST_LABELS, dtype={"id": str}))
    t = load_split("test")[["id", "headline"]].merge(h, on="id").sample(args.n, random_state=20261223)
    model, dev = load_model()
    lab, sure = label_texts(model, t.headline.tolist())
    same = lab == t[PRED].to_numpy()
    gap = np.abs(sure - t[SURE].to_numpy())[same].max()
    print(f"{dev}: {same.sum()}/{same.size} labels equal the Kaggle R_s0 labels ({same.mean():.5f}); "
          f"largest probability gap {gap:.5f}")


def with_sure(lab):
    """Add sure_<topic> = probability of the label given, from the p0..p3 columns."""
    for s in SLUGS:
        p = lab[[f"p{k}_{s}" for k in range(4)]].to_numpy()
        lab[f"sure_{s}"] = p[np.arange(len(lab)), lab[f"pred_{s}"].to_numpy()]
    return lab


# ------------------------------------------------------------------------------------- page

def counts(df):
    """Per month and topic: [POS, NEG, NEU] counts of model labels."""
    m = df.published_at.str[:7]
    return {s: pd.DataFrame({k: (df[f"pred_{s}"] == v).groupby(m).sum()
                             for k, v in (("pos", 1), ("neg", 2), ("neu", 3))}) for s in SLUGS}


def js(obj):
    # "<" is escaped so that no headline can close the script element.
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")


def history():
    lab = with_sure(pd.read_csv(HIST_LABELS, dtype={"id": str}))[["id", "published_at"] + PRED + SURE]
    m = pd.read_csv(MASTER, dtype=str).groupby("id", sort=False).agg(
        headline=("headline_text", "first"), source_name=("source_name", "first"), url=("url", "first")).reset_index()
    h = lab.merge(m, on="id", validate="one_to_one")
    assert len(h) == 72606
    return h


def month_js(m, rs):
    return f'(window.HEADLINES=window.HEADLINES||{{}})["{m}"]={js(rs)};\n'


def page_rows(df):
    """Rows of the page per month, newest first. Headlines with no topic are left out."""
    rel = df[(df[PRED] != 0).any(axis=1)].sort_values(["published_at", "id"], ascending=False)
    lab = rel[PRED].astype(str).agg("".join, axis=1)
    # Two digits per topic: how sure the model is of that label, in percent (00-99).
    sure = np.floor(rel[SURE] * 100).clip(0, 99).astype(int)
    sure = sure.apply(lambda c: c.map("{:02d}".format)).agg("".join, axis=1)
    by = {}
    for r in zip(rel.published_at, rel.headline, rel.source_name.fillna(""), rel.url, lab, sure):
        by.setdefault(r[0][:7], []).append(r)
    return by


def frozen_history():
    """2020-25 as the page needs it: {"months", "n", "counts", "fx"} and the text of each month file."""
    if os.path.isdir(HISTORY):
        h = json.load(open(os.path.join(HISTORY, "history.json")))
        return h, {m: open(os.path.join(HISTORY, f"{m}.js"), encoding="utf-8").read() for m in h["months"]}
    df = history()
    c = counts(df)
    # The 2020-25 scores on the page must equal the Stage-2 file.
    s2 = pd.read_csv(STAGE2, index_col=0)
    for s in SLUGS:
        x = c[s].reindex(s2.index)
        score = (x.pos - x.neg) / x.sum(axis=1)
        assert np.allclose(score, s2[f"S_{s}"], atol=1e-6), f"history differs from Stage 2: {s}"
    months = [str(p) for p in pd.period_range("2020-01", pd.Period(START, "M") - 1, freq="M")]
    total = df.published_at.str[:7].value_counts()
    fx = fx_monthly([d for f in sorted(os.listdir(MACRO_RAW)) if f.startswith("bnm_kl_usd_ref_") and f[15:22] < START
                     for d in json.load(open(os.path.join(MACRO_RAW, f)))["data"]])
    h = {"months": months, "n": [int(total[m]) for m in months], "fx": [fx.get(m) for m in months],
         "counts": {s: c[s].reindex(months, fill_value=0).astype(int).to_numpy().tolist() for s in SLUGS}}
    by = page_rows(df)
    return h, {m: month_js(m, by.get(m, [])) for m in months}


def fx_monthly(rows):
    """Last reference rate of each month: {month: [date, rate]}."""
    fx = pd.DataFrame(rows)[["date", "rate"]]
    fx["rate"] = fx.rate.astype(float)
    fx = fx.drop_duplicates("date").sort_values("date")
    return {m: [g.date.iloc[-1], float(g.rate.iloc[-1])] for m, g in fx.groupby(fx.date.str[:7])}


def cmd_build(_args):
    st = load_state()
    new = pd.read_csv(LABELS, dtype={"id": str})
    old, files = frozen_history()
    late = [str(p) for p in pd.period_range(START, new.published_at.max()[:7], freq="M")]
    c, total, by = counts(new), new.published_at.str[:7].value_counts(), page_rows(new)
    fx = fx_monthly(pd.read_csv(FX, dtype={"date": str}).to_dict("records"))
    files.update({m: month_js(m, by.get(m, [])) for m in late})
    months = old["months"] + late
    summary = {
        "built_utc": now().isoformat(timespec="minutes"), "last_utc": new.published_at.max(),
        "months": months, "n": old["n"] + [int(total.get(m, 0)) for m in late],
        "partial": [m for m in late if not st["months"][m]["final"]],
        "first_new": START, "thin": THIN,
        "topics": [{"slug": s, "name": a} for s, a in zip(SLUGS, ASPECT_NAMES)],
        "counts": {s: old["counts"][s] + c[s].reindex(late, fill_value=0).astype(int).to_numpy().tolist()
                   for s in SLUGS},
        "fx": old["fx"] + [fx.get(m) for m in late],
    }
    stage = SITE + ".tmp"
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(os.path.join(stage, "data"))
    with open(os.path.join(stage, "data/summary.js"), "w") as f:
        f.write(f"window.SUMMARY={js(summary)};\n")
    for m, text in files.items():      # one file per month, loaded when the month is opened
        with open(os.path.join(stage, f"data/{m}.js"), "w", encoding="utf-8") as f:
            f.write(text)
    shutil.copy(PAGE, os.path.join(stage, "index.html"))
    shutil.rmtree(SITE, ignore_errors=True)
    os.replace(stage, SITE)
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(SITE) for f in fs)
    print(f"page: {os.path.join(SITE, 'index.html')}  ({len(months)} months, {size / 1e6:.1f} MB)")


# ------------------------------------------------------------------------------------- online copy

def cmd_export(_args):
    """Write the online copy: only what the daily job needs. No study data, splits or human check."""
    if os.path.isdir(HISTORY):
        sys.exit("this already is the online copy")
    h, files = frozen_history()
    for d in ("history", "scripts", "app", "data/monitor/raw", ".github/workflows"):
        os.makedirs(os.path.join(ONLINE, d), exist_ok=True)
    with open(os.path.join(ONLINE, "history/history.json"), "w") as f:
        json.dump(h, f, separators=(",", ":"))
    for m, text in files.items():
        with open(os.path.join(ONLINE, f"history/{m}.js"), "w", encoding="utf-8") as f:
            f.write(text)
    for f in ("scripts/monitor.py", "scripts/monitor_page.html", "scripts/gdelt_bigquery_scraper.py",
              "scripts/dedup.py", "scripts/fetch_macro.py", "scripts/m2_common.py", "app/molefx.py"):
        shutil.copy(os.path.join(REPO, f), os.path.join(ONLINE, f))
    # Once uploaded, the daily job owns the headlines and labels: never overwrite them from here.
    first = not os.path.isdir(os.path.join(ONLINE, ".git"))
    data = ["state.json", "labels.csv", "fx_daily.csv"] + [f"raw/{x}" for x in os.listdir(RAW) if x[0] != "."]
    for f in data if first else []:
        shutil.copy(os.path.join(OUT, f), os.path.join(ONLINE, "data/monitor", f))
    for src, dst in (("refresh.yml", ".github/workflows/refresh.yml"), ("README.md", "README.md"),
                     ("requirements.txt", "requirements.txt"), ("gitignore", ".gitignore")):
        shutil.copy(os.path.join(ONLINE_SRC, src), os.path.join(ONLINE, dst))
    print(f"online copy: {ONLINE}")


def cmd_update(args):
    for f in (cmd_fetch, cmd_fx, cmd_label, cmd_build):
        f(args)


def main():
    ap = argparse.ArgumentParser(description="MoLE FX news monitor")
    ap.add_argument("cmd", choices=["update", "fetch", "fx", "label", "build", "check", "export"])
    ap.add_argument("--project", default=os.environ.get("MOLEFX_GCP_PROJECT"))
    ap.add_argument("--n", type=int, default=1000, help="check: sample size")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    globals()[f"cmd_{args.cmd}"](args)


if __name__ == "__main__":
    main()
