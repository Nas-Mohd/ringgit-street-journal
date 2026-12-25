#!/usr/bin/env python3
"""
Post-processing fuzzy deduplicator for the GDELT aspect CSV.

The SQL near-dup pass uses a 30-char alphanumeric prefix key, which cannot merge
syndicated wire copies whose openings differ (e.g. five AP rewrites of "Fed to keep
providing aid, no rate hike through 2022"). This script closes that gap by comparing
headline similarity within a sliding time window per aspect.

Match = rapidfuzz token_set_ratio (reworded copies) OR ratio, whichever is higher,
        at or above --threshold (default 85), within --window-hours (default 48h).

Uses star (leader) clustering per aspect: process rows in priority order (preferred
outlet, then earliest); the first row of a near-duplicate group becomes its seed and
is NEVER replaced. This avoids the "orphan" bug where a row is dropped against a
keeper that later gets replaced.

Usage:
    python scripts/dedup.py --input data/raw/test_2020_06.csv --output data/deduped/test_2020_06_dedup.csv
    python scripts/dedup.py --input data/raw/gdelt_master_2020_2025.csv --output data/deduped/gdelt_master_dedup.csv
"""

import argparse
import bisect

import pandas as pd
from rapidfuzz import fuzz

SCHEMA = ["id", "published_at", "source_type", "source_name",
          "candidate_aspect", "headline_text", "url"]

# Outlets whose copy we actively prefer when two near-duplicates exist.
PREFERRED_OUTLETS = {
    "reuters.com", "bloomberg.com", "ft.com", "wsj.com", "apnews.com",
    "theedgemarkets.com", "theedgemalaysia.com", "bernama.com",
    "malaymail.com", "malaysiakini.com", "freemalaysiatoday.com",
    "thestar.com.my", "theborneopost.com", "nst.com.my", "thesun.my",
}


def norm(s):
    return " ".join(str(s).lower().split())


def similarity(a, b):
    a, b = norm(a), norm(b)
    if not a or not b:
        return 0.0
    return max(fuzz.token_set_ratio(a, b), fuzz.ratio(a, b)) / 100.0


def _star_dedup(g, threshold, window_hours):
    """Remove near-duplicates within one aspect using star (leader) clustering.

    Rows are processed in priority order (preferred outlet, then earliest); the first
    row of a near-duplicate group becomes its seed and is never replaced (no orphan bug).
    Two time-sorted seed pools (preferred / other) are indexed with `bisect` so each row
    only compares against seeds within `window_hours` — near-linear instead of O(n^2)
    on the full master.
    """
    rows = []
    for idx, r in g.iterrows():
        d = r.to_dict()
        d["__idx"] = idx
        d["_ts"] = pd.to_datetime(d["published_at"]) if pd.notna(d["published_at"]) else None
        rows.append(d)

    def pkey(r):
        return (
            0 if r["source_name"] in PREFERRED_OUTLETS else 1,
            r["_ts"] if r["_ts"] is not None else pd.Timestamp.max,
            r["__idx"],
        )
    rows.sort(key=pkey)
    by_idx = {r["__idx"]: r for r in rows}

    win = pd.Timedelta(hours=window_hours)
    pref_times, pref_idxs = [], []     # preferred-outlet seeds, time-sorted
    other_times, other_idxs = [], []   # remaining seeds, time-sorted
    removals = []

    def try_match(times, idxs, row):
        if row["_ts"] is None:
            return None
        lo = bisect.bisect_left(times, row["_ts"] - win)
        hi = bisect.bisect_right(times, row["_ts"] + win)
        for j in range(lo, hi):
            seed = by_idx[idxs[j]]
            s = similarity(seed["headline_text"], row["headline_text"])
            if s >= threshold / 100.0:
                return seed, s
        return None

    for row in rows:
        if row["_ts"] is None:
            continue  # keep, but never seed/match (same as prior behaviour)
        hit = try_match(pref_times, pref_idxs, row)
        if hit is None:
            hit = try_match(other_times, other_idxs, row)
        if hit is not None:
            seed, s = hit
            removals.append((seed, row, s))
            continue
        # no match -> row becomes a seed in its pool
        if row["source_name"] in PREFERRED_OUTLETS:
            pos = bisect.bisect_left(pref_times, row["_ts"])
            pref_times.insert(pos, row["_ts"])
            pref_idxs.insert(pos, row["__idx"])
        else:
            pos = bisect.bisect_left(other_times, row["_ts"])
            other_times.insert(pos, row["_ts"])
            other_idxs.insert(pos, row["__idx"])

    return removals


def main():
    ap = argparse.ArgumentParser(description="Fuzzy near-duplicate removal for GDELT aspect CSV")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--review", default=None, help="path to write removed-pair log (auto if omitted)")
    ap.add_argument("--threshold", type=int, default=85, help="similarity %% to merge (0-100)")
    ap.add_argument("--window-hours", type=int, default=48, help="merge only within N hours")
    args = ap.parse_args()

    if args.review is None:
        args.review = args.output.rsplit(".", 1)[0] + "_review.txt"

    df = pd.read_csv(args.input)
    df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce")
    df = df.sort_values(["candidate_aspect", "published_at"], kind="stable").reset_index(drop=True)

    keep_mask = pd.Series(True, index=df.index)
    review_lines = ["KEPT  ||  REMOVED  ||  similarity%  ||  (aspect)"]

    for aspect, g in df.groupby("candidate_aspect", sort=False):
        removals = _star_dedup(g, args.threshold, args.window_hours)
        for seed, m, s in removals:
            keep_mask.loc[m["__idx"]] = False
            review_lines.append(
                f"{seed['source_name']} | {seed['headline_text'][:120]!r}  ||  "
                f"{m['source_name']} | {m['headline_text'][:120]!r}  ||  "
                f"{s:.3f}  ||  ({aspect})"
            )

    kept_df = df[keep_mask].reset_index(drop=True)
    kept_df["published_at"] = kept_df["published_at"].dt.strftime("%Y-%m-%d %H:%M:%S")
    kept_df.to_csv(args.output, index=False, encoding="utf-8")

    with open(args.review, "w", encoding="utf-8") as f:
        f.write("\n".join(review_lines) + "\n")

    removed = len(df) - len(kept_df)
    print(f"Input:  {len(df)} rows")
    print(f"Kept:   {len(kept_df)} rows ({removed} near-duplicates removed)")
    print(f"Saved deduped CSV -> {args.output}")
    print(f"Saved review log   -> {args.review}")
    print("\nRows per aspect (before -> after):")
    before = df.groupby("candidate_aspect").size()
    after = kept_df.groupby("candidate_aspect").size()
    comp = pd.DataFrame({"before": before, "after": after}).fillna(0).astype(int)
    print(comp.to_string())


if __name__ == "__main__":
    main()