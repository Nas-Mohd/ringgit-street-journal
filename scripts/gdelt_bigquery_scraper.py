#!/usr/bin/env python3
"""
GDELT BigQuery Historical Financial Headline Extractor (2020-2025)
Project: MoLE FX (FinABSA for USD/MYR)

Replaces the rate-limited DOC 2.0 API scraper with ONE SQL query over
`gdelt-bq.gdeltv2.gkg_partitioned`.

What it does
- Pulls English headlines (GKG <PAGE_TITLE> in the Extras field, TranslationInfo IS NULL).
- Matches your 7 macroeconomic aspects by headline keywords. Each aspect is a list of
  RULES; a headline qualifies if ANY rule matches. A rule is either one keyword group
  (strong terms that are enough on their own) or a pair of groups that must BOTH match.
- De-duplicates identical headlines within each aspect-month (syndicated copies).
- Keeps the top N headlines per aspect per month, ranked by keyword-match count
  (ties broken by a deterministic hash, so reruns give the same sample).
- Writes the exact schema: id, published_at, source_type, source_name,
  candidate_aspect, headline_text, url.

Setup (once)
    python -m pip install google-cloud-bigquery pandas
    gcloud auth application-default login        # or set GOOGLE_APPLICATION_CREDENTIALS
    # You need a Google Cloud project (free) with the BigQuery API enabled.

Usage
    python scripts/gdelt_bigquery_scraper.py --project YOUR_GCP_PROJECT --dry-run   # cost check only
    python scripts/gdelt_bigquery_scraper.py --project YOUR_GCP_PROJECT             # run it
    python scripts/gdelt_bigquery_scraper.py --print-sql                            # inspect the SQL, no GCP needed
"""

import argparse
import html
import re
import sys

# --- CONFIGURATION ---
OUTPUT_CSV = "data/raw/gdelt_master_2020_2025.csv"
START_DATE = "2020-01-01"   # inclusive
END_DATE = "2025-12-31"     # inclusive
CAP_PER_ASPECT_MONTH = 300
MAX_TB_BILLED = 1.0         # hard safety cap; the job fails instead of billing more
GKG_TABLE = "`gdelt-bq.gdeltv2.gkg_partitioned`"


# --- KEYWORD GROUPS ---
# Regex is RE2 (BigQuery). Terms in `ci` match case-insensitively; terms in `cs` are
# case-sensitive so that acronyms like "Fed" or "OPR" don't match ordinary words ("fed up").
# Spaces and hyphens inside a term are interchangeable ("safe haven" also matches
# "safe-haven"). A trailing "*" means "any word ending" ("escalat*" -> escalate, escalation).

def _term(t):
    wild = t.endswith("*")
    if wild:
        t = t[:-1]
    parts = [re.sub(r'([.^$*+?()\[\]{}|\\/])', r'\\\1', p) for p in re.split(r'[\s\-]+', t.strip())]
    return r'[\s\-]+'.join(parts) + (r'\w*' if wild else '')


def group(ci=(), cs=()):
    parts = []
    if ci:
        parts.append("(?i:\\b(?:" + "|".join(_term(t) for t in ci) + ")\\b)")
    if cs:
        parts.append("\\b(?:" + "|".join(_term(t) for t in cs) + ")\\b")
    return "(?:" + "|".join(parts) + ")"


# Anchors
FOREX_ANCHOR = group(
    ci=["Ringgit", "USDMYR", "USD/MYR", "Bank Negara", "Federal Reserve"],
    cs=["BNM", "Fed"],
)
MY_ANCHOR = group(
    ci=["Malaysia", "Malaysian", "M'sia", "Ringgit", "Bursa", "Bank Negara", "Johor", "MIDA",
        "Kuala Lumpur", "Putrajaya", "Penang", "Khazanah"],
    cs=["BNM", "MYR"],
)

# Foreign-economy lead indicators. A Malaysian-domestic aspect must NOT fire when the headline
# is actually about a foreign economy even if a Malaysian market term co-occurs
# ("US inflation ... Bursa", "China GDP ... ringgit"). This is the F4 leak fix. The "US"/"U.S."/
# "Fed"/"ECB"/"BOJ" terms stay case-sensitive so "us" (pronoun) and "fed" ("fed up") don't negate.
FOREIGN_ECON_LEAD = group(
    ci=["America", "American", "China", "Chinese", "Beijing", "PBOC", "Eurozone",
        "European Union", "Europe", "Germany", "German", "Japan", "Japanese",
        "global economy", "world economy", "world growth"],
    cs=["US", "U.S.", "Fed", "ECB", "BOJ", "DXY"],
)

# Aggregators / press-release republishers: they repost other outlets' headlines, which
# creates near-duplicates and noise. Edit this list freely.
EXCLUDED_SOURCES = ["biztoc.com", "foreignaffairs.co.nz",
                    # SEO spam / content farms that carry every keyword in one mega-headline
                    "infiniteunknown.net", "koos.hu",
                    # low-quality aggregators & republishers observed in test slices
                    "metal.com", "learnbonds.com", "townhall.com", "northkoreatimes.com",
                    "howestreet.com", "pressreleasepoint.com", "bignewsnetwork.com",
                    "nepalnational.com", "orissapost.com", "erienewsnow.com",
                    "wimsradio.com", "rock937online.com", "mortgagenewsdaily.com",
                    "euroexchangeratenews.co.uk", "mpoc.org.my", "lifehacker.com",
                    # F10 fix (2026-12-01): Russian wire (PRIME/Moscow Exchange) whose daily
                    # "ruble rises X to Y/US dollar" rate-quote wire copy dominated US-econ
                    # with zero US-sentiment signal (242/248 ruble rows). Russia-market rows
                    # from the same source are equally off-taxonomy.
                    "1prime.biz"]
EXCLUDED_SOURCES_SQL = ", ".join(f"'{s}'" for s in EXCLUDED_SOURCES)

# Drop headlines longer than this (chars). "World News" mega-digests and SEO spam paste every
# keyword into a single long string, so they score high and survive; a generous cap removes them
# without touching real headlines.
MAX_HEADLINE_CHARS = 500

# Wider Malaysian vocabulary for Local Economic Performance: places, officials, institutions and
# "RM" money amounts, so Malaysian headlines that don't say "Malaysia" are still caught, without
# trusting the outlet (Malaysian papers carry plenty of foreign economy news).
MY_LOCAL = "(?:" + group(
    ci=["Malaysia", "Malaysian", "M'sia", "Ringgit", "Bursa", "Bank Negara", "Johor", "MIDA",
        "Kuala Lumpur", "Putrajaya", "Penang", "Khazanah", "Sarawak", "Sabah", "Selangor",
        "Petronas", "Anwar", "Zafrul", "Department of Statistics Malaysia"],
    cs=["BNM", "MYR", "MITI", "DOSM", "EPF", "ECRL"],
) + r"|\bRM\s?\d)"

MY_SOURCES = ["theedgemarkets.com", "theedgemalaysia.com", "bernama.com", "malaymail.com",
              "malaysiakini.com", "freemalaysiatoday.com", "theborneopost.com"]
MY_SOURCES_SQL = ", ".join(f"'{s}'" for s in MY_SOURCES)

# Aspect rule lists: aspect -> [ (group_A, group_B_or_None[, malaysia_source_ok]), ... ]
# group_B None  = group_A alone is enough.  Otherwise a headline needs BOTH A and B.
ASPECTS = {
    # Malaysia anchor (the old Fed/Federal Reserve anchor made this aspect almost all US news)
    # Needs a Malaysian term in the headline (MY_LOCAL: Malaysia, Bursa, Anwar, RM amounts, ...).
    # An outlet-only rule was tried and rejected: it let in US/German/Ghana economy stories.
    "Local Economic Performance": [
        # Malaysia's own real economy. The third element (FOREIGN_ECON_LEAD) NEGATES the rule:
        # "US inflation ... Bursa" must not land here just because a Malaysian market term
        # co-occurs with a foreign-economy indicator (F4 leak).
        (group(ci=["Unemployment", "Inflation", "economic growth", "economic contraction",
                   "recession"], cs=["GDP", "CPI"]),
         MY_LOCAL,
         FOREIGN_ECON_LEAD),
    ],
    "Commodity Market": [
        (FOREX_ANCHOR, group(ci=["Crude Oil", "Brent", "Palm Oil", "Gold"], cs=["CPO"])),
    ],
    "US Economic Performance": [
        # US-qualified indicators stand alone. The old bare "Dollar"/"USD" anchor leaked
        # AUD/USD & EUR/USD trading commentary and any-country "Retail Sales" (F3 leak).
        # NFP corporate negation (F6 fix): "NFP" is also a US insurance brokerage —
        # "NFP Retirement Inc.", "brokerages re-branding to NFP" must not fire the payroll sense.
        (group(ci=["US GDP", "US inflation", "US CPI", "US retail sales", "Nonfarm Payrolls",
                   "US jobless claims", "US unemployment", "US treasury yields",
                   "US consumer prices", "Fed rate"],
              cs=["NFP"]),
         None,
         group(ci=["NFP Retirement", "NFP Insurance", "NFP Benefits", "NFP Partner*",
                   "NFP acquir*", "NFP boosts", "NFP, Inc", "NFP Inc",
                   "re-brand* to NFP", "rebrand* to NFP", "insurance broker NFP",
                   "brokerages are re-branding to NFP",
                   # F14: cross-pair names — rejected here; rows that also carry an
                   # explicit US-data/Fed anchor are re-admitted by the dedicated rule 3.
                   "GBP/USD", "EUR/USD", "AUD/USD", "NZD/USD", "GBPUSD", "EURUSD",
                   "AUDUSD", "Pound US Dollar", "Euro US Dollar", "Cable"])),
        # Unambiguous US-dollar term + a US economy/monetary term (no bare "USD").
        # F14 negation attached: cross-pair commentary is rejected here too; anchored
        # rows are re-admitted by rule 3 below.
        (group(ci=["US dollar", "U.S. dollar", "greenback", "dollar index"],
               cs=["DXY", "USD/MYR"]),
         group(ci=["economy", "economic", "growth", "GDP", "inflation", "retail sales", "jobs",
                   "payrolls", "CPI", "yields", "Fed"], cs=[]),
         group(ci=["GBP/USD", "EUR/USD", "AUD/USD", "NZD/USD", "GBPUSD", "EURUSD",
                   "AUDUSD", "Pound US Dollar", "Euro US Dollar", "Cable"])),
        # F14 re-admission (audit 2026-12-01, Finding 1 narrowed): cross-pair commentary
        # WITH an explicit US-data/Fed anchor ("EUR/USD falls as hot US CPI boosts
        # dollar") carries genuine USD-leg signal (~1,511 of 1,891 cross-pair rows in
        # the F13 master) and stays in-scope for this aspect.
        (group(ci=["GBP/USD", "EUR/USD", "AUD/USD", "NZD/USD", "GBPUSD", "EURUSD",
                   "AUDUSD", "Pound US Dollar", "Euro US Dollar"], cs=["Cable"]),
         group(ci=["US CPI", "US inflation", "US data", "US GDP", "US retail sales",
                   "US jobs", "US yields", "US consumer prices", "US Treasury yields",
                   "US treasury yields", "US bond yields", "US rates"],
               cs=["NFP", "nonfarm", "jobless", "Fed", "FOMC", "Powell", "Fedspeak"])),
    ],
    "Monetary Policy": [
        (FOREX_ANCHOR, group(ci=["Overnight Policy Rate", "interest rate", "rate hike", "rate cut"], cs=["OPR"])),
    ],

    # How well is China's economy / the yuan doing? No Malaysia or Fed anchor needed.
    "China Spillover": [
        # Strong China central-bank / data terms stand alone. "yuan"/"renminbi"/"RMB" are moved
        # OUT of this list: bare "yuan" matched company revenue/prices denominated in yuan (F1
        # leak, ~1,953 rows), and standalone "RMB" matched funding rounds / share issues /
        # even a Japanese product model number (F7 leak, 2026-12-01 audit). RMB now sits in
        # the context-gated yuan rule below — currency headlines always carry a macro or
        # movement term, funding-round headlines never do.
        # F12 negation (2026-12-01): PBOC as *shareholder* ("PBOC acquires stake in HDFC")
        # is corporate M&A, not policy — ~20 rows. Policy terms (rate/repo/liquidity/loan/
        # fixing) are unaffected.
        (group(ci=["PBOC", "PBoC", "Caixin"]),
         None,
         group(ci=["PBOC acquir*", "PBOC buys", "PBOC sells", "PBOC stake",
                   "PBOC raises stake", "acquires stake", "stake in HDFC"])),
        # yuan/renminbi/RMB only with a macro / currency-movement context.
        # F12 negation (2026-12-01): "profit/revenue/earnings slid*/slump* to N yuan" is
        # corporate reporting, not currency movement — "Soho China profit slumps to 1.3b
        # yuan" was matching via the movement verbs. The verbs stay (176 genuine
        # "yuan slumps against dollar" rows need them); the corporate subject is negated.
        (group(ci=["yuan", "renminbi", "RMB"], cs=[]),
         group(ci=["strengthen*", "weaken*", "rebound*", "slid*", "slump*", "appreciat*",
                   "depreciat*", "midpoint", "fixing", "offshore", "onshore", "exchange rate",
                   "PMI", "GDP", "exports", "imports", "trade surplus", "trade deficit",
                   "currency"], cs=["PBOC"]),
         group(ci=["profit slumps", "profit slid*", "profit slid", "profit slides",
                   "profit slump*", "revenue slumps", "revenue slid*", "revenue slides",
                   "earnings slumps", "earnings slid*", "operating profit slumps",
                   "operating profit slid*", "net profit slumps", "net profit slid*"])),
        # China + core activity indicators.
        (group(ci=["China", "Chinese", "Beijing"]),
         group(ci=["PMI", "factory output", "industrial output", "GDP"])),
    ],

    # Global instability / flight to safety. No Malaysia or Fed anchor needed.
    "Safe Haven Risk": [
        # strong flight-to-safety terms on their own
        (group(ci=["flight to safety", "risk-off", "risk aversion", "market panic",
                   "geopolitical risk*", "geopolitical tension*", "geopolitical uncertaint*"]), None),
        # "safe haven" + a market context
        (group(ci=["safe haven*"]),
         group(ci=["dollar", "gold", "yen", "franc", "Treasur*", "currency", "currencies",
                   "investors", "markets", "stocks", "demand", "assets"], cs=["USD"])),
        # instability event + a MACRO-RELEVANCE gate (F5 fix). Bare movement verbs
        # ("rally", "surge*", "spike*"...) as context matched political rallies, protest
        # surges, hospital "ED surges" — ~10% of this aspect had no market content at all.
        # Design (SME 2026-12-01): Safe Haven is EVENT-driven (GPR-style intensity), so the
        # gate is macro-relevance, not observed market movement (which is the *outcome* the
        # aspect should lead, not include — anti-look-ahead). Two lanes, either suffices:
        #   lane 1 — market/asset nouns; lane 2 — macro-transmission nouns.
        (group(ci=["war", "conflict", "tensions", "invasion", "sanctions", "tariffs", "trade war",
                   "escalat*", "instability", "political uncertainty"]),   # no "turmoil"/"crisis"
         group(ci=["dollar", "greenback", "gold", "yen", "franc", "euro", "pound", "ringgit",
                   "currency", "currencies", "Treasur*", "bonds", "stocks", "shares", "equities",
                   "Wall Street", "markets", "investors", "risk appetite", "risk-off",
                   "risk-on", "assets", "yields", "capital flows", "sell-off", "selloff",
                   "safe-haven demand", "flight to safety",   # lane 1: market/asset nouns
                   "oil", "crude", "brent", "gas", "energy", "energy prices", "wheat", "grain",
                   "food prices", "commodit*", "supply chain", "supply chains", "inflation",
                   "interest rates", "global economy", "world economy", "economic outlook",
                   "trade", "growth", "recession"]),         # lane 2: macro-transmission nouns
         # movie/entertainment negation: war-movie marketing ("Da 5 Bloods", "War 2 box
         # office") matched via war + "investors"/"gold"-class market nouns.
         # Precision fix (2026-12-01 pre-release audit): bare "review"/"cast"/"movie"/"film"
         # also blocked real news ("NATO review: allies cast doubt on Russia escalation") —
         # tightened to movie-context phrases only.
         group(ci=["war movie*", "war film*", "movie", "film", "box office", "trailer",
                   "movie review", "film review", "cast of", "Netflix", "Bollywood",
                   "cinema", "actor*", "Art of War", "release date"])),
        # named systemic-conflict coverage stands alone: these theatres are the canonical
        # risk-off drivers for USD/MYR, and pure-event coverage (pre-market-reaction) is
        # exactly the leading signal this aspect exists to capture.
        (group(ci=["Russia-Ukraine", "Ukraine war", "war in Ukraine", "Gaza", "Israel-Hamas",
                   "Middle East crisis", "Middle East conflict", "Taiwan", "South China Sea",
                   "NATO", "nuclear threat*", "nuclear tens*"]),
         None,
         # same entertainment negation as rule 3 (see there — precision-fixed 2026-12-01).
         group(ci=["war movie*", "war film*", "movie", "film", "box office", "trailer",
                   "movie review", "film review", "cast of", "Netflix", "Bollywood",
                   "cinema", "actor*", "Art of War", "release date"])),
    ],

    # Foreign capital going into the Malaysian economy (direct or indirect).
    # Needs a Malaysian term in the headline (MY_LOCAL). An outlet-only rule was tried and rejected:
    # Malaysian outlets also carry FDI news about Tanzania, Kenya, Bangladesh, the Philippines, etc.
    "Foreign Investment": [
        (group(ci=["foreign direct investment", "foreign investment*", "foreign investor*",
                   "capital inflow*", "capital outflow*", "capital flow*", "portfolio flow*",
                   "foreign inflow*", "foreign outflow*", "foreign fund*", "foreign buying",
                   "foreign selling", "net foreign*", "data center*", "data centre*"], cs=["FDI"]),
         MY_LOCAL),
    ],
}


# --- SQL ---

def _rule_cond(a, b, neg=None):
    c = f"REGEXP_CONTAINS(headline_text, r'''{a}''')"
    if b:
        c += f"\n             AND REGEXP_CONTAINS(headline_text, r'''{b}''')"
    if neg:
        c += f"\n             AND NOT REGEXP_CONTAINS(headline_text, r'''{neg}''')"
    return c


def _rule_score(a, b):
    s = f"ARRAY_LENGTH(REGEXP_EXTRACT_ALL(headline_text, r'''{a}'''))"
    if b:
        s += f" + ARRAY_LENGTH(REGEXP_EXTRACT_ALL(headline_text, r'''{b}'''))"
    return s


def build_sql(start_date, end_date, cap):
    """Single-pass query: the GKG columns are scanned once, all 7 aspects are tagged together."""
    structs = []
    for name, rules in ASPECTS.items():
        score_terms = []
        for rule in rules:
            a, b, *rest = rule
            neg = rest[0] if rest else None
            score_terms.append(f"IF({_rule_cond(a, b, neg)},\n             {_rule_score(a, b)}, 0)")
        structs.append(
            f"STRUCT('{name}' AS aspect,\n        " + "\n        + ".join(score_terms) + " AS score)"
        )
    structs_sql = ",\n      ".join(structs)

    start_int = start_date.replace("-", "") + "000000"
    end_int = end_date.replace("-", "") + "235959"

    return f"""
WITH base AS (
  SELECT
    DocumentIdentifier AS url,
    SourceCommonName AS source_name,
    CAST(DATE AS STRING) AS raw_date,
    PARSE_TIMESTAMP('%Y%m%d%H%M%S', CAST(DATE AS STRING)) AS ts,
    -- strip press-release prefix ("MIL-OSI China: ") and outlet suffixes so they don't cause
    -- false matches. Three classes (2026-12-01 audits, "F13"):
    --   1. state-media outlets:   "... pressures-Xinhua", "...--China Economic Net"
    --   2. site-title boilerplate: trailing "| Taiwan News", "- News | MySinchew 星洲网 ...",
    --      "– Securities Daily", "- Economics" segments. The suffix text was satisfying
    --      MY_LOCAL via the word "Malaysia" in it (F4-via-suffix) and its CJK glyphs passed
    --      the F8 script filter as if headline content.
    --   3. agency/decoration prefixes: "KUNA : ...", "《...》", "【...】"
    TRIM(REGEXP_REPLACE(
         REGEXP_REPLACE(
           REGEXP_REPLACE(
             REGEXP_REPLACE(REGEXP_EXTRACT(Extras, r'<PAGE_TITLE>(.*?)</PAGE_TITLE>'),
                            r'^MIL-OSI [^:]{{1,30}}:\\s*', ''),
             r'(?i)\\s*(?:--|—|–|-|\\|)\\s*(?:China Economic Net|Xinhua|CGTN|CRI)\\s*$', ''),
           -- generic boilerplate suffix: last "| ..." / "– ..." / "- ..." segment ending in
           -- news-ish words, or being a short site name ("– Securities Daily")
           r'\\s*[|\\-–—]\\s+.*(News|Headlines?|Economics?|Economy|Focus|焦點|焦点|Daily)$|\\s*[|\\-–—]\\s+(News|Economics?|Economy|Focus)\\s*$', ''),
         -- prefixes: agency tag, CJK brackets decoration
         r'^(?:KUNA\\s*:\\s*|【[^】]*】\\s*)|\\s*《[^》]*》', '')) AS headline_text,
    (LOWER(SourceCommonName) LIKE '%.my'
       OR LOWER(SourceCommonName) IN ({MY_SOURCES_SQL})) AS is_my_source
  FROM {GKG_TABLE}
  WHERE _PARTITIONTIME >= TIMESTAMP('{start_date}')                 -- partition pruning (cost)
    AND _PARTITIONTIME < TIMESTAMP_ADD(TIMESTAMP('{end_date}'), INTERVAL 1 DAY)
    AND DATE BETWEEN {start_int} AND {end_int}                      -- exact bounds
    AND TranslationInfo IS NULL                                     -- English-source articles only
    AND DocumentIdentifier IS NOT NULL
    AND LOWER(IFNULL(SourceCommonName, '')) NOT IN ({EXCLUDED_SOURCES_SQL})
),
titled AS (
  SELECT * FROM base
  WHERE headline_text IS NOT NULL
    AND LENGTH(headline_text) >= 15
    AND LENGTH(headline_text) <= {MAX_HEADLINE_CHARS}
    -- English-only (F8 fix): TranslationInfo IS NULL means "not machine-translated", NOT
    -- "English" — CJK/Cyrillic/Arabic/Thai/Devanagari/Hangul headlines were passing through
    -- (a Japanese water-pump listing matched via "RMB" in its model number). RE2 Unicode classes.
    AND NOT REGEXP_CONTAINS(headline_text,
        r'[\\p{{Han}}\\p{{Hiragana}}\\p{{Katakana}}\\p{{Cyrillic}}\\p{{Arabic}}\\p{{Thai}}\\p{{Devanagari}}\\p{{Hangul}}]')
),
tagged AS (
  -- Malaysian-relevance boost (+5) so Malaysian headlines survive the monthly cap
  -- ahead of generic global/US ones with the same keyword count
  SELECT t.*, a.aspect,
         a.score + IF(REGEXP_CONTAINS(t.headline_text, r'''{MY_ANCHOR}''') OR t.is_my_source, 5, 0) AS score
  FROM titled t,
  UNNEST([
      {structs_sql}
  ]) AS a
  WHERE a.score > 0
),
deduped AS (
  SELECT *,
    ROW_NUMBER() OVER (
      PARTITION BY aspect, FORMAT_TIMESTAMP('%Y-%m', ts),
                   LOWER(REGEXP_REPLACE(headline_text, r'\\W+', ' '))
      ORDER BY score DESC, FARM_FINGERPRINT(url)
    ) AS dup_rank
  FROM tagged
),
-- near-duplicate removal: the same wire story syndicated by several outlets, usually with a
-- different prefix ("FOREX-", "BERNAMA -") or tiny wording changes. Key = first 30 alphanumeric
-- characters of the headline (prefix stripped), per aspect per day.
neardup AS (
  SELECT *,
    ROW_NUMBER() OVER (
      PARTITION BY aspect, DATE(ts), SUBSTR(norm_key, 1, 30)
      ORDER BY score DESC, FARM_FINGERPRINT(url)
    ) AS nd_rank
  FROM (
    SELECT *,
      LOWER(REGEXP_REPLACE(
        REGEXP_REPLACE(headline_text,
          r'(?i)^\\s*(?:forex|bernama|update\\s*\\d*|breaking|exclusive|watch|video|live)\\s*[-:–—|]\\s*', ''),
        r'[^A-Za-z0-9]+', '')) AS norm_key
    FROM deduped
    WHERE dup_rank = 1
  )
),
ranked AS (
  SELECT *,
    ROW_NUMBER() OVER (
      PARTITION BY aspect, FORMAT_TIMESTAMP('%Y-%m', ts)
      ORDER BY score DESC, FARM_FINGERPRINT(url)
    ) AS rn,
    -- N_raw (audit Finding 4, 2026-12-01): the RAW uncapped matching count per
    -- aspect-month, computed BEFORE the rn <= cap filter and attached to every
    -- surviving row. Stage 2's volume feature V_a,n = ln(1 + N) must use this, not
    -- the capped row count — the cap saturates (Safe Haven hit 300 in 72/72 months
    -- of the F13 master), which would flatten crisis-month volume spikes.
    COUNT(*) OVER (
      PARTITION BY aspect, FORMAT_TIMESTAMP('%Y-%m', ts)
    ) AS raw_bucket_count
  FROM neardup
  WHERE nd_rank = 1
)
SELECT
  SUBSTR(TO_HEX(MD5(CONCAT(url, '_', raw_date))), 1, 12) AS id,
  FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', ts) AS published_at,
  'news' AS source_type,
  source_name,
  aspect AS candidate_aspect,
  headline_text,
  url,
  raw_bucket_count
FROM ranked
WHERE rn <= {int(cap)}
ORDER BY candidate_aspect, published_at
"""


# --- RUNNER ---

def main():
    ap = argparse.ArgumentParser(description="GDELT BigQuery headline extractor for MoLE FX")
    ap.add_argument("--project", help="Google Cloud project ID used for billing/quota")
    ap.add_argument("--start", default=START_DATE)
    ap.add_argument("--end", default=END_DATE)
    ap.add_argument("--cap", type=int, default=CAP_PER_ASPECT_MONTH, help="max rows per aspect per month")
    ap.add_argument("--output", default=OUTPUT_CSV)
    ap.add_argument("--max-tb", type=float, default=MAX_TB_BILLED, help="abort if the scan would exceed this many TiB")
    ap.add_argument("--dry-run", action="store_true", help="only estimate bytes scanned, then exit")
    ap.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    ap.add_argument("--print-sql", action="store_true", help="print the generated SQL and exit")
    args = ap.parse_args()

    sql = build_sql(args.start, args.end, args.cap)
    if args.print_sql:
        print(sql)
        return

    import pandas as pd
    from google.cloud import bigquery

    client = bigquery.Client(project=args.project)

    # 1. Dry run: BigQuery bills by bytes scanned, so check before spending anything.
    dry = client.query(
        sql,
        job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False),
        location="US",
    )
    tib = dry.total_bytes_processed / 2**40
    print(f"Estimated scan: {dry.total_bytes_processed / 1e9:,.1f} GB ({tib:.3f} TiB)")
    print("Free tier is 1 TiB per month; beyond that on-demand pricing applies (check current rates).")
    if args.dry_run:
        return
    if tib > args.max_tb:
        print(f"Aborting: estimate exceeds --max-tb {args.max_tb}. "
              f"Run year by year (--start/--end) across different months, or raise --max-tb deliberately.")
        sys.exit(1)
    if not args.yes and input("Run the query? [y/N] ").strip().lower() != "y":
        print("Cancelled.")
        return

    # 2. Real run, with a hard billing cap.
    job = client.query(
        sql,
        job_config=bigquery.QueryJobConfig(maximum_bytes_billed=int(args.max_tb * 2**40)),
        location="US",
    )
    print(f"Job {job.job_id} running...")
    rows = [dict(r) for r in job.result()]
    df = pd.DataFrame(rows, columns=[
        "id", "published_at", "source_type", "source_name",
        "candidate_aspect", "headline_text", "url", "raw_bucket_count",
    ])
    print(f"Rows returned: {len(df):,}")

    # Write the per-aspect-month raw (uncapped) counts as a sidecar for Stage 2's V_a,n.
    # One row per aspect x month that has data; columns: aspect, month, raw_bucket_count.
    counts = (df.groupby(["candidate_aspect", df["published_at"].str[:7]])["raw_bucket_count"]
                .first().reset_index()
                .rename(columns={"published_at": "month", 0: "raw_bucket_count"}))
    counts.columns = ["candidate_aspect", "month", "raw_bucket_count"]
    counts_path = args.output.rsplit(".", 1)[0] + "_raw_counts.csv"
    counts.sort_values(["candidate_aspect", "month"]).to_csv(counts_path, index=False)
    print(f"Raw per-aspect-month counts -> '{counts_path}' "
          f"({len(counts)} buckets; use for V_a,n, NOT the capped row count)")

    # 3. Clean headlines (PAGE_TITLE often contains HTML entities and stray whitespace).
    df["headline_text"] = (
        df["headline_text"].map(lambda s: html.unescape(s) if isinstance(s, str) else s)
        .str.replace(r"\s+", " ", regex=True).str.strip()
    )
    df = df[df["headline_text"].str.len() >= 15]
    # Same article can legitimately appear under several aspects; keep one row per (id, aspect).
    df = df.drop_duplicates(subset=["id", "candidate_aspect"])
    # raw_bucket_count is identical for all rows of a bucket; drop it from the corpus CSV
    # (it lives in the *_raw_counts.csv sidecar) so the 7-col schema (Spec §5.1) is preserved.
    df = df.drop(columns=["raw_bucket_count"])
    df.to_csv(args.output, index=False, encoding="utf-8")
    print(f"Saved {len(df):,} rows to '{args.output}'")

    # 4. Coverage report: headline-only matching is much stricter than the API's full-text
    #    matching, so check where the data is thin before you build monthly indices.
    df["year"] = df["published_at"].str[:4]
    df["month"] = df["published_at"].str[:7]
    print("\nRows per aspect per year:")
    print(df.pivot_table(index="candidate_aspect", columns="year", values="id", aggfunc="count", fill_value=0))

    all_months = pd.period_range(args.start[:7], args.end[:7], freq="M").astype(str)
    per_month = df.groupby(["candidate_aspect", "month"]).size()
    print("\nAspect coverage (months with data / months with >=50 rows / months at cap):")
    for aspect in ASPECTS:
        s = per_month.get(aspect, pd.Series(dtype=int)).reindex(all_months, fill_value=0)
        print(f"  {aspect:<28} {(s > 0).sum():>3}/{len(all_months)}   {(s >= 50).sum():>3}   {(s >= args.cap).sum():>3}")


if __name__ == "__main__":
    main()