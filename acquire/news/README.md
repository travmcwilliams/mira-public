# News corpus campaign

Long-run, resumable Wayback Machine scrape of financial-news RSS feeds into an
article-level DuckDB corpus, with FinBERT tone scoring, ticker attribution, and
daily-series exports consumed by mira studies, OMLi, and quantli.

```
outlets.json ──plan──> chunks (outlet × month, checkpointed in DuckDB)
                          │ scrape   CDX → snapshots → parse → dedup-upsert
                          │ score    batch-FinBERT the unscored (no network)
                          │ retag    re-run ticker matching store-wide (no network)
                          └ export   atomic CSVs (market + per-ticker) + coverage.json
```

Everything is driven by one CLI (`scripts/news_campaign.py`, engine in
`acquire/news/campaign.py`). Every invocation — any verb, success or failure —
ends by atomically rewriting `var/news_campaign/manifest.json` and printing its
path as the final stdout line (the machine-readable contract OMLi reads).

## Quick reference

```powershell
cd path\to\mira
$py = "python"   # a Python 3.10-3.12 with mira installed

& $py scripts\news_campaign.py status --json          # where are we?
& $py scripts\news_campaign.py run  --time-budget-s 3000   # one ~50-min session
& $py scripts\news_campaign.py scrape --retry-failed  # re-attempt failed chunks
& $py scripts\news_campaign.py retag                  # re-match tickers store-wide
& $py scripts\news_campaign.py export                 # rebuild CSVs + coverage
& $py scripts\news_campaign.py plan --probe-only --outlets name1,name2   # CDX density
```

`run` = plan-if-needed → scrape (60% of budget) → score → export. Sessions are
bounded and resumable: kill it any time; the chunk checkpoint means the next
session continues exactly where this one stopped. The normal driver is either a
direct `run` or OMLi's conversation launcher (`OMLi/run_news_corpus_conversation.py`,
pack `OMLi/packs/conversation_news_corpus.yaml`), which wraps sessions in
verification rounds against a frozen known-good series.

## The outlet registry (`outlets.json`) — data, not code

One entry per feed. `priority` 1 = CDX-verified dense (planned & scraped),
2 = moderate/next-in-line (registered, NOT planned), 3 = candidate or documented
dead end. `active_range` clips planned months to the span where the feed is
actually dense in the archive.

**Probe-then-promote discipline (never skip it):**

1. Add the feed at priority 3 with a `candidate — CDX-probe before promotion` note.
2. `plan --probe-only --outlets <names>` → per-year snapshot counts on stderr.
3. Dense → promote to priority 1, clip `active_range` to the dense span, and put
   the density numbers in `notes`. Thin/zero → leave at 3 and record the numbers
   so nobody re-probes it. The registry doubles as the evidence log.
4. `plan --outlets core` (or just `run`) seeds the new chunks; seeding is
   idempotent and additive.

Probing is fault-tolerant per request (an archive.org timeout counts 0 for that
outlet-year and continues). `mode: live` is rejected by the loader — Wayback only.

State as of 2026-07-08: **103 outlets registered, 53 at priority 1** (CNBC ×11,
NYT ×9, WSJ ×4, Economist ×2, BBC ×3, Fox ×3, plus near-daily archives:
TechCrunch, The Verge, Ars Technica, NPR Business, CBS MoneyWatch, STAT News,
MacRumors, 9to5Mac, Cointelegraph, CoinDesk, Business Insider, and clipped spans
for CNN Intl, ABC Money, Forbes ×2, TheStreet, FT, Electrek, Retail Dive,
Nikkei Asia, VentureBeat). Known dead ends (do NOT re-probe): Reuters feedburner,
Guardian RSS (all paths), Barron's, PR Newswire, GlobeNewswire, Defense News.
Sector-skew note for analysis: the basket is tech/crypto/pharma-heavy.

## Ticker attribution (`entities.py` + `ticker_map.csv`) — matching, not interpretation

Headline → ticker(s) by conservative word-boundary alias matching. The default
map is `acquire/news/ticker_map.csv`: **top-1,000 SEC tickers by market cap +
~118 curated headline aliases** (≈1,950 patterns). Regenerate it any time with
`python scripts/build_news_ticker_map.py` (SEC `company_tickers.json`, keyless),
then `retag` + `export`. When the CSV is absent, the curated
104-name `_DEFAULT_ALIASES` in `entities.py` is the fallback. `--ticker-map`
overrides both; resolution lives in `campaign._resolve_ticker_map`.

**Map changed? Re-tag, don't re-scrape:** `retag` walks every stored title,
recomputes the match set, and rewrites the `tickers` column where it changed
(then `export` rebuilds the per-ticker CSV). Same philosophy as the score stage:
tone and tickers are *interpretations* stamped onto an immutable scrape — both
can be upgraded later for free. Idempotent; ~2 min for 25k articles.

## Tone scoring (`tone.py`)

Two backends behind one `(text) -> (tone, confidence)` seam:
`LexiconToneScorer` (Loughran-McDonald-style word counts, stamped free at scrape
time) and `FinbertToneScorer` (`ProsusAI/finbert`, batch pass in the `score`
stage). Exports default to `finbert-else-lexicon`; both columns are kept, plus
`tone_model`, so the corpus is re-scorable. The scorer only ever sees the
headline text. FinBERT-unavailable degrades to *leaving rows unscored* — zeros
are never stamped as real scores.

## Store & exports

- `var/news_campaign/news_articles.duckdb` — `articles` (deduped by
  `sha1(outlet|norm_title)`, earliest publish wins) + `chunks` (the checkpoint).
  **DuckDB is single-writer**: a probe/scrape/retag holds the lock, so don't run
  two verbs concurrently. Studies read the exported CSVs, never the DB.
- `data/news_campaign/news_market_daily.csv` — date, news_tone, confidence,
  n_articles, news_volume (confidence·volume-weighted daily aggregate).
- `data/news_campaign/news_by_ticker_daily.csv` — same per (date, ticker);
  quantli's FileNewsAdapter input.
- `data/news_campaign/coverage.json` — spans, gaps, per-outlet/per-ticker counts.
- All exports go through `store.atomic_write` — consumers never see half a file.

## Downstream studies (`scripts/`)

All leak-safe by construction: news dates map to the *next* trading day,
features are trailing-only, mira runs use `--split-strategy temporal`.

```powershell
# market tone -> SPY forward returns (honest expectation: R² ≈ 0)
& $py scripts\news_return_study.py --news data/news_campaign/news_market_daily.csv --run-mira
# each ticker's own tone -> its own forward returns (pooled panel)
& $py scripts\news_ticker_study.py --news data/news_campaign/news_by_ticker_daily.csv --min-headlines 40 --run-mira
# top-5 CNBC headlines per day study dataset
& $py scripts\news_top5_study.py
```

Replicated findings so far (see mira projects `a5cfbfae`, `19048fdf`,
`fe10db5a`): no tone→return edge at either level (out-of-sample R² ≈ 0);
index-level extreme-negative days are followed by above-baseline 5-day rebounds
(contrarian); single-stock heavy-negative-news days are followed by median
underperformance vs SPY over 5–21 days, with per-ticker *news volume* the
strongest (negative) feature. Means are outlier-skewed — read the medians.

## Gotchas

- Interpreter: Python 3.10-3.12 (the ML stack does not yet support 3.13+).
- Politeness: ≥1.5 s between archive.org requests, exponential backoff, and a
  circuit breaker (3 consecutive chunk failures → polite stop, `throttled: true`
  in the manifest). Isolated chunk failures are normal — `--retry-failed` later.
- A `plan --probe-only` still opens the DB (to write the manifest) and will
  block a concurrent retag/scrape.
- Tests: `tests/test_news_campaign.py`, `tests/test_news_wayback.py` — offline,
  fake Wayback, tmp DuckDB. Run with the 3.12 interpreter.
