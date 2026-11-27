# Mira

**Multi-source Ingest & Records Analytics.** Mira takes a goal or a dataset, gathers data
(web scraping, registries, uploaded files) into a canonical `records` table, and runs a staged
data-science pipeline over it — profile → clean → feature engineering → feature selection →
data prep → model → evaluate → explain — from a Streamlit GUI or a headless CLI.

It is **offline-first**: no API keys, accounts or network are needed to run the pipeline.
LLM planning (Anthropic or a local Ollama) and keyed web search are optional add-ons.

## Quick start

Requires **Python 3.11 or 3.12**.

```bash
git clone https://github.com/travmcwilliams/mira-public.git mira
cd mira
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -e .
mira demo
```

`mira demo` runs the full pipeline (clean → evaluate) on a bundled housing sample in under a
minute and prints where the project, model and `metrics.json` landed.

Then:

```bash
streamlit run app.py          # the GUI (or launch_mira.bat on Windows)
mira run --data your.csv --suggest-target --through evaluate
mira --help                   # every command
```

Optional extras:

```bash
pip install -e ".[automl]"    # PyCaret / XGBoost / LightGBM / SHAP / profiling (Python 3.11 for PyCaret)
pip install -e ".[dev]"       # pytest, ruff, mypy
playwright install chromium   # only for scraping JavaScript-heavy sites
cp .env.example .env          # only if you want LLM planning or keyed search
```

Without the `automl` extra Mira uses its scikit-learn backend; `metrics.json` records which
backend scored each run (`"backend": "sklearn" | "pycaret"`).

## Bundled sample data

| File | What it is |
|------|------------|
| `data/sample/boston_sample.csv` | 200-row housing regression sample (used by `mira demo`) |
| `data/sample/pizza_sales.csv` | Public pizza-shop sales dataset (orders × items) |
| `data/sample/stock_daily_features.csv` | Daily price-derived features for a small ticker set |
| `data/sample/restaurant_*_synthetic.csv` | **Synthetic** labor and daily-ops data (invented names, seeded RNG — `scripts/make_synthetic_restaurant.py`) for the restaurant dashboards |

## Layout

```
mira/
├── acquire/          # Scraping layer: registry, discovery, news, macro, prediction markets
├── core/             # Projects, pipeline, bridges
├── stages/           # Pipeline stages
├── pages/            # Sources & Records
├── ui/               # Dashboards, pipeline navigator, pre-analysis
├── mira_cli.py       # Headless CLI
└── app.py            # Home
```

## Canonical `records` table

| Column | Purpose |
|--------|---------|
| `record_id` | Stable id from source |
| `entity_name` | Primary label |
| `location_text` | Geo / jurisdiction |
| `primary_value` | Main numeric measure |
| `period` | Time bucket |
| `source_name` / `source_id` | Lineage |
| `region` | Roll-up geography |

## Headless CLI

```powershell
# Scrape a registry source into records
mira acquire --source-id REAL001

# Full pipeline from records through model
mira run --from-records --source-id REAL001 --suggest-target --through model

# Pipeline from a CSV file
mira run --data data/sample/boston_sample.csv --suggest-target --through profile

# Resume / partial run
mira run --project-id abc12345 --from-stage feature_eng --through model
```

## Pre-analysis workbench

Per-column controls before modeling:

- Drop columns
- Impute missing: mean, median, mode, constant
- Feature encoding, date parts, log transforms
- Feature selection methods and thresholds

Settings persist in `project.meta.stage_settings` and are used by the CLI and exported notebooks.

## Pipeline navigator

Each stage has its own card: **settings → save → run**, plus artifacts and last-run summary. Jump between stages from the **Pipeline** section on Home.

## Stock feature panels (500 / ~900 tickers)

Built from a local SQLite market database (`--db`, or `MIRA_MARKET_DB`; default `data/market.db`) of daily prices, top names by average dollar volume:

```powershell
python scripts/build_stock_panel.py --tickers 500
python scripts/build_stock_panel.py --tickers 1000   # uses all ~901 symbols in DB
```

Outputs `data/sample/stock_daily_features_500.csv` (~180MB) and `_1000.csv` (~320MB).
These are gitignored — generate locally. Target: `fwd_ret_5d`. Use **temporal split** + `trade_date` in Data Prep.

## News corpus campaign

Long-run, resumable Wayback scrape of financial-news RSS (103 registered
outlets, 53 promoted) → article-level DuckDB with FinBERT tone + top-1,000-SEC
ticker attribution → daily series CSVs + leak-safe return studies.

```powershell
python scripts\news_campaign.py status --json        # checkpoint state
python scripts\news_campaign.py run --time-budget-s 3000   # one bounded session
```

Full docs: [acquire/news/README.md](acquire/news/README.md).

## Tests

```bash
pip install -e ".[dev]"
python -m pytest tests/ -q
```

## Responsible scraping

Mira's acquisition tools fetch public web pages. You are responsible for complying with each
site's terms of service and robots.txt, and with applicable law. Keep request rates polite
(the news campaign enforces delays, backoff and a circuit breaker), and do not use Mira to
collect personal data.

## License

MIT — see [LICENSE](LICENSE).
