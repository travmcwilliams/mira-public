# Contributing to DSI Platform

Thanks for your interest in contributing! This document covers how to get set
up, the conventions this codebase follows, and what CI expects before a change
can merge.

## Getting started

```bash
# 1. Fork & clone
git clone https://github.com/<you>/mira.git
cd mira/acquire

# 2. Create a virtual environment (Python 3.10+, 3.11/3.12 preferred)
python -m venv .venv
# Windows:  .\.venv\Scripts\Activate.ps1
# Linux/macOS:  source .venv/bin/activate

# 3. Install dependencies (use requirements_vm.txt on a Linux/VM target)
pip install -r requirements.txt

# 4. (Optional) point the app at a local DB
export APP_PROJECT_ROOT="$(pwd)"
export APP_DB_PATH="$(pwd)/db/app.duckdb"

# 5. Run the end-to-end demo
python scripts/run_demo_ingest.py
```

See `README.md` for the full quick start and `ENVIRONMENT.md` for environment
details. `SESSION_START.md` documents the VM operational protocol.

## Development workflow

1. Create a branch off `main`: `git checkout -b feat/short-description`.
2. Make your change. Keep commits focused and write clear messages.
3. Run the linter locally (see below) and fix anything it reports.
4. Open a pull request against `main`. CI must be green to merge.

## Linting

CI runs [Ruff](https://docs.astral.sh/ruff/) on every push and pull request via
`.github/workflows/lint.yml`. Run the same checks locally before pushing:

```bash
pip install ruff
ruff check .          # lint
ruff check --fix .    # auto-fix what's fixable
```

Ruff is configured in `pyproject.toml`. A few conventions are encoded there:

- **`E402` is ignored.** Modules deliberately set up `sys.path` (and sometimes
  environment variables) before importing internal packages, so internal
  imports legitimately appear below that setup. Follow the existing pattern:

  ```python
  from pathlib import Path
  import sys
  ROOT = Path(__file__).resolve().parents[1]
  if str(ROOT) not in sys.path:
      sys.path.insert(0, str(ROOT))
  from utils.db import get_db   # internal imports go here
  ```

- **`__init__.py` re-exports are exempt from `F401`.** Package `__init__.py`
  files re-export their public API; unused-import warnings there are expected.
- **Line length (`E501`) is not enforced**, but keep lines reasonable.

## Conventions

- **Python 3.10+** syntax. The VM targets 3.11/3.12.
- **Database:** DuckDB. The DB binary (`db/app.duckdb`) is **not** committed —
  it is rebuilt locally with `python scripts/rebuild_db.py`.
- **Secrets:** never commit credentials. Copy `.env.template` to `.env` (which
  is gitignored) and read values through `utils/secrets.py`. See spec §8.
- **Data:** raw scraped data under `data/raw/` is gitignored (except the tiny
  demo file). Don't commit large CSV/XLSX/ZIP artifacts.
- Agents live in `agents/`, crawlers in `crawlers/`, shared helpers in
  `utils/`, operational scripts in `scripts/`, and the Streamlit GUI in `gui/`.

## Pull request checklist

- [ ] `ruff check .` passes locally.
- [ ] No secrets, DB binaries, `.venv/`, or large data files are staged.
- [ ] New modules follow the `sys.path` setup pattern where they need it.
- [ ] Commit messages are clear and the branch is up to date with `main`.

## License

By contributing, you agree that your contributions will be licensed under the
project's [MIT License](LICENSE).
