"""Bridge between mira and the OMLi tiered feature store (``omli/features/``).

The feature store is OMLi shared core, not mira's — mira does not re-implement it
(Primitive 1: the core/pack seam). mira participates from *both* ends, and each end
crosses through a **durable artifact**, never an ad-hoc import of another project's
internals:

  * Sensor source (mira -> OMLi): mira's acquire layer fetches a source document;
    ``sense_source`` hands it to ``omli.features.sensor.sense`` as a *document*, and
    the OMLi Sensor decomposes it into provenance-stamped, confidence-scored
    ``FeatureRow``s in the (append-only, hash-idempotent) OMLi FeatureStore.

  * Consumer (OMLi -> mira): the store materializes to a **wide vector** table; mira
    reads that table (CSV, or the store's JSONL directly) and runs it through the
    standard AutoML pipeline. Per mira's leak-safety guardrail this defaults to a
    **temporal** split.

The OMLi hub is resolved explicitly (env ``OMLI_ROOT`` / ``AIMLI_OMLI_ROOT``, then the
registered hub path) rather than via an ambient ``import omli`` — there can be more than
one omli checkout on ``sys.path`` and only the hub is authoritative.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

# --- OMLi hub resolution ----------------------------------------------------

# Candidate hub location when no env var pins one: a sibling checkout next to mira.
_HUB_FALLBACKS = (Path(__file__).resolve().parents[2] / "OMLi",)


def resolve_omli_root() -> Path:
    """Locate the OMLi hub checkout (the one that owns ``omli/features``)."""
    for env in ("OMLI_ROOT", "AIMLI_OMLI_ROOT"):
        val = os.environ.get(env)
        if val and (Path(val) / "omli" / "features").is_dir():
            return Path(val)
    for cand in _HUB_FALLBACKS:
        if (cand / "omli" / "features").is_dir():
            return cand
    raise RuntimeError(
        "OMLi hub not found. Set OMLI_ROOT to the checkout that contains omli/features/."
    )


def _ensure_omli_on_path() -> Path:
    """Put the OMLi hub on ``sys.path`` (front) so ``import omli.features`` resolves."""
    root = resolve_omli_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _content_hash(content: str | bytes) -> str:
    """Stable content hash — the idempotency key the OMLi store dedups on."""
    if isinstance(content, str):
        content = content.encode("utf-8")
    return "sha256:" + hashlib.sha256(content).hexdigest()


# --- Direction 1: mira acquire -> OMLi Sensor -------------------------------


def build_document(
    *,
    source_id: str,
    content: str,
    source_uri: str | None = None,
    fetched_at: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Shape a fetched source into the ``document`` dict the OMLi Sensor expects.

    ``source_hash`` is derived from ``content`` so a re-fetch of unchanged content is a
    no-op in the store, and a changed fetch becomes a new ``source_version``.
    """
    return {
        "source_id": source_id,
        "source_uri": source_uri or source_id,
        "source_hash": _content_hash(content),
        "fetched_at": fetched_at or _now_iso(),
        "text": content,
        "metadata": metadata or {},
    }


def _fetch_source_document(source_id: str) -> dict[str, Any]:
    """Fetch a registry source's content via the acquire fetcher -> document dict."""
    from core.acquire_bridge import ensure_acquire_env, load_registry

    ensure_acquire_env()
    from utils.fetcher import fetch_content  # noqa: PLC0415  (acquire pkg, path-injected)

    reg = load_registry()
    src = next((s for s in reg.get("sources", []) if s.get("source_id") == source_id), None)
    if src is None:
        raise ValueError(f"source_id {source_id!r} not in registry")

    url = src.get("source_url")
    if not url:
        raise ValueError(f"source_id {source_id!r} has no source_url to fetch")
    content = fetch_content(url, source_id=source_id)
    if not content:
        raise RuntimeError(f"fetch returned no content for {source_id!r} ({url})")

    return build_document(
        source_id=source_id,
        content=content,
        source_uri=url,
        metadata={
            "source_name": src.get("source_name"),
            "region": src.get("region"),
            "scraper_type": src.get("scraper_type"),
        },
    )


def sense_source(
    *,
    doc_type: str,
    catalog_path: str | Path,
    source_id: str | None = None,
    content: str | None = None,
    source_uri: str | None = None,
    store_path: str | Path | None = None,
    sensitivity_tags: tuple[str, ...] = (),
    promote_to: Any | None = None,
    adapters: dict[str, Any] | None = None,
    model_version: str | None = None,
) -> dict[str, Any]:
    """Run one source through the OMLi gated Sensor and return a summary.

    Provide either ``source_id`` (fetched via acquire) or explicit ``content``. Tier 4-5
    (LLM/NER/embedding) runs only when ``adapters`` are supplied — otherwise the LLM gate
    is recorded but not spent (Tier 4-5 is EXPLORE).
    """
    if not content and not source_id:
        raise ValueError("sense_source needs either source_id or content")

    _ensure_omli_on_path()
    from omli.features.catalog import load_catalog  # noqa: PLC0415
    from omli.features.sensor import sense  # noqa: PLC0415
    from omli.features.store import FeatureStore  # noqa: PLC0415

    if content is not None:
        document = build_document(
            source_id=source_id or _content_hash(content)[:16],
            content=content,
            source_uri=source_uri,
        )
    else:
        document = _fetch_source_document(source_id)  # type: ignore[arg-type]

    catalog = load_catalog(catalog_path)
    store = FeatureStore(path=Path(store_path) if store_path else None)

    result = sense(
        document,
        catalog,
        store,
        doc_type=doc_type,
        sensitivity_tags=sensitivity_tags,
        promote_to=promote_to,
        adapters=adapters,
        model_version=model_version,
    )

    return {
        "status": result.status,
        "reason": result.reason,
        "source_id": document["source_id"],
        "source_hash": document["source_hash"],
        "doc_type": doc_type,
        "n_features": len(result.rows),
        "feature_keys": [r.feature_key for r in result.rows],
        "llm_gate_open": result.llm_gate_open,
        "canonical_input_id": result.canonical_input_id,
        "store_path": str(store_path) if store_path else None,
    }


# --- Direction 2: OMLi materialized vectors -> mira AutoML ------------------


def _feature_value(row: dict[str, Any]) -> Any:
    """Mirror omli.features.materialize._value: numeric -> categorical -> text -> json."""
    for key in ("value_numeric", "value_categorical", "value_text"):
        if row.get(key) is not None:
            return row[key]
    return row.get("value_json")


def wide_from_store_jsonl(jsonl_path: str | Path, *, index_by: str = "source_id") -> pd.DataFrame:
    """Pivot a persisted FeatureStore JSONL into a wide vector table.

    Faithful to ``omli.features.materialize.materialize_wide``: one row per index value,
    columns are ``feature_key``s, and for each (index, feature_key) the **latest**
    ``source_version`` wins — so the wide view reflects current knowledge without ever
    mutating history. Works off the durable artifact, so mira stays usable even when the
    OMLi package isn't importable.
    """
    if index_by not in ("source_id", "source_uri"):
        raise ValueError("index_by must be 'source_id' or 'source_uri'")

    best: dict[tuple[str, str], dict[str, Any]] = {}
    with Path(jsonl_path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            prov = row.get("provenance", {})
            idx = prov.get(index_by)
            key = (idx, row.get("feature_key"))
            cur = best.get(key)
            if cur is None or prov.get("source_version", 0) > cur["provenance"].get("source_version", 0):
                best[key] = row

    wide: dict[str, dict[str, Any]] = {}
    for (idx, feature_key), row in best.items():
        wide.setdefault(idx, {index_by: idx})[feature_key] = _feature_value(row)
    return pd.DataFrame(list(wide.values()))


def _load_wide_vectors(source: str | Path, *, index_by: str = "source_id") -> pd.DataFrame:
    """Load a wide vector table from either a materialized CSV or a store JSONL."""
    path = Path(source)
    if path.suffix.lower() in (".jsonl", ".ndjson"):
        return wide_from_store_jsonl(path, index_by=index_by)
    return pd.read_csv(path)


def train_from_feature_vectors(
    source: str | Path,
    *,
    target_column: str,
    task_type: str = "regression",
    split_strategy: str = "temporal",
    time_column: str | None = None,
    index_by: str = "source_id",
    project_name: str | None = None,
    through: str = "model",
) -> dict[str, Any]:
    """Materialized OMLi feature vectors -> a mira AutoML run.

    Delivers the platform backlog item "materialize wide -> a mira AutoML run". Defaults
    to a **temporal** split to honor mira's leak-safety guardrail (random splits inflate
    forward-return R2); pass ``split_strategy='random'`` only for non-temporal targets.
    """
    from core.data_loader import detect_schema  # noqa: PLC0415
    from core.ingest import ingest_dataframe  # noqa: PLC0415
    from core.pipeline import Pipeline  # noqa: PLC0415
    from core.project import Project  # noqa: PLC0415
    from core.stage_settings import save_stage_settings  # noqa: PLC0415

    df = _load_wide_vectors(source, index_by=index_by)
    if df.empty:
        raise ValueError(f"no feature vectors materialized from {source}")
    if target_column not in df.columns:
        raise ValueError(
            f"target_column {target_column!r} not in materialized columns: {list(df.columns)}"
        )

    project = Project.create(
        name=project_name or f"features:{Path(source).stem}"[:60], task_type=task_type
    )
    ingest_dataframe(project, df, source_name=f"omli_features:{Path(source).name}", auto_profile=False)

    project.meta["schema"] = detect_schema(df)
    project.meta["task_type"] = task_type
    project.meta["target_column"] = target_column
    project.meta["data_origin"] = "omli_feature_store"
    project.save_meta()

    dp_settings: dict[str, Any] = {"split_strategy": split_strategy}
    if time_column:
        dp_settings["time_column"] = time_column
    save_stage_settings(project, "data_prep", dp_settings)

    pipeline = Pipeline(project)
    results = pipeline.run_all(until=through)
    last = results[-1] if results else None

    return {
        "project_id": project.id,
        "rows": int(len(df)),
        "columns": list(df.columns),
        "target_column": target_column,
        "task_type": task_type,
        "split_strategy": split_strategy,
        "completed_stages": project.meta.get("completed_stages", []),
        "final_stage_status": getattr(last, "status", None),
        "final_stage_error": getattr(last, "error", None),
        "project_root": str(project.root.resolve()),
    }
