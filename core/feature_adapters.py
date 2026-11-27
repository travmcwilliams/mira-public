"""Tier 4-5 probabilistic adapters for the OMLi Sensor (EXPLORE).

OMLi's ``omli.features.extract.extract_probabilistic`` stays model-free (Primitive 1) and
takes injected adapters — the "meat" in the gate sandwich (Primitive 2). This module builds
mira-side adapters and hands them to ``core.feature_bridge.sense_source(adapters=...)``.

Adapter call conventions (fixed by OMLi):
  * ``llm``:            ``adapter(prompt, text) -> (value, confidence)``
  * ``ner`` / ``embedding``: ``adapter(text) -> (value, confidence)``

Contract for robustness: an adapter MUST NOT raise — OMLi calls it without a guard, so a
raising adapter crashes the whole sense pass. On any model/parse failure an adapter returns
confidence ``0.0``, which the post-gate compares against the catalog ``min_confidence`` and
drops (never silently trust a failed/low-confidence extraction).
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from typing import Any, Callable

from core import llm

# An OMLi probabilistic adapter: llm takes (prompt, text); others take (text,).
Adapter = Callable[..., "tuple[Any, float]"]


# --- LLM adapters -----------------------------------------------------------

def _extract_json_obj(raw: str) -> dict | None:
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except (ValueError, TypeError):
        return None


def make_llm_categorical_adapter(
    labels: tuple[str, ...],
    *,
    provider: str = "offline",
    model: str | None = None,
    max_chars: int = 6000,
) -> Adapter:
    """Adapter for an ``llm`` categorical feature (e.g. news_tone: bullish|neutral|bearish).

    Asks the model to return strict JSON ``{"label", "confidence"}``. Falls back to a keyword
    scan of the model's prose (lower confidence), then to confidence 0.0 (dropped by the gate).
    """
    label_list = ", ".join(labels)

    def adapter(prompt: str, text: str) -> tuple[Any, float]:
        instruction = (
            f"{prompt}\n"
            f"Allowed labels: {label_list}.\n"
            'Respond with STRICT JSON only: {"label": <one allowed label>, '
            '"confidence": <float 0..1>}. No prose.\n\n'
            f"DOCUMENT:\n{text[:max_chars]}\n"
        )
        try:
            raw = llm.generate(instruction, provider=provider, model=model)
        except Exception:
            return (labels[0], 0.0)  # no model available -> gate drops it
        obj = _extract_json_obj(raw)
        if obj and str(obj.get("label")) in labels:
            try:
                conf = float(obj.get("confidence", 0.0))
            except (TypeError, ValueError):
                conf = 0.0
            return (str(obj["label"]), max(0.0, min(1.0, conf)))
        # Fallback: did the model name a label anywhere in its text?
        low = raw.lower()
        for lab in labels:
            if lab.lower() in low:
                return (lab, 0.5)
        return (labels[0], 0.0)

    return adapter


def make_llm_text_adapter(
    *,
    provider: str = "offline",
    model: str | None = None,
    confidence: float = 0.75,
    max_chars: int = 6000,
) -> Adapter:
    """Adapter for an ``llm`` free-text feature (e.g. claim_summary).

    A non-empty model response is returned at the given (fixed) confidence — text-generation
    has no natural calibrated confidence, so we declare one and let the catalog's
    ``min_confidence`` decide. An empty/failed response yields confidence 0.0 (dropped).
    """
    def adapter(prompt: str, text: str) -> tuple[Any, float]:
        instruction = f"{prompt}\n\nDOCUMENT:\n{text[:max_chars]}\n"
        try:
            raw = llm.generate(instruction, provider=provider, model=model)
        except Exception:
            return ("", 0.0)
        raw = (raw or "").strip()
        return (raw, confidence if raw else 0.0)

    return adapter


# --- FinBERT tone adapter (the production-aligned sentiment model) ----------

def make_finbert_tone_adapter(model_name: str = "ProsusAI/finbert") -> Adapter:
    """Adapter for ``news_tone`` backed by FinBERT — the same family the trader's
    FNSPID pipeline uses. Uses ``ProsusAI/finbert`` (finbert-tone is broken on
    transformers 5: no ``model_type``). Maps positive/negative/neutral -> bullish/bearish/
    neutral. If transformers/torch isn't installed, every call returns confidence 0.0 so the
    gate drops the feature rather than crashing.
    """
    _pipe: dict[str, Any] = {}
    _tone_map = {"positive": "bullish", "negative": "bearish", "neutral": "neutral"}

    def _load() -> Any:
        if "p" not in _pipe:
            try:
                from transformers import pipeline  # noqa: PLC0415  (optional dep)
                _pipe["p"] = pipeline("sentiment-analysis", model=model_name, tokenizer=model_name)
            except Exception:
                _pipe["p"] = None
        return _pipe["p"]

    def adapter(prompt: str, text: str) -> tuple[Any, float]:  # prompt ignored (model, not prompted)
        pipe = _load()
        if pipe is None or not text.strip():
            return ("neutral", 0.0)
        try:
            out = pipe(text[:512])[0]  # FinBERT context window
        except Exception:
            return ("neutral", 0.0)
        label = _tone_map.get(str(out.get("label", "")).lower(), "neutral")
        return (label, float(out.get("score", 0.0)))

    return adapter


# --- Embedding adapter ------------------------------------------------------

def make_embedding_adapter(*, dim: int = 64) -> Adapter:
    """Deterministic bag-of-token-hashes embedding (offline placeholder for Tier 5).

    Real deployments should swap a sentence-transformer here; this keeps the embedding path
    runnable and reproducible without a model download. Returns a JSON payload at confidence
    1.0 (embeddings aren't thresholded — the catalog sets min_confidence 1.0).
    """
    def adapter(text: str) -> tuple[Any, float]:
        vec = [0.0] * dim
        for tok in re.findall(r"[a-zA-Z]{2,}", (text or "").lower()):
            h = hashlib.sha1(tok.encode("utf-8")).digest()
            idx = struct.unpack(">I", h[:4])[0] % dim
            vec[idx] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        vec = [round(v / norm, 6) for v in vec]
        return ({"dim": dim, "vector": vec}, 1.0)

    return adapter


# --- Stub adapter (tests / wiring checks) -----------------------------------

def make_echo_adapter(value: Any, confidence: float = 1.0) -> Adapter:
    """A fixed-output adapter that ignores its input. Works for both call conventions
    (llm's (prompt, text) and ner/embedding's (text,)) — handy for testing the gate."""
    def adapter(*_args: Any) -> tuple[Any, float]:
        return (value, confidence)
    return adapter


# --- Assembly ---------------------------------------------------------------

def build_adapters(
    *,
    provider: str = "offline",
    model: str | None = None,
    use_finbert: bool = False,
    tone_labels: tuple[str, ...] = ("bullish", "neutral", "bearish"),
    include_embedding: bool = True,
) -> dict[str, Adapter]:
    """Assemble the adapter map for the datacenter_battery catalog's Tier 4-5 features.

    Keys are ``feature_key``s (OMLi prefers a feature-specific adapter over a method-wide one,
    since e.g. news_tone and claim_summary are both ``llm`` but not interchangeable).
    """
    adapters: dict[str, Adapter] = {
        "news_tone": (
            make_finbert_tone_adapter() if use_finbert
            else make_llm_categorical_adapter(tone_labels, provider=provider, model=model)
        ),
        "claim_summary": make_llm_text_adapter(provider=provider, model=model),
    }
    if include_embedding:
        adapters["doc_embedding"] = make_embedding_adapter()
    return adapters
