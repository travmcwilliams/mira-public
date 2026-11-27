"""Headline tone scoring.

Two backends behind one ``(text) -> (tone in [-1,1], confidence in [0,1])`` seam:

  * ``LexiconToneScorer`` — a Loughran-McDonald-style finance sentiment lexicon.
    Zero dependencies, transparent, deterministic. The default so the backfill runs
    with nothing installed.
  * ``FinbertToneScorer`` — wraps mira's ``core.feature_adapters.make_finbert_tone_adapter``
    (``ProsusAI/finbert``). Higher fidelity; requires ``transformers``+``torch``. Opt-in.

Both are POINT-IN-TIME neutral (they score text, not time), so they never leak.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Protocol

# --- Finance sentiment lexicon (curated Loughran-McDonald subset) ------------
# Not exhaustive — a compact, high-signal core. Extend freely; the scorer is a
# pure count so adding words is safe.

_POSITIVE = {
    "gain", "gains", "gained", "growth", "grow", "grew", "rise", "rises", "rising",
    "rose", "surge", "surged", "soar", "soared", "rally", "rallied", "jump", "jumped",
    "climb", "climbed", "profit", "profits", "profitable", "beat", "beats", "exceeded",
    "exceed", "record", "strong", "strength", "strengthen", "upgrade", "upgraded",
    "outperform", "bullish", "upside", "boom", "boost", "boosted", "recovery",
    "rebound", "rebounded", "expansion", "robust", "optimistic", "optimism", "upbeat",
    "improve", "improved", "improvement", "higher", "advance", "advanced", "positive",
    "breakthrough", "milestone", "dividend", "buyback", "momentum", "tailwind",
    "accelerate", "accelerated", "opportunity", "favorable", "win", "wins", "winning",
    "success", "successful", "gains", "outperformed", "raise", "raised", "topped",
}

_NEGATIVE = {
    "loss", "losses", "decline", "declines", "declined", "decrease", "decreased",
    "weak", "weakness", "downturn", "recession", "deficit", "litigation", "lawsuit",
    "investigation", "fraud", "bankruptcy", "default", "downgrade", "miss", "missed",
    "misses", "plunge", "plunged", "plummet", "plummeted", "slump", "slumped", "fell",
    "falls", "falling", "drop", "dropped", "cut", "cuts", "warn", "warning", "warned",
    "concern", "concerns", "risk", "risks", "volatile", "volatility", "crisis",
    "layoffs", "layoff", "shortfall", "negative", "disappointing", "disappoint",
    "breach", "penalty", "fine", "sanctions", "halt", "halted", "delay", "delayed",
    "worse", "worst", "slowdown", "contraction", "unprofitable", "impairment",
    "writedown", "delinquent", "insolvency", "adverse", "sluggish", "tumble",
    "tumbled", "selloff", "bearish", "underperform", "downside", "uncertainty",
    "distress", "fears", "fear", "slide", "slid", "sink", "sank", "woes", "weaker",
}

# Words that flip the polarity of the NEXT sentiment word within a small window.
_NEGATORS = {"not", "no", "never", "without", "cannot", "n't", "less", "fails",
             "fail", "failed", "lack", "lacks", "avoid", "avoids"}

_TOKEN_RE = re.compile(r"[a-zA-Z']+")


class ToneScorer(Protocol):
    name: str

    def score(self, text: str) -> tuple[float, float]:
        """Return (tone in [-1, 1], confidence in [0, 1])."""
        ...


class LexiconToneScorer:
    """Count positive/negative finance terms, with simple negation handling.

    tone = (pos - neg) / (pos + neg)        (0.0 when no sentiment terms)
    confidence = min(1, (pos + neg) / 3)    (more hits -> more confident)
    """

    name = "lexicon"

    def __init__(self, window: int = 3) -> None:
        self._window = window

    def score(self, text: str) -> tuple[float, float]:
        toks = _TOKEN_RE.findall((text or "").lower())
        if not toks:
            return (0.0, 0.0)
        pos = neg = 0
        neg_flip_until = -1
        for i, tok in enumerate(toks):
            if tok in _NEGATORS:
                neg_flip_until = i + self._window
                continue
            flipped = i <= neg_flip_until
            if tok in _POSITIVE:
                if flipped:
                    neg += 1
                else:
                    pos += 1
            elif tok in _NEGATIVE:
                if flipped:
                    pos += 1
                else:
                    neg += 1
        total = pos + neg
        if total == 0:
            return (0.0, 0.0)
        tone = (pos - neg) / total
        confidence = min(1.0, total / 3.0)
        return (round(tone, 6), round(confidence, 6))


class FinbertToneScorer:
    """Wrap mira's FinBERT adapter. Degrades to confidence 0.0 if transformers absent."""

    name = "finbert"
    _tone_val = {"bullish": 1.0, "neutral": 0.0, "bearish": -1.0}
    _raw_val = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}

    def __init__(self, model_name: str = "ProsusAI/finbert") -> None:
        # Imported lazily and defensively: mira core may not be on the path when
        # this package is used standalone.
        self._model_name = model_name
        self._adapter: Callable[..., tuple[Any, float]] | None
        try:
            from core.feature_adapters import make_finbert_tone_adapter  # noqa: PLC0415
            self._adapter = make_finbert_tone_adapter(model_name)
        except Exception:
            self._adapter = None

    def score(self, text: str) -> tuple[float, float]:
        if self._adapter is None or not (text or "").strip():
            return (0.0, 0.0)
        label, conf = self._adapter("", text)  # (prompt ignored, text)
        return (self._tone_val.get(str(label), 0.0), float(conf))

    # -- batch path (campaign score stage) ------------------------------------
    # The adapter above scores one text per pipeline call; ~100k headlines need
    # real transformer batching. This builds its own pipeline lazily and leaves
    # the single-score path untouched.

    def _batch_pipe(self) -> Any | None:
        if not hasattr(self, "_pipe_cache"):
            try:
                from transformers import pipeline  # noqa: PLC0415  (optional dep)
                self._pipe_cache = pipeline(
                    "sentiment-analysis",
                    model=self._model_name, tokenizer=self._model_name)
            except Exception:
                self._pipe_cache = None
        return self._pipe_cache

    @property
    def batch_available(self) -> bool:
        """True when transformers is importable and the model loads."""
        return self._batch_pipe() is not None

    def score_batch(self, texts: list[str],
                    batch_size: int = 64) -> list[tuple[float, float]]:
        """Score many texts in one batched pipeline pass.

        Degrades like ``score``: if the model is unavailable every entry is
        (0.0, 0.0) — callers that must not persist zeros should check
        ``batch_available`` first.
        """
        pipe = self._batch_pipe()
        if pipe is None:
            return [(0.0, 0.0)] * len(texts)
        clipped = [(t or "")[:512] for t in texts]  # FinBERT context window
        try:
            outs = pipe(clipped, batch_size=batch_size, truncation=True)
        except Exception:
            return [(0.0, 0.0)] * len(texts)
        results: list[tuple[float, float]] = []
        for out in outs:
            label = str(out.get("label", "")).lower()
            results.append((self._raw_val.get(label, 0.0),
                            float(out.get("score", 0.0))))
        return results


def make_tone_scorer(kind: str = "lexicon") -> ToneScorer:
    """Factory: ``'lexicon'`` (default, zero-dep) or ``'finbert'`` (opt-in heavy)."""
    if kind == "finbert":
        return FinbertToneScorer()
    if kind == "lexicon":
        return LexiconToneScorer()
    raise ValueError(f"unknown tone scorer {kind!r} (use 'lexicon' or 'finbert')")


# Convenience for callers that just want a function.
def lexicon_score(text: str) -> tuple[float, float]:
    return LexiconToneScorer().score(text)


_ScoreFn = Callable[[str], "tuple[float, float]"]
