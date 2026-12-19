from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np

from gateway.schemas import ChatMessage

_CODE_OR_FORMAL_PATTERN = re.compile(
    r"(```|def\s+\w+|class\s+\w+|SELECT\s+.+\s+FROM|async\s+def|=>|\bimport\s+\w+|\btraceback\b|\bO\([^)]+\))",
    re.IGNORECASE,
)

_REASONING_KEYWORDS = (
    "architect",
    "architecture",
    "compare",
    "contrast",
    "derive",
    "prove",
    "trade-off",
    "tradeoff",
    "debug",
    "refactor",
    "optimize",
    "time complexity",
    "space complexity",
    "distributed",
    "consensus",
    "step-by-step",
    "step by step",
    "analyze",
    "evaluate",
    "root cause",
    "concurrency",
    "deadlock",
    "theorem",
    "threat model",
    "fencing",
)

_CONSTRAINT_KEYWORDS = (
    "json schema",
    "strictly",
    "edge cases",
    "must include",
    "without using",
    "constraints",
    "invariant",
    "invariants",
    "proof",
    "mathematical",
    "failure modes",
)


@dataclass(frozen=True)
class ComplexityAssessment:
    score: float
    recommended_tier: Literal["fast", "frontier"]
    backend: str = "heuristic"
    signals: dict[str, float] = field(default_factory=dict)


def extract_structural_features(messages: list[ChatMessage]) -> np.ndarray:
    """Extract 7 interpretable numeric complexity features for heuristic & ML scoring."""
    full_text = "\n".join(m.content for m in messages)
    lowered = full_text.lower()
    word_count = len(full_text.split())

    length_score = min(1.0, word_count / 280.0)
    code_hits = len(_CODE_OR_FORMAL_PATTERN.findall(full_text))
    code_score = min(1.0, code_hits * 0.45)
    reasoning_hits = sum(1 for kw in _REASONING_KEYWORDS if kw in lowered)
    reasoning_score = min(1.0, reasoning_hits * 0.30)
    constraint_hits = sum(1 for kw in _CONSTRAINT_KEYWORDS if kw in lowered)
    constraint_score = min(1.0, constraint_hits * 0.35)
    turn_score = min(1.0, max(0, len(messages) - 1) / 6.0)
    math_density = min(1.0, len(re.findall(r"[=<>+\-*/^]|O\(", full_text)) / 10.0)
    multi_clause = min(1.0, (full_text.count(",") + full_text.count(";")) / 8.0)

    return np.array(
        [
            length_score,
            code_score,
            reasoning_score,
            constraint_score,
            turn_score,
            math_density,
            multi_clause,
        ],
        dtype=np.float32,
    )


def score_prompt_complexity(
    messages: list[ChatMessage],
    threshold: float = 0.48,
) -> ComplexityAssessment:
    """Deterministic heuristic scorer (used as fallback or baseline)."""
    feats = extract_structural_features(messages)
    length_score, code_score, reasoning_score, constraint_score, turn_score = (
        float(feats[0]),
        float(feats[1]),
        float(feats[2]),
        float(feats[3]),
        float(feats[4]),
    )

    weighted = (
        0.20 * length_score
        + 0.28 * code_score
        + 0.35 * reasoning_score
        + 0.12 * constraint_score
        + 0.05 * turn_score
    )
    if reasoning_score >= 0.85 and (constraint_score >= 0.35 or code_score >= 0.4):
        weighted = max(weighted, 0.58)
    score = round(min(1.0, max(0.0, weighted)), 4)
    tier: Literal["fast", "frontier"] = "frontier" if score >= threshold else "fast"

    return ComplexityAssessment(
        score=score,
        recommended_tier=tier,
        backend="heuristic",
        signals={
            "length": round(length_score, 3),
            "code": round(code_score, 3),
            "reasoning": round(reasoning_score, 3),
            "constraints": round(constraint_score, 3),
            "turns": round(turn_score, 3),
        },
    )


class HybridMLComplexityScorer:
    """Calibrated ML complexity classifier combining TF-IDF n-grams + structural features."""

    def __init__(self, artifact_path: str | Path | None = None) -> None:
        self._bundle: dict[str, Any] | None = None
        if artifact_path is not None:
            p = Path(artifact_path)
            if p.exists():
                self._bundle = joblib.load(p)

    @property
    def is_ml_loaded(self) -> bool:
        return self._bundle is not None

    def score(
        self,
        messages: list[ChatMessage],
        threshold: float = 0.48,
        mode: Literal["hybrid_ml", "heuristic"] = "hybrid_ml",
    ) -> ComplexityAssessment:
        heuristic = score_prompt_complexity(messages, threshold=threshold)
        if mode == "heuristic" or self._bundle is None:
            return heuristic

        full_text = "\n".join(m.content for m in messages)
        tfidf_mat = self._bundle["tfidf"].transform([full_text]).toarray()
        struct = extract_structural_features(messages).reshape(1, -1)
        struct_scaled = self._bundle["scaler"].transform(struct)
        features = np.hstack([tfidf_mat, struct_scaled]).astype(np.float32)

        ml_prob = float(self._bundle["model"].predict_proba(features)[0, 1])
        # Blend calibrated ML probability with structural guardrail for unseen code blocks
        blended = round(min(1.0, max(0.0, 0.75 * ml_prob + 0.25 * heuristic.score)), 4)
        tier: Literal["fast", "frontier"] = "frontier" if blended >= threshold else "fast"
        return ComplexityAssessment(
            score=blended,
            recommended_tier=tier,
            backend=str(self._bundle.get("version", "ml_calibrated")),
            signals={
                **heuristic.signals,
                "ml_prob": round(ml_prob, 4),
                "heuristic": heuristic.score,
            },
        )
