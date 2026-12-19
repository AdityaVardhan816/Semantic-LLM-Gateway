from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Literal

from gateway.metrics import PII_DETECTIONS_TOTAL
from gateway.schemas import ChatMessage


@dataclass(frozen=True)
class PIIPattern:
    entity_type: str
    regex: re.Pattern[str]
    replacement: str


_PATTERNS: tuple[PIIPattern, ...] = (
    PIIPattern(
        "OPENAI_API_KEY",
        re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b"),
        "[REDACTED_API_KEY]",
    ),
    PIIPattern(
        "AWS_ACCESS_KEY",
        re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
        "[REDACTED_AWS_KEY]",
    ),
    PIIPattern(
        "BEARER_JWT",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
        "[REDACTED_JWT]",
    ),
    PIIPattern(
        "EMAIL",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    PIIPattern(
        "SSN",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "[REDACTED_SSN]",
    ),
    PIIPattern(
        "CREDIT_CARD",
        re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
        "[REDACTED_CARD]",
    ),
)

_HIGH_ENTROPY_CONTEXT = re.compile(
    r"(?i)(?:api[_-]?key|secret|token|password|bearer|auth)\s*[:=]\s*['\"]?([A-Za-z0-9+/=_-]{24,})['\"]?"
)


class PIIDetectedError(ValueError):
    """Raised when PII/secrets are found and guard mode is 'block'."""

    def __init__(self, findings: list[str]) -> None:
        self.findings = findings
        super().__init__(f"Blocked prompt containing sensitive entities: {', '.join(findings)}")


@dataclass
class GuardResult:
    messages: list[ChatMessage]
    redacted_count: int = 0
    detected_types: list[str] = field(default_factory=list)


def shannon_entropy(text: str) -> float:
    """Compute Shannon entropy in bits per character."""
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _luhn_valid(digits: str) -> bool:
    """Validate credit-card digit string via Luhn checksum to minimize false positives."""
    if not 13 <= len(digits) <= 16:
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def inspect_and_sanitize_messages(
    messages: list[ChatMessage],
    mode: Literal["off", "redact", "block"] = "redact",
    entropy_threshold: float = 4.2,
) -> GuardResult:
    """Inspect messages for PII, known secrets, and high-entropy credentials."""
    if mode == "off":
        return GuardResult(messages=messages)

    detected_types: list[str] = []
    total_hits = 0
    sanitized: list[ChatMessage] = []

    for msg in messages:
        content = msg.content
        for pattern in _PATTERNS:
            matches = list(pattern.regex.finditer(content))
            if not matches:
                continue

            valid_spans: list[tuple[int, int]] = []
            for m in matches:
                if pattern.entity_type == "CREDIT_CARD":
                    digits = re.sub(r"\D", "", m.group(0))
                    if not _luhn_valid(digits):
                        continue
                valid_spans.append(m.span())

            if not valid_spans:
                continue

            detected_types.append(pattern.entity_type)
            total_hits += len(valid_spans)
            PII_DETECTIONS_TOTAL.labels(entity_type=pattern.entity_type, action=mode).inc(
                len(valid_spans)
            )

            if mode == "redact":
                parts: list[str] = []
                last_end = 0
                for start, end in valid_spans:
                    parts.append(content[last_end:start])
                    parts.append(pattern.replacement)
                    last_end = end
                parts.append(content[last_end:])
                content = "".join(parts)

        # High-entropy secret scan in credential assignment contexts
        entropy_matches = list(_HIGH_ENTROPY_CONTEXT.finditer(content))
        high_entropy_spans: list[tuple[int, int]] = []
        for em in entropy_matches:
            candidate = em.group(1)
            if (
                not candidate.startswith("[REDACTED")
                and shannon_entropy(candidate) >= entropy_threshold
            ):
                high_entropy_spans.append(em.span(1))

        if high_entropy_spans:
            detected_types.append("HIGH_ENTROPY_SECRET")
            total_hits += len(high_entropy_spans)
            PII_DETECTIONS_TOTAL.labels(
                entity_type="HIGH_ENTROPY_SECRET", action=mode
            ).inc(len(high_entropy_spans))
            if mode == "redact":
                parts = []
                last_end = 0
                for start, end in high_entropy_spans:
                    parts.append(content[last_end:start])
                    parts.append("[REDACTED_SECRET]")
                    last_end = end
                parts.append(content[last_end:])
                content = "".join(parts)

        sanitized.append(ChatMessage(role=msg.role, content=content))

    if mode == "block" and total_hits > 0:
        raise PIIDetectedError(sorted(set(detected_types)))

    return GuardResult(
        messages=sanitized,
        redacted_count=total_hits if mode == "redact" else 0,
        detected_types=sorted(set(detected_types)),
    )
