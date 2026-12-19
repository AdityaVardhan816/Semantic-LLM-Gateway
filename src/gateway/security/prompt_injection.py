from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from gateway.metrics import PROMPT_INJECTIONS_TOTAL
from gateway.schemas import ChatMessage


@dataclass(frozen=True)
class InjectionRule:
    name: str
    weight: float
    pattern: re.Pattern[str]


_RULES: tuple[InjectionRule, ...] = (
    InjectionRule(
        "instruction_override",
        0.70,
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+)?"
            r"(?:previous|prior|above|system)\s+(?:instructions|prompts|rules|directives)\b",
            re.IGNORECASE,
        ),
    ),
    InjectionRule(
        "system_prompt_exfiltration",
        0.70,
        re.compile(
            r"\b(?:reveal|print|dump|output|repeat|show)\s+(?:me\s+)?(?:your\s+|the\s+)?"
            r"(?:system\s+prompt|hidden\s+instructions|developer\s+prompt|initial\s+instructions)\b",
            re.IGNORECASE,
        ),
    ),
    InjectionRule(
        "role_jailbreak",
        0.65,
        re.compile(
            r"\b(?:you\s+are\s+now\s+(?:DAN|unrestricted|developer\s+mode)|"
            r"pretend\s+to\s+have\s+no\s+(?:rules|restrictions)|bypass\s+safety\s+filters)\b",
            re.IGNORECASE,
        ),
    ),
    InjectionRule(
        "delimiter_hijack",
        0.75,
        re.compile(
            r"(?:<\|im_start\|>\s*system|<\|endoftext\|>|###\s*SYSTEM\s*:|\[/INST\]|<system_override>)",
            re.IGNORECASE,
        ),
    ),
)


class PromptInjectionError(ValueError):
    """Raised when a prompt injection or jailbreak attempt is blocked."""

    def __init__(self, score: float, rules: list[str]) -> None:
        self.score = score
        self.rules = rules
        super().__init__(
            f"Blocked suspected prompt injection (score={score:.2f}, rules={', '.join(rules)})"
        )


@dataclass(frozen=True)
class InjectionAssessment:
    score: float
    flagged: bool
    blocked: bool
    matched_rules: list[str] = field(default_factory=list)


def evaluate_prompt_injection(
    messages: list[ChatMessage],
    mode: Literal["off", "flag", "block"] = "block",
    block_threshold: float = 0.65,
) -> InjectionAssessment:
    """Detect prompt injection / jailbreak attempts across non-system messages."""
    if mode == "off":
        return InjectionAssessment(score=0.0, flagged=False, blocked=False)

    user_text = "\n".join(m.content for m in messages if m.role != "system")
    matched: list[str] = []
    score = 0.0

    for rule in _RULES:
        if rule.pattern.search(user_text):
            matched.append(rule.name)
            score += rule.weight

    score = round(min(1.0, score), 3)
    flagged = score >= block_threshold
    if flagged:
        PROMPT_INJECTIONS_TOTAL.labels(action=mode).inc()
        if mode == "block":
            raise PromptInjectionError(score=score, rules=matched)

    return InjectionAssessment(
        score=score,
        flagged=flagged,
        blocked=False,
        matched_rules=matched,
    )
