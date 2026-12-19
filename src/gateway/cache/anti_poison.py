from __future__ import annotations

import re
from dataclasses import dataclass

_TECH_ALIASES: dict[str, str] = {
    "python": "python",
    "py": "python",
    "rust": "rust",
    "golang": "go",
    "java": "java",
    "javascript": "javascript",
    "js": "javascript",
    "typescript": "typescript",
    "ts": "typescript",
    "c++": "cpp",
    "cpp": "cpp",
    "csharp": "csharp",
    "c#": "csharp",
    "postgres": "postgresql",
    "postgresql": "postgresql",
    "mysql": "mysql",
    "sqlite": "sqlite",
    "mongodb": "mongodb",
    "redis": "redis",
    "kafka": "kafka",
    "rabbitmq": "rabbitmq",
    "docker": "docker",
    "kubernetes": "kubernetes",
    "k8s": "kubernetes",
    "aws": "aws",
    "gcp": "gcp",
    "azure": "azure",
    "pytorch": "pytorch",
    "tensorflow": "tensorflow",
    "fastapi": "fastapi",
    "flask": "flask",
    "django": "django",
    "react": "react",
    "vue": "vue",
    "tcp": "tcp",
    "udp": "udp",
    "http": "http",
    "grpc": "grpc",
    "graphql": "graphql",
    "celsius": "celsius",
    "fahrenheit": "fahrenheit",
    "kelvin": "kelvin",
}

_NEGATION_TOKENS = frozenset(
    {
        "not",
        "no",
        "never",
        "without",
        "except",
        "avoid",
        "exclude",
        "excluding",
        "don't",
        "dont",
        "cannot",
        "can't",
        "cant",
        "neither",
        "nor",
        "disable",
    }
)

_COMMON_CAPITALIZED_NON_ENTITIES = frozenset(
    {
        "what",
        "how",
        "why",
        "when",
        "where",
        "who",
        "which",
        "tell",
        "explain",
        "define",
        "describe",
        "compare",
        "contrast",
        "write",
        "create",
        "build",
        "convert",
        "summarize",
        "list",
        "give",
        "show",
        "prove",
        "derive",
        "debug",
        "optimize",
        "architect",
        "analyze",
        "the",
        "a",
        "an",
        "is",
        "are",
        "do",
        "does",
        "can",
        "could",
        "would",
        "should",
        "please",
        "in",
        "on",
        "for",
        "of",
        "to",
        "vs",
        "i",
    }
)

_NUMBER_RE = re.compile(r"(?<![a-zA-Z0-9_])[-+]?\d+(?:\.\d+)?(?![a-zA-Z0-9_])")
_WORD_RE = re.compile(r"[A-Za-z0-9_#+'.-]+")


@dataclass(frozen=True)
class SlotSignature:
    numbers: frozenset[str]
    negations: frozenset[str]
    tech_nouns: frozenset[str]
    proper_entities: frozenset[str]


@dataclass(frozen=True)
class AntiPoisonDecision:
    is_equivalent: bool
    rejection_reason: str | None = None


def extract_slot_signature(text: str) -> SlotSignature:
    """Extract semantic-invariance slots whose swaps invalidate cached responses."""
    numbers = frozenset(_NUMBER_RE.findall(text))
    tokens = _WORD_RE.findall(text)

    negations: set[str] = set()
    tech_nouns: set[str] = set()
    proper_entities: set[str] = set()

    for raw in tokens:
        cleaned = raw.strip(".,?!:;\"'()[]{}")
        if not cleaned:
            continue
        low = cleaned.lower()

        if low in _NEGATION_TOKENS:
            negations.add(low)

        if low in _TECH_ALIASES:
            tech_nouns.add(_TECH_ALIASES[low])
            continue

        # Detect mid-sentence proper nouns / brand or geo entities (France vs Germany, Stripe vs Adyen)
        if (
            len(cleaned) >= 2
            and cleaned[0].isupper()
            and not cleaned.isupper()
            and low not in _COMMON_CAPITALIZED_NON_ENTITIES
        ):
            proper_entities.add(low)

    return SlotSignature(
        numbers=numbers,
        negations=frozenset(negations),
        tech_nouns=frozenset(tech_nouns),
        proper_entities=frozenset(proper_entities),
    )


def verify_semantic_equivalence(query_text: str, cached_text: str) -> AntiPoisonDecision:
    """Reject false semantic hits caused by swapped numbers, entities, languages, or negations."""
    q_sig = extract_slot_signature(query_text)
    c_sig = extract_slot_signature(cached_text)

    if q_sig.numbers != c_sig.numbers:
        return AntiPoisonDecision(False, "numeric_literal_mismatch")

    if bool(q_sig.negations) != bool(c_sig.negations) or q_sig.negations != c_sig.negations:
        return AntiPoisonDecision(False, "negation_polarity_mismatch")

    if q_sig.tech_nouns != c_sig.tech_nouns:
        return AntiPoisonDecision(False, "tech_stack_mismatch")

    if q_sig.proper_entities != c_sig.proper_entities:
        return AntiPoisonDecision(False, "named_entity_mismatch")

    return AntiPoisonDecision(True, None)
