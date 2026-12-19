from __future__ import annotations

import pytest

from gateway.schemas import ChatMessage
from gateway.security.pii_guard import PIIDetectedError, inspect_and_sanitize_messages


def test_redacts_secrets_and_pii() -> None:
    msgs = [
        ChatMessage(
            role="user",
            content=(
                "My key is sk-proj-abcdefghijklmnopqrstuvwxyz123456, "
                "email is john.doe@example.com, SSN 123-45-6789."
            ),
        )
    ]
    res = inspect_and_sanitize_messages(msgs, mode="redact")
    assert res.redacted_count == 3
    text = res.messages[0].content
    assert "sk-proj-" not in text
    assert "john.doe@example.com" not in text
    assert "123-45-6789" not in text
    assert "[REDACTED_API_KEY]" in text
    assert "[REDACTED_EMAIL]" in text
    assert "[REDACTED_SSN]" in text


def test_luhn_check_avoids_false_positive_on_random_digits() -> None:
    # 16 digits that fail Luhn check should not be flagged as a credit card
    msgs = [ChatMessage(role="user", content="Order tracking number 1111222233334445 failed.")]
    res = inspect_and_sanitize_messages(msgs, mode="redact")
    assert res.redacted_count == 0
    assert "1111222233334445" in res.messages[0].content

    # Valid Luhn card number IS redacted
    card_msgs = [ChatMessage(role="user", content="Charge card 4111-1111-1111-1111 now.")]
    card_res = inspect_and_sanitize_messages(card_msgs, mode="redact")
    assert card_res.redacted_count == 1
    assert "[REDACTED_CARD]" in card_res.messages[0].content


def test_block_mode_raises_on_aws_key() -> None:
    msgs = [ChatMessage(role="user", content="Use AKIAIOSFODNN7EXAMPLE in config")]
    with pytest.raises(PIIDetectedError) as exc:
        inspect_and_sanitize_messages(msgs, mode="block")
    assert "AWS_ACCESS_KEY" in exc.value.findings


def test_shannon_entropy_catches_novel_secret_tokens() -> None:
    msgs = [
        ChatMessage(
            role="user",
            content="Please set api_key=X9kL2pQ7vR4mN8zT1wB6cF3yH5jD0sA2 in env",
        )
    ]
    res = inspect_and_sanitize_messages(msgs, mode="redact", entropy_threshold=4.0)
    assert res.redacted_count == 1
    assert "HIGH_ENTROPY_SECRET" in res.detected_types
    assert "[REDACTED_SECRET]" in res.messages[0].content
