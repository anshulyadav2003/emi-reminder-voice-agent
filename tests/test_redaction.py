"""Nothing sensitive may reach a log line, including when it is interpolated into prose."""

import json
import logging

import pytest

from emi_agent.guardrails import REDACTED, is_sensitive_key, redact, redact_text
from emi_agent.logging_setup import RedactingJsonFormatter, call_logger, configure_logging


class TestSensitiveKeys:
    @pytest.mark.parametrize(
        "key",
        [
            "last4",
            "expected_last4",
            "last4_registered_number",
            "digits_heard",
            "spoken_digits",
            "dob",
            "date_of_birth",
            "payment_token",
            "api_key",
            "SMALLEST_API_KEY",
            "payment_link_url",
            "transcript",
            "user_utterance",
        ],
    )
    def test_recognised_as_sensitive(self, key: str) -> None:
        assert is_sensitive_key(key) is True

    @pytest.mark.parametrize(
        "key",
        ["call_id", "borrower_id", "state", "outcome", "language", "latency_ms", "tool"],
    )
    def test_operational_keys_are_not_sensitive(self, key: str) -> None:
        assert is_sensitive_key(key) is False


class TestFieldRedaction:
    def test_sensitive_fields_are_masked(self) -> None:
        safe = redact({"borrower_id": "LF-1042", "expected_last4": "4271"})

        assert safe["borrower_id"] == "LF-1042"
        assert safe["expected_last4"] == REDACTED

    def test_nested_dictionaries_are_redacted(self) -> None:
        safe = redact({"tool": "send_payment_link", "result": {"payment_token": "tok_abc123"}})

        assert safe["result"]["payment_token"] == REDACTED  # type: ignore[index]

    def test_non_string_values_pass_through(self) -> None:
        safe = redact({"turn_count": 7, "verified": True, "latency_ms": 412.5})

        assert safe == {"turn_count": 7, "verified": True, "latency_ms": 412.5}


class TestTextRedaction:
    @pytest.mark.parametrize(
        "text",
        [
            "borrower said 4271",
            "comparing against 4271 now",
            "number ending 9876543210",
            "dob 1979-04-12",
            "link https://pay.lumen.example/tok_abc123",
        ],
    )
    def test_sensitive_values_in_prose_are_masked(self, text: str) -> None:
        redacted = redact_text(text)

        assert REDACTED in redacted
        for leak in ("4271", "9876543210", "1979-04-12", "tok_abc123"):
            assert leak not in redacted

    def test_short_numbers_survive(self) -> None:
        """Turn counts and attempt counts are operational, not sensitive."""
        assert redact_text("attempt 2 of 2, turn 7") == "attempt 2 of 2, turn 7"


class TestLogOutput:
    def test_formatted_record_carries_identifiers_and_leaks_nothing(self) -> None:
        formatter = RedactingJsonFormatter()
        record = logging.LogRecord(
            name="emi_agent.call",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="verification checked for 4271",
            args=None,
            exc_info=None,
        )
        record.call_id = "call-1"
        record.borrower_id = "LF-1042"
        record.expected_last4 = "4271"
        record.state = "verifying"

        payload = json.loads(formatter.format(record))

        assert payload["call_id"] == "call-1"
        assert payload["borrower_id"] == "LF-1042"
        assert payload["state"] == "verifying"
        assert payload["expected_last4"] == REDACTED
        assert "4271" not in json.dumps(payload)

    def test_call_logger_attaches_identifiers(self, caplog: pytest.LogCaptureFixture) -> None:
        logger = call_logger("call-9", "LF-1103")

        with caplog.at_level(logging.INFO, logger="emi_agent.call"):
            logger.info("state advanced", extra={"state": "reminder"})

        record = caplog.records[-1]
        assert record.call_id == "call-9"
        assert record.borrower_id == "LF-1103"

    def test_exception_text_is_redacted(self) -> None:
        formatter = RedactingJsonFormatter()
        try:
            raise ValueError("mismatch against 4271")
        except ValueError:
            import sys

            record = logging.LogRecord(
                name="emi_agent.call",
                level=logging.ERROR,
                pathname=__file__,
                lineno=1,
                msg="verification blew up",
                args=None,
                exc_info=sys.exc_info(),
            )

        payload = json.loads(formatter.format(record))

        assert "4271" not in payload["error"]

    def test_configure_logging_installs_a_single_redacting_handler(self) -> None:
        configure_logging()
        root = logging.getLogger()

        assert len(root.handlers) == 1
        assert isinstance(root.handlers[0].formatter, RedactingJsonFormatter)
