"""Structured logging that cannot leak borrower data.

Every record goes through `guardrails.redact`, so a new log statement gets redaction without
anyone remembering it. `call_id` and `borrower_id` ride along so one call can be rebuilt.
"""

import json
import logging
from typing import Any

from emi_agent.guardrails import redact, redact_text

#: Set by the standard library on every record; anything else is our structured payload.
_STANDARD_ATTRIBUTES = frozenset(logging.LogRecord("", 0, "", 0, "", None, None).__dict__) | {
    "message",
    "asctime",
    "taskName",
}


class RedactingJsonFormatter(logging.Formatter):
    """Render records as one JSON object per line, with sensitive values masked."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "level": record.levelname.lower(),
            "logger": record.name,
            "message": redact_text(record.getMessage()),
        }

        extras = {
            key: value
            for key, value in record.__dict__.items()
            if key not in _STANDARD_ATTRIBUTES
        }
        payload.update(redact(extras))

        if record.exc_info:
            payload["error"] = redact_text(self.formatException(record.exc_info))

        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_logging(level: int = logging.INFO) -> None:
    """Install the redacting formatter on the root handler.

    Called once at startup, replacing any handler LiveKit installed, so framework logs are
    redacted too.
    """
    handler = logging.StreamHandler()
    handler.setFormatter(RedactingJsonFormatter())

    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)


def call_logger(call_id: str, borrower_id: str) -> logging.LoggerAdapter:
    """A logger that carries the call identifiers on every line it writes."""
    return logging.LoggerAdapter(
        logging.getLogger("emi_agent.call"),
        {"call_id": call_id, "borrower_id": borrower_id},
    )
