"""Loading and looking up mock borrowers.

A JSON fixture into validated `Borrower` objects, found by id. Knows nothing about calls,
prompts or tools.
"""

import json
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from emi_agent.models import Borrower

_BORROWER_LIST = TypeAdapter(list[Borrower])


class BorrowerDataError(Exception):
    """The fixture is missing or malformed. Raised at startup, never mid-call."""


class BorrowerNotFound(Exception):
    """No borrower with that id. Raised rather than returning None, so it cannot be missed."""


def load_borrowers(path: Path | str) -> dict[str, Borrower]:
    """Read and validate the fixture, keyed by borrower id."""
    file_path = Path(path)
    if not file_path.is_file():
        raise BorrowerDataError(f"borrower fixture not found: {file_path}")

    try:
        raw = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BorrowerDataError(f"{file_path} is not valid JSON: {exc}") from exc

    try:
        records = _BORROWER_LIST.validate_python(raw)
    except ValidationError as exc:
        raise BorrowerDataError(f"{file_path} has invalid records:\n{exc}") from exc

    if not records:
        raise BorrowerDataError(f"{file_path} contains no borrowers")

    by_id: dict[str, Borrower] = {}
    for record in records:
        if record.borrower_id in by_id:
            raise BorrowerDataError(f"duplicate borrower_id {record.borrower_id!r}")
        by_id[record.borrower_id] = record
    return by_id


def find_borrower(borrowers: dict[str, Borrower], borrower_id: str) -> Borrower:
    """Look up one borrower, raising if the id is unknown."""
    try:
        return borrowers[borrower_id]
    except KeyError as exc:
        raise BorrowerNotFound(f"no borrower with id {borrower_id!r}") from exc
