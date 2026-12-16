"""The fixture has to cover the situations we claim to demo, and load strictly."""

import json
from decimal import Decimal
from pathlib import Path

import pytest

from emi_agent.borrowers import (
    BorrowerDataError,
    BorrowerNotFound,
    find_borrower,
    load_borrowers,
)
from emi_agent.models import Language

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE = REPO_ROOT / "data" / "borrowers.json"


@pytest.fixture
def borrowers() -> dict:
    return load_borrowers(FIXTURE)


def test_fixture_size_is_within_the_brief(borrowers: dict) -> None:
    assert 5 <= len(borrowers) <= 10


def test_amounts_keep_exact_precision(borrowers: dict) -> None:
    # Stored as JSON strings on purpose: JSON numbers arrive as floats and 12500.00 would
    # not survive the round trip exactly.
    assert borrowers["LF-1042"].emi_amount == Decimal("12500.00")
    assert all(isinstance(b.emi_amount, Decimal) for b in borrowers.values())


def test_fixture_covers_the_situations_we_demo(borrowers: dict) -> None:
    records = list(borrowers.values())

    assert any(b.days_overdue == 0 for b in records), "need one not yet due"
    assert any(1 <= b.days_overdue <= 10 for b in records), "need one a few days overdue"
    assert any(b.days_overdue > 30 for b in records), "need one substantially overdue"
    assert any(b.preferred_language is Language.HI for b in records)
    assert any(b.preferred_language is Language.HINGLISH for b in records)
    assert any(b.preferred_language is Language.EN for b in records)


def test_overdue_flag_matches_the_day_count(borrowers: dict) -> None:
    assert borrowers["LF-1042"].is_overdue is False
    assert borrowers["LF-1156"].is_overdue is True


def test_lookup_returns_the_right_borrower(borrowers: dict) -> None:
    assert find_borrower(borrowers, "LF-1103").name == "Sunita Devi"


def test_unknown_id_raises_rather_than_returning_none(borrowers: dict) -> None:
    with pytest.raises(BorrowerNotFound, match="LF-9999"):
        find_borrower(borrowers, "LF-9999")


def test_missing_fixture_is_reported_clearly(tmp_path: Path) -> None:
    with pytest.raises(BorrowerDataError, match="not found"):
        load_borrowers(tmp_path / "absent.json")


def test_malformed_json_is_reported_clearly(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("[{", encoding="utf-8")

    with pytest.raises(BorrowerDataError, match="not valid JSON"):
        load_borrowers(path)


def test_invalid_record_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps(
            [
                {
                    "borrower_id": "LF-1",
                    "name": "Test Person",
                    "last4_registered_number": "12",
                    "date_of_birth": "1990-01-01",
                    "loan_type": "personal loan",
                    "emi_amount": "100.00",
                    "due_date": "2026-12-01",
                    "days_overdue": 0,
                    "preferred_language": "en",
                }
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(BorrowerDataError, match="invalid records"):
        load_borrowers(path)


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    record = {
        "borrower_id": "LF-1",
        "name": "Test Person",
        "last4_registered_number": "1234",
        "date_of_birth": "1990-01-01",
        "loan_type": "personal loan",
        "emi_amount": "100.00",
        "due_date": "2026-12-01",
        "days_overdue": 0,
        "preferred_language": "en",
    }
    path = tmp_path / "dupes.json"
    path.write_text(json.dumps([record, record]), encoding="utf-8")

    with pytest.raises(BorrowerDataError, match="duplicate"):
        load_borrowers(path)


def test_empty_fixture_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "empty.json"
    path.write_text("[]", encoding="utf-8")

    with pytest.raises(BorrowerDataError, match="no borrowers"):
        load_borrowers(path)
