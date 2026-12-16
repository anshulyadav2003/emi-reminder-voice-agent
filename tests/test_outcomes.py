"""The record is the only machine-readable trace of a call, so its fields are pinned."""

import json
from datetime import UTC, date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from emi_agent.call_flow import State
from emi_agent.models import CallState, Language, LatencySummary, Outcome
from emi_agent.outcomes import (
    DateRejected,
    OutcomeSink,
    build_record,
    resolve_outcome,
    today_in,
    validate_promise_date,
)

KOLKATA = ZoneInfo("Asia/Kolkata")
TODAY = date(2026, 12, 14)


def make_state(**overrides) -> CallState:
    defaults = {
        "call_id": "call-1",
        "borrower_id": "LF-1042",
        "active_language": Language.EN,
        "started_at": datetime(2026, 12, 14, 10, 0, tzinfo=KOLKATA),
    }
    return CallState(**(defaults | overrides))


class TestRecordShape:
    def test_the_brief_mandated_fields_keep_their_names(self) -> None:
        state = make_state(state=State.CLOSING, verified=True)

        record = build_record(state, reported_outcome=Outcome.WILL_PAY_ON_TIME)
        payload = json.loads(record.model_dump_json())

        for field in (
            "borrower_id",
            "verified",
            "outcome",
            "promise_to_pay_date",
            "payment_link_sent",
            "escalate_to_human",
            "notes",
        ):
            assert field in payload, field

    def test_outcome_serialises_as_the_enum_string(self) -> None:
        state = make_state(state=State.CLOSING, verified=True)

        record = build_record(state, reported_outcome=Outcome.PROMISE_TO_PAY)

        assert json.loads(record.model_dump_json())["outcome"] == "promise_to_pay"

    def test_notes_are_joined_from_state_and_the_model(self) -> None:
        state = make_state(state=State.CLOSING, verified=True)
        state.add_note("Payment link sent by SMS.")

        record = build_record(
            state,
            reported_outcome=Outcome.PROMISE_TO_PAY,
            reported_notes="Salary credited on the twentieth.",
        )

        assert "Payment link sent by SMS." in record.notes
        assert "Salary credited on the twentieth." in record.notes

    def test_duplicate_notes_are_not_repeated(self) -> None:
        state = make_state(state=State.CLOSING, verified=True)
        state.add_note("Escalated for a dispute.")

        record = build_record(
            state,
            reported_outcome=Outcome.DISPUTE,
            reported_notes="Escalated for a dispute.",
        )

        assert record.notes.count("Escalated for a dispute.") == 1


class TestCodeFlagsWin:
    def test_the_model_cannot_claim_a_link_it_never_sent(self) -> None:
        state = make_state(state=State.CLOSING, verified=True, payment_link_sent=False)

        record = build_record(
            state,
            reported_outcome=Outcome.PROMISE_TO_PAY,
            reported_notes="I have sent you the payment link.",
        )

        assert record.payment_link_sent is False

    def test_the_model_cannot_clear_an_escalation(self) -> None:
        state = make_state(state=State.CLOSING, verified=True, escalate_to_human=True)

        record = build_record(state, reported_outcome=Outcome.WILL_PAY_ON_TIME)

        assert record.escalate_to_human is True

    def test_an_unverified_call_carries_no_promise_date(self) -> None:
        state = make_state(
            state=State.CLOSING,
            verified=False,
            promise_to_pay_date=date(2026, 12, 22),
        )

        record = build_record(state, reported_outcome=Outcome.PROMISE_TO_PAY)

        assert record.promise_to_pay_date is None
        assert record.outcome is Outcome.NOT_VERIFIED


class TestOutcomeResolution:
    def test_the_model_reading_is_used_when_the_call_got_far_enough(self) -> None:
        state = make_state(state=State.CLOSING, verified=True)

        assert resolve_outcome(state, Outcome.HARDSHIP) is Outcome.HARDSHIP

    def test_an_off_ramp_state_overrides_the_model(self) -> None:
        state = make_state(state=State.WRONG_PARTY, verified=False)

        assert resolve_outcome(state, Outcome.ALREADY_PAID) is Outcome.WRONG_PARTY

    def test_a_stopped_call_records_refusal(self) -> None:
        state = make_state(state=State.STOPPED, verified=True)

        assert resolve_outcome(state, None) is Outcome.REFUSED_TO_ENGAGE

    def test_failed_verification_records_not_verified(self) -> None:
        state = make_state(state=State.CLOSING, verified=False, verification_attempts=2)

        assert resolve_outcome(state, None) is Outcome.NOT_VERIFIED

    def test_an_abrupt_hangup_mid_call_still_resolves(self) -> None:
        """The model never got to report, so the state has to answer for the call."""
        state = make_state(state=State.RESOLVING, verified=True)

        assert resolve_outcome(state, None) is Outcome.REFUSED_TO_ENGAGE


class TestPromiseDateValidation:
    def test_a_near_future_date_is_accepted(self) -> None:
        assert validate_promise_date("2026-12-22", TODAY) == date(2026, 12, 22)

    def test_today_is_accepted(self) -> None:
        assert validate_promise_date("2026-12-14", TODAY) == TODAY

    def test_a_date_object_passes_through(self) -> None:
        assert validate_promise_date(date(2026, 12, 20), TODAY) == date(2026, 12, 20)

    def test_a_past_date_is_rejected(self) -> None:
        with pytest.raises(DateRejected, match="past"):
            validate_promise_date("2026-12-01", TODAY)

    def test_a_far_future_date_is_rejected(self) -> None:
        with pytest.raises(DateRejected, match="days away"):
            validate_promise_date("2027-06-01", TODAY)

    @pytest.mark.parametrize("value", ["next friday", "", "22-12-2026", "2026-13-45", "soon"])
    def test_unparseable_values_are_rejected(self, value: str) -> None:
        with pytest.raises(DateRejected, match="clearly"):
            validate_promise_date(value, TODAY)

    def test_the_rejection_reason_is_speakable(self) -> None:
        with pytest.raises(DateRejected) as caught:
            validate_promise_date("2026-12-01", TODAY)

        assert caught.value.reason
        assert not caught.value.reason.startswith("Traceback")

    def test_today_is_computed_in_the_configured_timezone(self) -> None:
        """A call just after midnight IST must not take yesterday's date from UTC."""
        kolkata_today = today_in("Asia/Kolkata")
        assert kolkata_today == datetime.now(tz=KOLKATA).date()
        assert isinstance(kolkata_today, date)
        assert datetime.now(tz=UTC).date() in (
            kolkata_today,
            date.fromordinal(kolkata_today.toordinal() - 1),
        )


class TestSink:
    def test_a_record_is_appended_as_one_json_line(self, tmp_path: Path) -> None:
        sink = OutcomeSink(tmp_path / "out" / "outcomes.jsonl")
        state = make_state(state=State.CLOSING, verified=True)

        assert sink.write(build_record(state, reported_outcome=Outcome.ALREADY_PAID)) is True

        lines = sink.path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        assert json.loads(lines[0])["outcome"] == "already_paid"

    def test_the_parent_directory_is_created(self, tmp_path: Path) -> None:
        sink = OutcomeSink(tmp_path / "deep" / "nested" / "outcomes.jsonl")
        state = make_state(state=State.CLOSING, verified=True)

        sink.write(build_record(state, reported_outcome=Outcome.ALREADY_PAID))

        assert sink.path.is_file()

    def test_a_second_write_for_the_same_call_is_refused(self, tmp_path: Path) -> None:
        """Several paths can end a call; only one of them may produce a record."""
        sink = OutcomeSink(tmp_path / "outcomes.jsonl")
        state = make_state(state=State.CLOSING, verified=True)
        record = build_record(state, reported_outcome=Outcome.ALREADY_PAID)

        assert sink.write(record) is True
        assert sink.write(record) is False
        assert sink.already_written("call-1") is True
        assert len(sink.read_all()) == 1

    def test_different_calls_both_land(self, tmp_path: Path) -> None:
        sink = OutcomeSink(tmp_path / "outcomes.jsonl")

        sink.write(
            build_record(
                make_state(call_id="call-1", state=State.CLOSING, verified=True),
                reported_outcome=Outcome.ALREADY_PAID,
            )
        )
        sink.write(
            build_record(
                make_state(call_id="call-2", state=State.WRONG_PARTY),
                reported_outcome=None,
            )
        )

        written = sink.read_all()
        assert [row["call_id"] for row in written] == ["call-1", "call-2"]
        assert written[1]["outcome"] == "wrong_party"

    def test_reading_an_absent_file_is_empty_not_an_error(self, tmp_path: Path) -> None:
        assert OutcomeSink(tmp_path / "nothing.jsonl").read_all() == []

    def test_latency_summary_is_embedded(self, tmp_path: Path) -> None:
        sink = OutcomeSink(tmp_path / "outcomes.jsonl")
        state = make_state(state=State.CLOSING, verified=True, turn_count=9)
        latency = LatencySummary(
            turns_measured=9, response_median_ms=612.0, response_p90_ms=980.0
        )

        sink.write(
            build_record(state, reported_outcome=Outcome.PROMISE_TO_PAY, latency=latency)
        )

        row = sink.read_all()[0]
        assert row["turn_count"] == 9
        assert row["latency_ms"]["response_median_ms"] == 612.0
