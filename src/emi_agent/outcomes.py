"""Building the outcome record and appending it to JSONL.

Reports, does not decide: the outcome comes from the model or the state reached, the flags
from what code observed, and code wins any conflict — the model cannot claim a payment link
the tool never sent. A call may end early, but it never ends without a record.
"""

import json
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from emi_agent import call_flow
from emi_agent.models import CallState, LatencySummary, Outcome, OutcomeRecord

#: Beyond this a promise date is likelier a mishearing, so the agent asks instead.
MAX_PROMISE_HORIZON_DAYS = 60


class DateRejected(Exception):
    """A proposed date failed validation. Carries a line the agent can speak."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def validate_promise_date(
    proposed: str | date,
    today: date,
    *,
    horizon_days: int = MAX_PROMISE_HORIZON_DAYS,
) -> date:
    """Check a date the model resolved from natural speech.

    The model reads "next Friday" or "salary ke baad" better than a parsing library; code
    bounds-checks, which is the part it is better at.
    """
    if isinstance(proposed, date):
        parsed = proposed
    else:
        try:
            parsed = date.fromisoformat(proposed.strip())
        except (ValueError, AttributeError) as exc:
            raise DateRejected(
                "that date did not come through clearly, so it needs asking again"
            ) from exc

    if parsed < today:
        raise DateRejected("the date given is in the past, so it needs confirming")

    if (parsed - today).days > horizon_days:
        raise DateRejected(
            f"the date given is more than {horizon_days} days away, so it needs confirming"
        )

    return parsed


def resolve_outcome(state: CallState, reported: Outcome | None) -> Outcome:
    """Decide the outcome value.

    An off-ramp state overrides the model: a call ending in `WRONG_PARTY` is `wrong_party`
    whatever was concluded on the way. Otherwise the model wins, with the state as fallback.
    """
    state_implied = call_flow.fallback_outcome(state.state, state.verified)

    if state.state in (call_flow.State.WRONG_PARTY, call_flow.State.STOPPED):
        return state_implied or Outcome.REFUSED_TO_ENGAGE

    # Code observed this, so it outranks the unverified default: a borrower who went quiet
    # is more usefully unresponsive than unverified.
    if reported is Outcome.UNRESPONSIVE:
        return Outcome.UNRESPONSIVE

    if not state.verified:
        return Outcome.NOT_VERIFIED

    if reported is not None:
        return reported

    return state_implied or Outcome.REFUSED_TO_ENGAGE


def build_record(
    state: CallState,
    *,
    reported_outcome: Outcome | None,
    reported_notes: str = "",
    latency: LatencySummary | None = None,
    ended_at: datetime | None = None,
) -> OutcomeRecord:
    """Assemble the record, with code-owned flags taking precedence."""
    finished = ended_at or state.ended_at or datetime.now(tz=state.started_at.tzinfo)

    notes = list(state.notes)
    cleaned = reported_notes.strip()
    if cleaned and cleaned not in notes:
        notes.append(cleaned)

    return OutcomeRecord(
        borrower_id=state.borrower_id,
        verified=state.verified,
        outcome=resolve_outcome(state, reported_outcome),
        # A promise date only survives if the call actually got far enough to take one.
        promise_to_pay_date=state.promise_to_pay_date if state.verified else None,
        payment_link_sent=state.payment_link_sent,
        escalate_to_human=state.escalate_to_human,
        notes=" ".join(notes),
        call_id=state.call_id,
        language=state.active_language,
        started_at=state.started_at,
        ended_at=finished,
        turn_count=state.turn_count,
        latency_ms=latency or LatencySummary(),
    )


def finalise_call(
    state: CallState,
    *,
    sink: "OutcomeSink",
    reported_outcome: Outcome | None,
    reported_notes: str = "",
    latency: LatencySummary | None = None,
    now: datetime | None = None,
) -> OutcomeRecord | None:
    """Close the call out and write its record.

    Runs on every exit path, so it drives the state to `ENDED` itself rather than assuming the
    conversation got there. Returns None when this call was already recorded.
    """
    if sink.already_written(state.call_id):
        return None

    state.ended_at = now or datetime.now(tz=state.started_at.tzinfo)

    # Build before marking the call ended: `ENDED` erases the exit state, recording a
    # wrong-party call as merely unverified and pointing a colleague at the wrong follow-up.
    record = build_record(
        state,
        reported_outcome=reported_outcome,
        reported_notes=reported_notes,
        latency=latency,
        ended_at=state.ended_at,
    )
    sink.write(record)

    if state.state is not call_flow.State.ENDED:
        if call_flow.can_advance(state.state, call_flow.Trigger.CALL_FINISHED):
            state.state = call_flow.advance(state.state, call_flow.Trigger.CALL_FINISHED)
        else:
            # Hung up mid-conversation: no legal route to the terminus, but over either way.
            state.state = call_flow.State.ENDED

    return record


class OutcomeSink:
    """Appends outcome records to a JSONL file, at most once per call.

    More than one exit path can fire for the same call, hence the write-once guard.
    """

    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)
        self._written: set[str] = set()

    @property
    def path(self) -> Path:
        return self._path

    def already_written(self, call_id: str) -> bool:
        return call_id in self._written

    def write(self, record: OutcomeRecord) -> bool:
        """Append the record. Returns False if this call was already recorded."""
        if record.call_id in self._written:
            return False

        self._path.parent.mkdir(parents=True, exist_ok=True)
        line = record.model_dump_json()
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

        self._written.add(record.call_id)
        return True

    def read_all(self) -> list[dict]:
        """Every record written so far. For inspection and tests, not for the call path."""
        if not self._path.is_file():
            return []
        with self._path.open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]


def today_in(timezone: str | ZoneInfo) -> date:
    """Today's date in the configured timezone, which is what date talk is relative to."""
    tz = ZoneInfo(timezone) if isinstance(timezone, str) else timezone
    return datetime.now(tz=tz).date()
