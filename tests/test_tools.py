"""Tools must refuse rather than raise: an exception inside a tool is dead air on the line.

The tools are exercised through a minimal fake `RunContext`, which is enough to drive the
real decorated functions without standing up a session.
"""

from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from emi_agent.call_flow import State
from emi_agent.config import load_settings
from emi_agent.models import (
    Borrower,
    EscalationReason,
    Language,
    Outcome,
    PaymentChannel,
)
from emi_agent.tools import (
    CallContext,
    build_call_state,
    fetch_loan_details,
    record_outcome,
    request_human_escalation,
    schedule_callback,
    send_payment_link,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
KOLKATA = ZoneInfo("Asia/Kolkata")

BORROWER = Borrower(
    borrower_id="LF-1042",
    name="Rohan Mehta",
    last4_registered_number="4271",
    date_of_birth=date(1988, 3, 17),
    loan_type="personal loan",
    emi_amount=Decimal("12500.00"),
    due_date=date(2026, 12, 18),
    days_overdue=0,
    preferred_language=Language.EN,
)


class FakeRunContext:
    """The slice of RunContext the tools touch, plus a record of filler lines spoken."""

    def __init__(self, userdata: CallContext) -> None:
        self.userdata = userdata
        self.fillers: list[str] = []

    @asynccontextmanager
    async def with_filler(self, source: str, *, delay: float = 0.0, **_: object):
        self.fillers.append(source)
        yield


def make_context(
    *,
    state: State = State.RESOLVING,
    verified: bool = True,
    latency_ms: int = 0,
    failure_rate: float = 0.0,
) -> FakeRunContext:
    settings = load_settings(REPO_ROOT / "config" / "agent.yaml")
    settings = settings.model_copy(
        update={
            "tools": settings.tools.model_copy(
                update={"simulated_latency_ms": latency_ms, "failure_rate": failure_rate}
            )
        }
    )

    call_state = build_call_state(
        call_id="call-1",
        borrower=BORROWER,
        started_at=datetime.now(tz=KOLKATA),
        tz=KOLKATA,
    )
    call_state.state = state
    call_state.verified = verified

    return FakeRunContext(CallContext(settings=settings, borrower=BORROWER, state=call_state))


def iso_in(**delta) -> str:
    return (datetime.now(tz=KOLKATA) + timedelta(**delta)).isoformat(timespec="minutes")


class TestLoanDetails:
    """This tool is the whole disclosure gate: the figures are nowhere else in the call."""

    async def test_a_verified_borrower_gets_the_figures_ready_to_speak(self) -> None:
        ctx = make_context(state=State.REMINDER)

        result = await fetch_loan_details(ctx)

        assert result["available"] is True
        assert result["emi_amount_spoken"] == "twelve thousand five hundred rupees"
        assert result["timing"] == "due on the eighteenth of December"
        assert result["loan_type"] == "personal loan"

    async def test_an_overdue_loan_leads_with_how_late_it_is(self) -> None:
        ctx = make_context(state=State.REMINDER)
        ctx.userdata.borrower = BORROWER.model_copy(update={"days_overdue": 9})

        result = await fetch_loan_details(ctx)

        assert result["timing"].startswith("overdue by 9 days")
        assert result["days_overdue"] == 9

    async def test_an_unverified_call_gets_no_figures(self) -> None:
        """The one refusal that matters. Without it the gate is only a prompt instruction."""
        ctx = make_context(state=State.VERIFYING, verified=False)

        result = await fetch_loan_details(ctx)

        assert result["available"] is False
        assert "identity confirmed" in result["reason"]
        assert "12500" not in str(result)
        assert "twelve thousand" not in str(result)

    async def test_the_registered_number_is_never_echoed(self) -> None:
        ctx = make_context(state=State.REMINDER)

        result = await fetch_loan_details(ctx)

        assert "4271" not in str(result)

    async def test_a_lookup_failure_is_honest_and_noted(self) -> None:
        ctx = make_context(state=State.REMINDER, failure_rate=1.0)

        result = await fetch_loan_details(ctx)

        assert result["available"] is False
        assert "colleague" in result["reason"]
        assert ctx.userdata.tool_failures == ["loan lookup"]

    async def test_a_slow_lookup_speaks_rather_than_going_silent(self) -> None:
        ctx = make_context(state=State.REMINDER, latency_ms=50)

        await fetch_loan_details(ctx)

        assert ctx.fillers == ["Let me pull that up."]


class TestPaymentLink:
    async def test_a_verified_borrower_in_resolving_gets_a_link(self) -> None:
        ctx = make_context()

        result = await send_payment_link(ctx, channel=PaymentChannel.SMS)

        assert result["sent"] is True
        assert result["reference"].startswith("PL-")
        assert ctx.userdata.state.payment_link_sent is True

    async def test_the_registered_number_is_never_echoed(self) -> None:
        """Its last four digits are the verification factor, so reading them back is a leak."""
        ctx = make_context()

        result = await send_payment_link(ctx, channel=PaymentChannel.WHATSAPP)

        assert "4271" not in str(result)

    async def test_an_unverified_call_is_refused_not_raised(self) -> None:
        ctx = make_context(verified=False)

        result = await send_payment_link(ctx, channel=PaymentChannel.SMS)

        assert result["sent"] is False
        assert "identity confirmed" in result["reason"]
        assert ctx.userdata.state.payment_link_sent is False

    async def test_the_wrong_state_is_refused(self) -> None:
        ctx = make_context(state=State.GREETING)

        result = await send_payment_link(ctx, channel=PaymentChannel.SMS)

        assert result["sent"] is False

    async def test_a_failure_is_honest_and_noted(self) -> None:
        ctx = make_context(failure_rate=1.0)

        result = await send_payment_link(ctx, channel=PaymentChannel.SMS)

        assert result["sent"] is False
        assert "did not respond" in result["reason"]
        assert ctx.userdata.state.payment_link_sent is False
        assert any("could not be sent" in note for note in ctx.userdata.state.notes)

    async def test_a_slow_tool_speaks_rather_than_going_silent(self) -> None:
        ctx = make_context(latency_ms=10)

        await send_payment_link(ctx, channel=PaymentChannel.SMS)

        assert ctx.fillers, "a slow tool must schedule filler speech"
        assert "sending" in ctx.fillers[0].lower()

    async def test_an_instant_tool_needs_no_filler(self) -> None:
        ctx = make_context(latency_ms=0)

        await send_payment_link(ctx, channel=PaymentChannel.SMS)

        assert ctx.fillers == []


class TestEscalation:
    async def test_escalation_sets_the_flag_and_the_reason(self) -> None:
        ctx = make_context(state=State.INTENT)

        result = await request_human_escalation(ctx, reason=EscalationReason.DISPUTE)

        assert result["queued"] is True
        assert ctx.userdata.state.escalate_to_human is True
        assert ctx.userdata.state.escalation_reason is EscalationReason.DISPUTE

    async def test_escalation_does_not_require_verification(self) -> None:
        """Flagging an unverified call for a human is safe and sometimes all that is left."""
        ctx = make_context(state=State.INTENT, verified=False)

        result = await request_human_escalation(ctx, reason=EscalationReason.REQUESTED)

        assert result["queued"] is True
        assert ctx.userdata.state.escalate_to_human is True

    async def test_a_queue_failure_still_records_the_escalation(self) -> None:
        """Losing an escalation because a mock queue hiccuped is the worst outcome available."""
        ctx = make_context(state=State.INTENT, failure_rate=1.0)

        result = await request_human_escalation(ctx, reason=EscalationReason.HARDSHIP)

        assert result["queued"] is True
        assert ctx.userdata.state.escalate_to_human is True

    async def test_escalation_works_during_the_greeting(self) -> None:
        """Someone demanding a human straight away should get flagged, not refused."""
        ctx = make_context(state=State.GREETING, verified=False)

        result = await request_human_escalation(ctx, reason=EscalationReason.REQUESTED)

        assert result["queued"] is True
        assert ctx.userdata.state.escalate_to_human is True

    async def test_escalation_is_refused_once_the_call_is_over(self) -> None:
        ctx = make_context(state=State.WRONG_PARTY, verified=False)

        result = await request_human_escalation(ctx, reason=EscalationReason.REQUESTED)

        assert result["queued"] is False


class TestCallback:
    async def test_a_future_time_is_booked(self) -> None:
        ctx = make_context()

        result = await schedule_callback(ctx, callback_at=iso_in(days=1))

        assert result["scheduled"] is True
        assert ctx.userdata.state.callback_at is not None
        assert ctx.userdata.reported_outcome is Outcome.CALLBACK_REQUESTED

    async def test_a_naive_time_is_read_in_the_configured_timezone(self) -> None:
        ctx = make_context()
        naive = (datetime.now(tz=KOLKATA) + timedelta(days=1)).replace(tzinfo=None)

        result = await schedule_callback(ctx, callback_at=naive.isoformat(timespec="minutes"))

        assert result["scheduled"] is True
        assert ctx.userdata.state.callback_at.tzinfo is not None

    async def test_a_past_time_is_refused_with_a_speakable_reason(self) -> None:
        ctx = make_context()

        result = await schedule_callback(ctx, callback_at=iso_in(days=-1))

        assert result["scheduled"] is False
        assert "already passed" in result["reason"]

    async def test_a_far_future_time_is_refused(self) -> None:
        ctx = make_context()

        result = await schedule_callback(ctx, callback_at=iso_in(days=90))

        assert result["scheduled"] is False
        assert "days away" in result["reason"]

    @pytest.mark.parametrize("value", ["tomorrow evening", "", "16-12-2026", "soon"])
    async def test_unparseable_times_are_refused(self, value: str) -> None:
        ctx = make_context()

        result = await schedule_callback(ctx, callback_at=value)

        assert result["scheduled"] is False
        assert "clearly" in result["reason"]

    async def test_an_unverified_call_cannot_book_a_callback(self) -> None:
        ctx = make_context(verified=False)

        result = await schedule_callback(ctx, callback_at=iso_in(days=1))

        assert result["scheduled"] is False


class TestRecordOutcome:
    async def test_the_model_judgment_fields_are_captured(self) -> None:
        ctx = make_context(state=State.CLOSING)

        result = await record_outcome(
            ctx,
            outcome=Outcome.PROMISE_TO_PAY,
            notes="Salary credited on the twentieth.",
            promise_to_pay_date=_iso_date_in(days=8),
        )

        assert result["accepted"] is True
        assert ctx.userdata.reported_outcome is Outcome.PROMISE_TO_PAY
        assert ctx.userdata.reported_notes == "Salary credited on the twentieth."
        assert ctx.userdata.state.promise_to_pay_date is not None

    async def test_a_bad_date_is_handed_back_for_one_clarifying_question(self) -> None:
        ctx = make_context(state=State.CLOSING)

        result = await record_outcome(
            ctx,
            outcome=Outcome.PROMISE_TO_PAY,
            notes="Said next Friday.",
            promise_to_pay_date="next friday",
        )

        assert result["accepted"] is False
        assert "clearly" in result["reason"]
        assert ctx.userdata.state.promise_to_pay_date is None
        assert ctx.userdata.reported_outcome is None

    async def test_a_past_date_is_refused(self) -> None:
        ctx = make_context(state=State.CLOSING)

        result = await record_outcome(
            ctx,
            outcome=Outcome.PROMISE_TO_PAY,
            notes="Said the first.",
            promise_to_pay_date=_iso_date_in(days=-5),
        )

        assert result["accepted"] is False
        assert "past" in result["reason"]

    async def test_recording_the_outcome_arms_the_hangup(self) -> None:
        """Without this the call stayed open after the goodbye: state transitions only fire
        from the user turn hook, so nothing closed the call until the borrower spoke again.
        The agent filled that gap by repeating its closing line."""
        ctx = make_context()

        await record_outcome(ctx, outcome=Outcome.WILL_PAY_ON_TIME, notes="Paying today.")

        assert ctx.userdata.hang_up_after_speech is True

    async def test_a_rejected_outcome_leaves_the_call_open(self) -> None:
        """A date the agent has to ask about again is not the end of the call."""
        ctx = make_context()

        result = await record_outcome(
            ctx,
            outcome=Outcome.PROMISE_TO_PAY,
            notes="Said last Tuesday.",
            promise_to_pay_date="2020-01-01",
        )

        assert result["accepted"] is False
        assert ctx.userdata.hang_up_after_speech is False

    async def test_an_outcome_without_a_date_is_fine(self) -> None:
        ctx = make_context(state=State.CLOSING)

        result = await record_outcome(
            ctx, outcome=Outcome.ALREADY_PAID, notes="Paid by UPI on the tenth."
        )

        assert result["accepted"] is True
        assert ctx.userdata.state.promise_to_pay_date is None

    async def test_it_can_be_called_while_resolving(self) -> None:
        ctx = make_context(state=State.RESOLVING)

        result = await record_outcome(ctx, outcome=Outcome.HARDSHIP, notes="Lost income.")

        assert result["accepted"] is True

    async def test_it_works_before_verification_completes(self) -> None:
        """A call that ends during verification still needs the model's reading recorded."""
        ctx = make_context(state=State.VERIFYING, verified=False)

        result = await record_outcome(
            ctx, outcome=Outcome.NOT_VERIFIED, notes="Could not verify."
        )

        assert result["accepted"] is True

    async def test_it_is_refused_once_the_call_is_over(self) -> None:
        ctx = make_context(state=State.STOPPED, verified=True)

        result = await record_outcome(ctx, outcome=Outcome.ALREADY_PAID, notes="n/a")

        assert result["accepted"] is False


class TestCallStateConstruction:
    def test_state_opens_in_the_borrower_language(self) -> None:
        state = build_call_state(call_id="c", borrower=BORROWER, tz=KOLKATA)

        assert state.active_language is BORROWER.preferred_language
        assert state.state is State.GREETING
        assert state.verified is False


def _iso_date_in(*, days: int) -> str:
    return (datetime.now(tz=KOLKATA).date() + timedelta(days=days)).isoformat()
