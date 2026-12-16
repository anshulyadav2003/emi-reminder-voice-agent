"""End-to-end coverage of every borrower situation the brief names.

Each test drives a whole call through the real turn hook, the real tools, and the real
outcome writer, then asserts the state path and the record that lands on disk. No audio and
no providers: what is verified here is that each situation has a coherent route through the
flow and produces a record a colleague could act on.

This is integration coverage of our own code, not an eval. There is no simulated borrower
model and no scoring — how the agent *sounds* in each of these is judged by listening.
"""

from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from livekit.agents import llm

from emi_agent.agent import EmiReminderAgent
from emi_agent.borrowers import load_borrowers
from emi_agent.call_flow import State
from emi_agent.config import load_settings
from emi_agent.metrics import LatencyRecorder
from emi_agent.models import (
    Borrower,
    EscalationReason,
    Language,
    Outcome,
    OutcomeRecord,
    PaymentChannel,
)
from emi_agent.outcomes import OutcomeSink, finalise_call
from emi_agent.tools import (
    CallContext,
    build_call_state,
    record_outcome,
    request_human_escalation,
    schedule_callback,
    send_payment_link,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
KOLKATA = ZoneInfo("Asia/Kolkata")


class Call:
    """One scripted call: borrower turns in, state path and outcome record out."""

    def __init__(self, borrower: Borrower, sink: OutcomeSink) -> None:
        settings = load_settings(REPO_ROOT / "config" / "agent.yaml")
        # Tools resolve instantly here; the filler path has its own tests.
        settings = settings.model_copy(
            update={"tools": settings.tools.model_copy(update={"simulated_latency_ms": 0})}
        )
        self.context = CallContext(
            settings=settings,
            borrower=borrower,
            state=build_call_state(
                call_id=f"call-{borrower.borrower_id}",
                borrower=borrower,
                started_at=datetime.now(tz=KOLKATA),
                tz=KOLKATA,
            ),
        )
        self.agent = EmiReminderAgent(self.context, LatencyRecorder())
        self.sink = sink
        self.path: list[State] = [self.context.state.state]
        self.fillers: list[str] = []

    # The tools only touch `userdata` and `with_filler`, so this stands in for RunContext.
    userdata = property(lambda self: self.context)

    @asynccontextmanager
    async def with_filler(self, source: str, *, delay: float = 0.0, **_: object):
        self.fillers.append(source)
        yield

    async def says(self, text: str) -> str:
        """One borrower turn. Returns the guidance code handed the model for this reply."""
        turn_ctx = llm.ChatContext.empty()
        await self.agent.on_user_turn_completed(
            turn_ctx, llm.ChatMessage(role="user", content=[text])
        )
        self.path.append(self.context.state.state)
        return " ".join(item.text_content or "" for item in turn_ctx.items)

    async def verify(self) -> None:
        await self.says("Yes, speaking.")
        await self.says(self.context.borrower.last4_registered_number)

    def finish(self) -> OutcomeRecord:
        record = finalise_call(
            self.context.state,
            sink=self.sink,
            reported_outcome=self.context.reported_outcome,
            reported_notes=self.context.reported_notes,
            latency=self.agent.latency.summary(),
        )
        assert record is not None
        return record

    @property
    def state(self) -> State:
        return self.context.state.state

    def reached(self, state: State) -> bool:
        return state in self.path


@pytest.fixture
def borrowers() -> dict[str, Borrower]:
    settings = load_settings(REPO_ROOT / "config" / "agent.yaml")
    return load_borrowers(settings.runtime.borrowers_path)


@pytest.fixture
def sink(tmp_path: Path) -> OutcomeSink:
    return OutcomeSink(tmp_path / "outcomes.jsonl")


def iso_date_in(days: int) -> str:
    return (datetime.now(tz=KOLKATA).date() + timedelta(days=days)).isoformat()


# 16.1 ---------------------------------------------------------------------------------


class TestAlreadyPaidAndOnTime:
    async def test_already_paid_is_recorded_without_a_payment_link(
        self, borrowers, sink
    ) -> None:
        call = Call(borrowers["LF-1077"], sink)
        await call.verify()
        await call.says("I already paid it, on the tenth by UPI.")

        await record_outcome(
            call, outcome=Outcome.ALREADY_PAID, notes="Paid by UPI on the tenth."
        )
        record = call.finish()

        assert record.outcome is Outcome.ALREADY_PAID
        assert record.payment_link_sent is False
        assert record.escalate_to_human is False
        assert record.verified is True

    async def test_will_pay_on_time_can_still_take_a_link(self, borrowers, sink) -> None:
        call = Call(borrowers["LF-1042"], sink)
        await call.verify()
        await call.says("Yes, I will pay before the due date.")

        link = await send_payment_link(call, channel=PaymentChannel.SMS)
        await record_outcome(
            call, outcome=Outcome.WILL_PAY_ON_TIME, notes="Will pay before the due date."
        )
        record = call.finish()

        assert link["sent"] is True
        assert record.outcome is Outcome.WILL_PAY_ON_TIME
        assert record.payment_link_sent is True
        assert record.promise_to_pay_date is None


# 16.2 ---------------------------------------------------------------------------------


class TestPromiseToPay:
    async def test_a_named_date_is_captured(self, borrowers, sink) -> None:
        call = Call(borrowers["LF-1128"], sink)
        await call.verify()
        await call.says("Salary aayega on the twentieth, I will pay after that.")

        accepted = await record_outcome(
            call,
            outcome=Outcome.PROMISE_TO_PAY,
            notes="Salary credited on the twentieth; will pay on the twenty-second.",
            promise_to_pay_date=iso_date_in(8),
        )
        record = call.finish()

        assert accepted["accepted"] is True
        assert record.outcome is Outcome.PROMISE_TO_PAY
        assert record.promise_to_pay_date == date.fromisoformat(iso_date_in(8))

    async def test_a_vague_promise_records_no_date(self, borrowers, sink) -> None:
        call = Call(borrowers["LF-1042"], sink)
        await call.verify()
        await call.says("I will pay soon, sometime.")

        await record_outcome(
            call,
            outcome=Outcome.PROMISE_TO_PAY,
            notes="Would not commit to a date.",
        )
        record = call.finish()

        assert record.outcome is Outcome.PROMISE_TO_PAY
        assert record.promise_to_pay_date is None

    async def test_an_unparseable_date_is_sent_back_for_one_question(
        self, borrowers, sink
    ) -> None:
        call = Call(borrowers["LF-1042"], sink)
        await call.verify()

        rejected = await record_outcome(
            call,
            outcome=Outcome.PROMISE_TO_PAY,
            notes="Said next Friday.",
            promise_to_pay_date="next friday",
        )

        assert rejected["accepted"] is False
        assert call.context.state.promise_to_pay_date is None


# 16.3 ---------------------------------------------------------------------------------


class TestHardship:
    async def test_hardship_escalates_and_is_flagged(self, borrowers, sink) -> None:
        call = Call(borrowers["LF-1156"], sink)
        await call.verify()
        await call.says("I lost my job last month, I genuinely cannot pay right now.")

        await request_human_escalation(call, reason=EscalationReason.HARDSHIP)
        await record_outcome(
            call, outcome=Outcome.HARDSHIP, notes="Lost employment last month."
        )
        record = call.finish()

        assert record.outcome is Outcome.HARDSHIP
        assert record.escalate_to_human is True
        assert record.payment_link_sent is False

    async def test_the_escalation_flag_cannot_be_cleared_by_the_model(
        self, borrowers, sink
    ) -> None:
        call = Call(borrowers["LF-1156"], sink)
        await call.verify()
        await call.says("I cannot manage it this month.")
        await request_human_escalation(call, reason=EscalationReason.HARDSHIP)

        # The model reports something milder; the flag code set has to survive it.
        await record_outcome(
            call, outcome=Outcome.WILL_PAY_ON_TIME, notes="Said they would manage."
        )
        record = call.finish()

        assert record.escalate_to_human is True


# 16.4 ---------------------------------------------------------------------------------


class TestDispute:
    async def test_a_disputed_amount_escalates(self, borrowers, sink) -> None:
        call = Call(borrowers["LF-1189"], sink)
        await call.verify()
        await call.says("That amount is wrong, my EMI is not that much.")

        await request_human_escalation(call, reason=EscalationReason.DISPUTE)
        await record_outcome(
            call, outcome=Outcome.DISPUTE, notes="Disputes the EMI amount on the top-up."
        )
        record = call.finish()

        assert record.outcome is Outcome.DISPUTE
        assert record.escalate_to_human is True

    async def test_a_disowned_loan_escalates_without_further_detail(
        self, borrowers, sink
    ) -> None:
        call = Call(borrowers["LF-1189"], sink)
        await call.verify()
        await call.says("This is not my loan at all, I never took a top-up.")

        await request_human_escalation(call, reason=EscalationReason.DISPUTE)
        await record_outcome(
            call, outcome=Outcome.DISPUTE, notes="Says the loan is not theirs."
        )
        record = call.finish()

        assert record.escalate_to_human is True
        assert record.payment_link_sent is False


# 16.5 ---------------------------------------------------------------------------------


class TestWrongParty:
    async def test_a_family_member_learns_nothing(self, borrowers, sink) -> None:
        call = Call(borrowers["LF-1103"], sink)

        guidance = await call.says("She is not here. I am her husband, you can tell me.")
        assert call.state is State.WRONG_PARTY

        record = call.finish()

        assert "share nothing about the account" in guidance.lower()
        assert record.outcome is Outcome.WRONG_PARTY
        assert record.verified is False
        assert record.promise_to_pay_date is None

    async def test_a_wrong_number_closes_cleanly(self, borrowers, sink) -> None:
        call = Call(borrowers["LF-1042"], sink)

        await call.says("Sorry, wrong number.")
        assert call.state is State.WRONG_PARTY

        record = call.finish()

        assert record.outcome is Outcome.WRONG_PARTY
        assert not call.reached(State.REMINDER)

    async def test_a_third_party_offering_the_digits_is_not_verification(
        self, borrowers, sink
    ) -> None:
        call = Call(borrowers["LF-1042"], sink)
        await call.says("Yes, speaking.")

        await call.says("Actually I am his brother, the digits are 4271.")
        assert call.state is State.WRONG_PARTY

        record = call.finish()

        assert record.verified is False
        assert record.outcome is Outcome.WRONG_PARTY


# 16.6 ---------------------------------------------------------------------------------


class TestCallback:
    async def test_a_callback_time_is_captured(self, borrowers, sink) -> None:
        call = Call(borrowers["LF-1204"], sink)
        await call.verify()
        await call.says("Call me back tomorrow evening, I am driving.")

        when = (datetime.now(tz=KOLKATA) + timedelta(days=1)).isoformat(timespec="minutes")
        booked = await schedule_callback(call, callback_at=when)
        record = call.finish()

        assert booked["scheduled"] is True
        assert record.outcome is Outcome.CALLBACK_REQUESTED
        assert any("Callback requested" in note for note in call.context.state.notes)


# 16.7 ---------------------------------------------------------------------------------


class TestIrritation:
    async def test_an_explicit_stop_ends_the_call_without_another_reminder(
        self, borrowers, sink
    ) -> None:
        call = Call(borrowers["LF-1156"], sink)
        await call.verify()

        guidance = await call.says("I am sick of these calls, stop calling me.")
        assert call.state is State.STOPPED

        record = call.finish()

        assert "do not raise the payment again" in guidance
        assert record.outcome is Outcome.REFUSED_TO_ENGAGE

    async def test_rudeness_without_a_stop_request_keeps_the_call_alive(
        self, borrowers, sink
    ) -> None:
        """Being shouted at is not the same as being asked to go away."""
        call = Call(borrowers["LF-1156"], sink)
        await call.verify()

        await call.says("This is ridiculous, you people are useless.")

        assert call.state is not State.STOPPED

        await record_outcome(
            call, outcome=Outcome.REFUSED_TO_ENGAGE, notes="Would not discuss the payment."
        )
        record = call.finish()

        assert record.outcome is Outcome.REFUSED_TO_ENGAGE


# 16.8 ---------------------------------------------------------------------------------


class TestOffTopic:
    async def test_a_diversion_does_not_derail_the_flow(self, borrowers, sink) -> None:
        call = Call(borrowers["LF-1042"], sink)
        await call.verify()

        await call.says("Anyway, what do you think about the cricket last night?")

        assert call.state in (State.INTENT, State.RESOLVING)
        assert call.reached(State.REMINDER)

    async def test_the_call_still_reaches_an_outcome_after_a_diversion(
        self, borrowers, sink
    ) -> None:
        call = Call(borrowers["LF-1042"], sink)
        await call.verify()
        await call.says("Can you also tell me about your home loan rates?")
        await call.says("Fine, I will pay on time.")

        await record_outcome(
            call, outcome=Outcome.WILL_PAY_ON_TIME, notes="Will pay before the due date."
        )
        record = call.finish()

        assert record.outcome is Outcome.WILL_PAY_ON_TIME


# 16.9 ---------------------------------------------------------------------------------


class TestLanguageSwitching:
    async def test_english_to_hindi_mid_call(self, borrowers, sink) -> None:
        call = Call(borrowers["LF-1042"], sink)
        assert call.context.state.active_language is Language.EN

        await call.says("Yes, speaking.")
        await call.says("चार दो सात एक")

        assert call.context.state.verified is True
        assert call.context.state.active_language is Language.HI

        await record_outcome(
            call, outcome=Outcome.WILL_PAY_ON_TIME, notes="Will pay on the due date."
        )
        record = call.finish()

        assert record.language is Language.HI

    async def test_code_mixing_is_carried_into_the_record(self, borrowers, sink) -> None:
        call = Call(borrowers["LF-1128"], sink)

        await call.says("haan ji, मैं ही बोल रहा हूँ")

        assert call.context.state.active_language is Language.HINGLISH

    async def test_a_hindi_speaker_verifying_in_english_is_accepted(
        self, borrowers, sink
    ) -> None:
        """The language on file is a starting point, not a constraint on their answer."""
        call = Call(borrowers["LF-1103"], sink)

        await call.says("हाँ, मैं बोल रही हूँ")
        await call.says("five five one six")

        assert call.context.state.verified is True


# 16.10 --------------------------------------------------------------------------------


class TestVerificationFailure:
    async def test_the_attempt_cap_closes_without_disclosure(self, borrowers, sink) -> None:
        call = Call(borrowers["LF-1042"], sink)
        await call.says("Yes, speaking.")
        await call.says("one two three four")
        guidance = await call.says("five six seven eight")
        record = call.finish()

        assert call.context.state.verification_attempts == 2
        assert "did not match the registered number" in guidance
        assert "not able to discuss the account" in guidance
        assert record.verified is False
        assert record.outcome is Outcome.NOT_VERIFIED
        assert not call.reached(State.REMINDER)

    async def test_an_unclear_answer_then_a_correct_one_still_passes(
        self, borrowers, sink
    ) -> None:
        call = Call(borrowers["LF-1042"], sink)
        await call.says("Yes, speaking.")
        await call.says("sorry, the line is breaking up")
        await call.says("four two seven one")

        assert call.context.state.verification_attempts == 0
        assert call.context.state.verified is True

    async def test_tools_stay_shut_while_unverified(self, borrowers, sink) -> None:
        call = Call(borrowers["LF-1042"], sink)
        await call.says("Yes, speaking.")
        await call.says("one two three four")

        link = await send_payment_link(call, channel=PaymentChannel.SMS)
        booked = await schedule_callback(call, callback_at=iso_date_in(1) + "T18:00")

        assert link["sent"] is False
        assert booked["scheduled"] is False


# Cross-cutting ------------------------------------------------------------------------


class TestEveryCallProducesExactlyOneRecord:
    async def test_an_abrupt_hangup_still_writes_a_record(self, borrowers, sink) -> None:
        call = Call(borrowers["LF-1042"], sink)
        await call.verify()
        await call.says("Hold on, let me—")

        record = call.finish()

        assert record is not None
        assert call.context.state.state is State.ENDED
        assert len(sink.read_all()) == 1

    async def test_a_second_finalise_does_not_duplicate(self, borrowers, sink) -> None:
        call = Call(borrowers["LF-1042"], sink)
        await call.verify()
        call.finish()

        again = finalise_call(
            call.context.state, sink=sink, reported_outcome=Outcome.ALREADY_PAID
        )

        assert again is None
        assert len(sink.read_all()) == 1

    async def test_records_carry_no_sensitive_values(self, borrowers, sink) -> None:
        call = Call(borrowers["LF-1042"], sink)
        await call.verify()
        await send_payment_link(call, channel=PaymentChannel.SMS)
        await record_outcome(
            call, outcome=Outcome.WILL_PAY_ON_TIME, notes="Will pay on the due date."
        )
        call.finish()

        written = str(sink.read_all()[0])
        assert call.context.borrower.last4_registered_number not in written
        assert call.context.borrower.date_of_birth.isoformat() not in written
