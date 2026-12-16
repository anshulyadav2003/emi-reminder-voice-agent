"""The mock tools the model can call.

Three act on the borrower's behalf; `record_outcome` is bookkeeping they cannot observe.

- **They never raise.** An exception becomes dead air, so every failure comes back as a
  result the agent can speak about honestly.
- **They check their own preconditions** against the state machine, returning a refusal as a
  speakable reason rather than an error.
- **No tool takes a borrower id.** It comes from call state, so the model cannot act on the
  wrong borrower.
"""

import asyncio
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from uuid import uuid4

from livekit.agents import RunContext, function_tool

from emi_agent import call_flow
from emi_agent.config import Settings
from emi_agent.models import (
    Borrower,
    CallState,
    EscalationReason,
    Outcome,
    PaymentChannel,
)
from emi_agent.outcomes import DateRejected, today_in, validate_promise_date
from emi_agent.prompt import spoken_amount, spoken_date

#: Electron speaks its own filler as the call is issued; this covers a tool that drags on.
FILLER_DELAY_S = 1.5

#: A callback further out than this is more likely a mishearing than an intention.
MAX_CALLBACK_HORIZON_DAYS = 14


@dataclass
class CallContext:
    """What the tools can see. Attached to the session as `userdata`.

    `reported_outcome` and `reported_notes` are the model's two judgment calls; everything
    else a tool touches is a code-owned flag on `state`.
    """

    settings: Settings
    borrower: Borrower
    state: CallState
    reported_outcome: Outcome | None = None
    reported_notes: str = ""
    tool_failures: list[str] = field(default_factory=list)
    #: Digits left over from a verification turn that closed mid-number. Never logged.
    verification_carry: str = ""
    #: Set once the call is closed; the session hangs up after speaking so the goodbye lands.
    hang_up_after_speech: bool = False


@function_tool
async def fetch_loan_details(ctx: RunContext[CallContext]) -> dict:
    """Look up the EMI amount and due date for this borrower.

    Call this once, after their identity is confirmed and before giving the reminder. The
    figures are not available to you until then.
    """
    call = ctx.userdata
    refusal = _refuse_if_not_allowed(call, call_flow.ToolName.FETCH_LOAN_DETAILS)
    if refusal:
        return {"available": False, "reason": refusal}

    failed = await _simulate_provider(ctx, "Let me pull that up.")
    if failed:
        call.tool_failures.append("loan lookup")
        return {
            "available": False,
            "reason": "the account system did not respond, so a colleague should follow up",
        }

    borrower = call.borrower
    timing = (
        f"overdue by {borrower.days_overdue} days, due on {spoken_date(borrower.due_date)}"
        if borrower.is_overdue
        else f"due on {spoken_date(borrower.due_date)}"
    )
    return {
        "available": True,
        "loan_type": borrower.loan_type,
        # Spoken form alongside the figure, so the agent says it the way a person would.
        "emi_amount_spoken": spoken_amount(borrower.emi_amount),
        "emi_amount": str(borrower.emi_amount),
        "timing": timing,
        "days_overdue": borrower.days_overdue,
    }


@function_tool
async def send_payment_link(ctx: RunContext[CallContext], channel: PaymentChannel) -> dict:
    """Send the borrower a link to pay the EMI.

    Args:
        channel: Where to send it, either sms or whatsapp.
    """
    call = ctx.userdata
    refusal = _refuse_if_not_allowed(call, call_flow.ToolName.SEND_PAYMENT_LINK)
    if refusal:
        return {"sent": False, "reason": refusal}

    failed = await _simulate_provider(ctx, "Just sending that across now.")
    if failed:
        call.tool_failures.append("payment link")
        call.state.add_note("Payment link could not be sent; needs a colleague to follow up.")
        return {
            "sent": False,
            "reason": "the payment system did not respond, so a colleague should follow up",
        }

    call.state.payment_link_sent = True
    # `str()` not `.value`: the framework may hand us a bare string, and tools must not raise.
    call.state.add_note(f"Payment link sent by {channel}.")
    return {
        "sent": True,
        "reference": f"PL-{uuid4().hex[:8].upper()}",
        "channel": str(channel),
        # Never echo the registered number: its last four digits are the verification factor.
        "destination": "the registered number on file",
        "sent_at": _now(call).isoformat(timespec="seconds"),
    }


@function_tool
async def request_human_escalation(
    ctx: RunContext[CallContext], reason: EscalationReason
) -> dict:
    """Flag the call for a human colleague to pick up.

    Use for a disputed amount, a borrower in financial hardship, or an explicit request to
    speak to a person. This is the only authority the agent has on these: it cannot agree
    to waivers, discounts, restructuring, or fee reversals.

    Args:
        reason: Why a human is needed — dispute, hardship, or requested.
    """
    call = ctx.userdata
    refusal = _refuse_if_not_allowed(call, call_flow.ToolName.REQUEST_HUMAN_ESCALATION)
    if refusal:
        return {"queued": False, "reason": refusal}

    failed = await _simulate_provider(ctx, "Let me get that logged for you.")

    # Set even when the queue fails: losing an escalation to a mock hiccup is the worst outcome.
    call.state.escalate_to_human = True
    call.state.escalation_reason = EscalationReason(reason)
    # No prose note: the flag and the model's notes already say this, and build_record
    # dedupes only exact repeats.

    if failed:
        call.tool_failures.append("escalation")
        return {
            "queued": True,
            "reason": "logged locally; the queue was slow to confirm",
            "escalation_reason": str(reason),
        }

    return {
        "queued": True,
        "reference": f"ESC-{uuid4().hex[:8].upper()}",
        "escalation_reason": str(reason),
        "queued_at": _now(call).isoformat(timespec="seconds"),
    }


@function_tool
async def schedule_callback(ctx: RunContext[CallContext], callback_at: str) -> dict:
    """Book a time to call the borrower back.

    Args:
        callback_at: When to call, as an ISO 8601 date and time in the borrower's local
            timezone, for example 2026-12-16T18:30. Resolve phrases like "tomorrow evening"
            against today's date before calling.
    """
    call = ctx.userdata
    refusal = _refuse_if_not_allowed(call, call_flow.ToolName.SCHEDULE_CALLBACK)
    if refusal:
        return {"scheduled": False, "reason": refusal}

    try:
        when = _validate_callback(callback_at, call)
    except DateRejected as rejected:
        return {"scheduled": False, "reason": rejected.reason}

    failed = await _simulate_provider(ctx, "One moment while I put that in the diary.")
    if failed:
        call.tool_failures.append("callback")
        call.state.add_note("Callback could not be booked; needs a colleague to follow up.")
        return {
            "scheduled": False,
            "reason": "the scheduling system did not respond, so a colleague should follow up",
        }

    call.state.callback_at = when
    call.state.add_note(f"Callback requested for {when.isoformat(timespec='minutes')}.")
    if call.reported_outcome is None:
        call.reported_outcome = Outcome.CALLBACK_REQUESTED

    return {
        "scheduled": True,
        "reference": f"CB-{uuid4().hex[:8].upper()}",
        "callback_at": when.isoformat(timespec="minutes"),
    }


@function_tool
async def record_outcome(
    ctx: RunContext[CallContext],
    outcome: Outcome,
    notes: str,
    promise_to_pay_date: str | None = None,
) -> dict:
    """Record how the call concluded, before closing it.

    Args:
        outcome: What the borrower said they would do.
        notes: One or two short factual sentences a colleague would need. No account
            details, no verification digits, no transcript.
        promise_to_pay_date: The date the borrower committed to, as ISO 8601
            (for example 2026-12-22). Only set this when they named a date.
    """
    call = ctx.userdata
    refusal = _refuse_if_not_allowed(call, call_flow.ToolName.RECORD_OUTCOME)
    if refusal:
        return {"accepted": False, "reason": refusal}

    if promise_to_pay_date:
        try:
            resolved = validate_promise_date(
                promise_to_pay_date, today_in(call.settings.agent.tzinfo)
            )
        except DateRejected as rejected:
            # Handed back so the agent asks, rather than storing a date nobody agreed to.
            return {"accepted": False, "reason": rejected.reason}
        call.state.promise_to_pay_date = resolved

    try:
        # Coerced here, not at shutdown: an unrecognised value becomes a question on the call.
        call.reported_outcome = Outcome(outcome)
    except ValueError:
        return {"accepted": False, "reason": "that outcome was not one of the recognised ones"}

    call.reported_notes = notes.strip()
    # Armed here, not on a state transition, because transitions only fire from the user turn
    # hook: without it the call stayed open past the closing line and the model repeated it.
    call.hang_up_after_speech = True
    return {"accepted": True, "outcome": str(outcome)}


ALL_TOOLS = [
    fetch_loan_details,
    send_payment_link,
    request_human_escalation,
    schedule_callback,
    record_outcome,
]


def _refuse_if_not_allowed(call: CallContext, tool: call_flow.ToolName) -> str | None:
    """Return a speakable refusal if this tool may not run right now."""
    if call_flow.may_use_tool(tool, call.state.state, call.state.verified):
        return None

    needs_identity = tool in (
        call_flow.ToolName.FETCH_LOAN_DETAILS,
        call_flow.ToolName.SEND_PAYMENT_LINK,
        call_flow.ToolName.SCHEDULE_CALLBACK,
    )
    if needs_identity and not call.state.verified:
        return "this needs the borrower's identity confirmed first"
    return "this cannot be done at this point in the call"


async def _simulate_provider(ctx: RunContext[CallContext], filler: str) -> bool:
    """Fake a provider round trip. Returns True when the call should be treated as failed.

    Wrapped in `with_filler` so a slow tool produces speech rather than silence; latency is
    non-zero by default so this path stays exercised.
    """
    simulation = ctx.userdata.settings.tools

    if simulation.simulated_latency_ms:
        async with ctx.with_filler(filler, delay=FILLER_DELAY_S):
            await asyncio.sleep(simulation.simulated_latency_ms / 1000)

    return simulation.failure_rate > 0 and random.random() < simulation.failure_rate


def _validate_callback(raw: str, call: CallContext) -> datetime:
    tz = call.settings.agent.tzinfo
    try:
        parsed = datetime.fromisoformat(raw.strip())
    except (ValueError, AttributeError) as exc:
        raise DateRejected(
            "that time did not come through clearly, so it needs asking again"
        ) from exc

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=tz)

    now = datetime.now(tz=tz)
    if parsed <= now:
        raise DateRejected("the time given has already passed, so it needs confirming")
    if parsed - now > timedelta(days=MAX_CALLBACK_HORIZON_DAYS):
        raise DateRejected(
            f"the time given is more than {MAX_CALLBACK_HORIZON_DAYS} days away,"
            " so it needs confirming"
        )
    return parsed


def _now(call: CallContext) -> datetime:
    return datetime.now(tz=call.settings.agent.tzinfo)


def build_call_state(
    *, call_id: str, borrower: Borrower, started_at: datetime | None = None, tz=None
) -> CallState:
    """Fresh state for a call, opening in the borrower's preferred language."""
    return CallState(
        call_id=call_id,
        borrower_id=borrower.borrower_id,
        active_language=borrower.preferred_language,
        started_at=started_at or datetime.now(tz=tz),
    )
