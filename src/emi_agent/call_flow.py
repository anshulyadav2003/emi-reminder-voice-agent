"""The light state machine that decides what the call is allowed to do.

Pure logic — no I/O, no model call, no async — running inside hooks already in the turn path.

Owns what may happen, disclosure and tool use and whether the call is over, while the model
owns how it sounds. Anything with a privacy or compliance consequence lives here, because a
prompt is a request and this is a guarantee.
"""

from enum import StrEnum

from emi_agent.models import CallStateName, Outcome

State = CallStateName


class Trigger(StrEnum):
    """What moves the call forward. Every one is something code can observe."""

    RIGHT_PERSON_ON_LINE = "right_person_on_line"
    VERIFICATION_PASSED = "verification_passed"
    VERIFICATION_EXHAUSTED = "verification_exhausted"
    THIRD_PARTY_DETECTED = "third_party_detected"
    REMINDER_DELIVERED = "reminder_delivered"
    INTENT_NEEDS_ACTION = "intent_needs_action"
    INTENT_NEEDS_NO_ACTION = "intent_needs_no_action"
    BORROWER_RECONSIDERED = "borrower_reconsidered"
    RESOLUTION_COMPLETE = "resolution_complete"
    STOP_REQUESTED = "stop_requested"
    CALL_FINISHED = "call_finished"


class ToolName(StrEnum):
    """Tools the model can call. Gating them is a state-machine concern, not a tool concern."""

    FETCH_LOAN_DETAILS = "fetch_loan_details"
    SEND_PAYMENT_LINK = "send_payment_link"
    REQUEST_HUMAN_ESCALATION = "request_human_escalation"
    SCHEDULE_CALLBACK = "schedule_callback"
    RECORD_OUTCOME = "record_outcome"


class IllegalTransition(Exception):
    """A transition that the flow does not permit. A bug in our code, never in the model."""


TERMINAL = State.ENDED

#: States the call can still move from. `STOPPED` and `WRONG_PARTY` lead only to `ENDED`.
_ACTIVE = (
    State.GREETING,
    State.VERIFYING,
    State.REMINDER,
    State.INTENT,
    State.RESOLVING,
    State.CLOSING,
)

#: The transition table, as data. Every edge in the design diagram appears exactly once.
_TRANSITIONS: dict[tuple[State, Trigger], State] = {
    (State.GREETING, Trigger.RIGHT_PERSON_ON_LINE): State.VERIFYING,
    (State.GREETING, Trigger.THIRD_PARTY_DETECTED): State.WRONG_PARTY,
    (State.VERIFYING, Trigger.VERIFICATION_PASSED): State.REMINDER,
    (State.VERIFYING, Trigger.VERIFICATION_EXHAUSTED): State.CLOSING,
    (State.VERIFYING, Trigger.THIRD_PARTY_DETECTED): State.WRONG_PARTY,
    (State.REMINDER, Trigger.REMINDER_DELIVERED): State.INTENT,
    (State.INTENT, Trigger.INTENT_NEEDS_ACTION): State.RESOLVING,
    (State.INTENT, Trigger.INTENT_NEEDS_NO_ACTION): State.CLOSING,
    # The one backward edge: the borrower changes their mind after we started acting.
    (State.RESOLVING, Trigger.BORROWER_RECONSIDERED): State.INTENT,
    (State.RESOLVING, Trigger.RESOLUTION_COMPLETE): State.CLOSING,
    (State.CLOSING, Trigger.CALL_FINISHED): State.ENDED,
    (State.WRONG_PARTY, Trigger.CALL_FINISHED): State.ENDED,
    (State.STOPPED, Trigger.CALL_FINISHED): State.ENDED,
}

#: Honoured from anywhere the call is still live, so not spelled out one row per state.
_STOPPABLE = frozenset(_ACTIVE)

#: Disclosure is permitted only after verification, and only in states that come after it.
_DISCLOSURE_STATES = frozenset({State.REMINDER, State.INTENT, State.RESOLVING, State.CLOSING})

#: States in which the call is over and nothing further may be done.
_CLOSED_TO_TOOLS = frozenset({State.WRONG_PARTY, State.STOPPED, State.ENDED})

#: Act on the borrower's account, so they need a verified identity. Escalation is excluded:
#: flagging an unverified call for a human is safe and sometimes all that is left.
_TOOLS_REQUIRING_VERIFICATION = frozenset(
    {
        # Figures are not in the prompt, so unverified disclosure is impossible, not forbidden.
        ToolName.FETCH_LOAN_DETAILS,
        ToolName.SEND_PAYMENT_LINK,
        ToolName.SCHEDULE_CALLBACK,
    }
)

#: What to record when the state already tells the story and the model reported nothing.
_FALLBACK_OUTCOMES: dict[State, Outcome] = {
    State.GREETING: Outcome.NOT_VERIFIED,
    State.VERIFYING: Outcome.NOT_VERIFIED,
    State.WRONG_PARTY: Outcome.WRONG_PARTY,
    State.STOPPED: Outcome.REFUSED_TO_ENGAGE,
}


def advance(state: State, trigger: Trigger) -> State:
    """Return the state reached by applying `trigger`, or raise if that is not allowed."""
    if trigger is Trigger.STOP_REQUESTED:
        if state in _STOPPABLE:
            return State.STOPPED
        raise IllegalTransition(f"cannot stop from {state}")

    try:
        return _TRANSITIONS[(state, trigger)]
    except KeyError as exc:
        raise IllegalTransition(f"{trigger} is not valid from {state}") from exc


def can_advance(state: State, trigger: Trigger) -> bool:
    """Whether `trigger` is legal from `state`, without raising."""
    if trigger is Trigger.STOP_REQUESTED:
        return state in _STOPPABLE
    return (state, trigger) in _TRANSITIONS


def is_terminal(state: State) -> bool:
    return state is TERMINAL


def may_disclose(state: State, verified: bool) -> bool:
    """Whether loan details may be spoken right now.

    The most important gate in the system, and deliberately boring: two facts code knows.
    """
    return verified and state in _DISCLOSURE_STATES


def may_use_tool(tool: ToolName, state: State, verified: bool) -> bool:
    """Whether `tool` may run in the current state.

    Keyed on *what the state permits*, not its position in the flow: listing allowed tools per
    state left dead zones, where `CLOSING` refused a borrower who asked for a payment link.

    So if the agent may discuss the loan it may act on it, and verification stays the one hard
    gate, because that is the guardrail that actually matters.
    """
    if state in _CLOSED_TO_TOOLS:
        return False

    if tool is ToolName.REQUEST_HUMAN_ESCALATION:
        # No gate beyond a live call: the request can come at any point and only sets a flag.
        return True

    if tool is ToolName.RECORD_OUTCOME:
        # No borrower-visible effect, so an early-ending call still carries the model's reading.
        return True

    if tool in _TOOLS_REQUIRING_VERIFICATION:
        return verified and state in _DISCLOSURE_STATES

    return False


def fallback_outcome(state: State, verified: bool) -> Outcome | None:
    """The outcome implied by the state itself, if any.

    None where the state cannot say: `RESOLVING` covers promise, dispute and hardship alike.
    """
    outcome = _FALLBACK_OUTCOMES.get(state)
    if outcome is not None:
        return outcome
    if not verified:
        return Outcome.NOT_VERIFIED
    return None


def active_states() -> tuple[State, ...]:
    """The states from which the call can still progress. Exposed for tests."""
    return _ACTIVE


def transitions() -> dict[tuple[State, Trigger], State]:
    """A copy of the transition table. Exposed for tests."""
    return dict(_TRANSITIONS)
