"""The state machine carries the guardrails, so its invariants are tested exhaustively."""

import itertools

import pytest

from emi_agent.call_flow import (
    IllegalTransition,
    State,
    ToolName,
    Trigger,
    active_states,
    advance,
    can_advance,
    fallback_outcome,
    is_terminal,
    may_disclose,
    may_use_tool,
    transitions,
)
from emi_agent.models import Outcome


class TestHappyPath:
    def test_the_full_route_reaches_ended(self) -> None:
        state = State.GREETING
        for trigger in (
            Trigger.RIGHT_PERSON_ON_LINE,
            Trigger.VERIFICATION_PASSED,
            Trigger.REMINDER_DELIVERED,
            Trigger.INTENT_NEEDS_ACTION,
            Trigger.RESOLUTION_COMPLETE,
            Trigger.CALL_FINISHED,
        ):
            state = advance(state, trigger)
        assert state is State.ENDED
        assert is_terminal(state)

    def test_intent_can_close_without_resolving(self) -> None:
        state = advance(State.INTENT, Trigger.INTENT_NEEDS_NO_ACTION)
        assert state is State.CLOSING

    def test_resolving_is_the_only_backward_edge(self) -> None:
        assert advance(State.RESOLVING, Trigger.BORROWER_RECONSIDERED) is State.INTENT

        backward = {
            (origin, destination)
            for (origin, _), destination in transitions().items()
            if _on_happy_path(origin)
            and _on_happy_path(destination)
            and _order(destination) < _order(origin)
        }
        assert backward == {(State.RESOLVING, State.INTENT)}


class TestDisclosureGate:
    def test_reminder_is_unreachable_while_unverified(self) -> None:
        """The single most important invariant in the system."""
        reaching_reminder = [
            (origin, trigger)
            for (origin, trigger), destination in transitions().items()
            if destination is State.REMINDER
        ]
        assert reaching_reminder == [(State.VERIFYING, Trigger.VERIFICATION_PASSED)]
        assert not can_advance(State.VERIFYING, Trigger.REMINDER_DELIVERED)

    @pytest.mark.parametrize("state", list(State))
    def test_nothing_discloses_while_unverified(self, state: State) -> None:
        assert may_disclose(state, verified=False) is False

    @pytest.mark.parametrize(
        "state",
        [State.REMINDER, State.INTENT, State.RESOLVING, State.CLOSING],
    )
    def test_verified_post_verification_states_may_disclose(self, state: State) -> None:
        assert may_disclose(state, verified=True) is True

    @pytest.mark.parametrize(
        "state",
        [State.GREETING, State.VERIFYING, State.WRONG_PARTY, State.STOPPED, State.ENDED],
    )
    def test_other_states_never_disclose_even_when_verified(self, state: State) -> None:
        assert may_disclose(state, verified=True) is False


class TestStopRequest:
    @pytest.mark.parametrize("state", active_states())
    def test_stop_is_honoured_from_every_live_state(self, state: State) -> None:
        assert advance(state, Trigger.STOP_REQUESTED) is State.STOPPED

    def test_stopped_only_leads_to_ended(self) -> None:
        outgoing = {
            destination
            for (origin, _), destination in transitions().items()
            if origin is State.STOPPED
        }
        assert outgoing == {State.ENDED}

        for trigger in Trigger:
            if trigger is Trigger.CALL_FINISHED:
                continue
            assert not can_advance(State.STOPPED, trigger), trigger

    def test_a_stopped_call_cannot_be_stopped_again(self) -> None:
        with pytest.raises(IllegalTransition, match="cannot stop"):
            advance(State.STOPPED, Trigger.STOP_REQUESTED)

    def test_an_ended_call_cannot_be_stopped(self) -> None:
        with pytest.raises(IllegalTransition, match="cannot stop"):
            advance(State.ENDED, Trigger.STOP_REQUESTED)


class TestIllegalTransitions:
    def test_every_pair_outside_the_table_is_rejected(self) -> None:
        table = transitions()
        for state, trigger in itertools.product(State, Trigger):
            legal = (state, trigger) in table or (
                trigger is Trigger.STOP_REQUESTED and state in active_states()
            )
            if legal:
                continue
            with pytest.raises(IllegalTransition):
                advance(state, trigger)

    def test_ended_is_a_dead_end(self) -> None:
        for trigger in Trigger:
            assert not can_advance(State.ENDED, trigger), trigger

    def test_verification_cannot_be_skipped_from_greeting(self) -> None:
        assert not can_advance(State.GREETING, Trigger.VERIFICATION_PASSED)
        assert not can_advance(State.GREETING, Trigger.REMINDER_DELIVERED)


class TestToolGating:
    """Gating is keyed on what a state permits, not on its position in the flow.

    The positional version left dead zones — verified and free to discuss the loan in
    `REMINDER` but unable to send a link, and a borrower asking for one in `CLOSING` being
    refused. Both looked to the borrower like the agent randomly declining to act.
    """

    @pytest.mark.parametrize(
        "tool",
        [
            ToolName.FETCH_LOAN_DETAILS,
            ToolName.SEND_PAYMENT_LINK,
            ToolName.SCHEDULE_CALLBACK,
        ],
    )
    @pytest.mark.parametrize(
        "state", [State.REMINDER, State.INTENT, State.RESOLVING, State.CLOSING]
    )
    def test_account_tools_work_anywhere_disclosure_is_allowed(
        self, tool: ToolName, state: State
    ) -> None:
        assert may_use_tool(tool, state, verified=True) is True

    @pytest.mark.parametrize(
        "tool",
        [
            ToolName.FETCH_LOAN_DETAILS,
            ToolName.SEND_PAYMENT_LINK,
            ToolName.SCHEDULE_CALLBACK,
        ],
    )
    @pytest.mark.parametrize("state", list(State))
    def test_account_tools_always_need_verification(self, tool: ToolName, state: State) -> None:
        """The one hard gate. Nothing touches the account for an unconfirmed caller."""
        assert may_use_tool(tool, state, verified=False) is False

    @pytest.mark.parametrize(
        "state",
        [State.GREETING, State.VERIFYING, State.REMINDER, State.INTENT, State.RESOLVING],
    )
    def test_escalation_is_available_throughout_a_live_call(self, state: State) -> None:
        """An explicit request for a human can arrive at any point, and it only sets a flag."""
        assert may_use_tool(ToolName.REQUEST_HUMAN_ESCALATION, state, verified=False) is True

    @pytest.mark.parametrize(
        "state",
        [State.GREETING, State.VERIFYING, State.REMINDER, State.INTENT, State.CLOSING],
    )
    def test_recording_an_outcome_is_available_throughout(self, state: State) -> None:
        """Bookkeeping with no borrower-visible effect, so a call ending early still reports."""
        assert may_use_tool(ToolName.RECORD_OUTCOME, state, verified=False) is True

    @pytest.mark.parametrize("state", list(State))
    @pytest.mark.parametrize("verified", [True, False])
    def test_the_loan_lookup_opens_exactly_when_disclosure_does(
        self, state: State, verified: bool
    ) -> None:
        """The figures live behind this tool and nowhere else, so the two gates are one gate.

        If the lookup ever opened earlier than disclosure, the model would be holding an
        amount it has been told not to say — a situation the prompt alone has to police.
        """
        assert may_use_tool(ToolName.FETCH_LOAN_DETAILS, state, verified) is may_disclose(
            state, verified
        )

    @pytest.mark.parametrize("tool", list(ToolName))
    @pytest.mark.parametrize("state", [State.WRONG_PARTY, State.STOPPED, State.ENDED])
    def test_nothing_runs_once_the_call_is_over(self, tool: ToolName, state: State) -> None:
        assert may_use_tool(tool, state, verified=True) is False


class TestFallbackOutcome:
    @pytest.mark.parametrize(
        ("state", "verified", "expected"),
        [
            (State.GREETING, False, Outcome.NOT_VERIFIED),
            (State.VERIFYING, False, Outcome.NOT_VERIFIED),
            (State.WRONG_PARTY, False, Outcome.WRONG_PARTY),
            (State.WRONG_PARTY, True, Outcome.WRONG_PARTY),
            (State.STOPPED, True, Outcome.REFUSED_TO_ENGAGE),
            (State.REMINDER, False, Outcome.NOT_VERIFIED),
        ],
    )
    def test_states_that_tell_the_whole_story(
        self, state: State, verified: bool, expected: Outcome
    ) -> None:
        assert fallback_outcome(state, verified) is expected

    @pytest.mark.parametrize(
        "state", [State.REMINDER, State.INTENT, State.RESOLVING, State.CLOSING]
    )
    def test_verified_mid_call_states_need_the_conversation(self, state: State) -> None:
        assert fallback_outcome(state, verified=True) is None


#: The happy path in order. Off-ramp states are excluded: `WRONG_PARTY → ENDED` is not a
#: backward edge, it is a different route to the same terminus.
_HAPPY_PATH = (
    State.GREETING,
    State.VERIFYING,
    State.REMINDER,
    State.INTENT,
    State.RESOLVING,
    State.CLOSING,
    State.ENDED,
)


def _on_happy_path(state: State) -> bool:
    return state in _HAPPY_PATH


def _order(state: State) -> int:
    """Position along the happy path, for detecting backward edges."""
    return _HAPPY_PATH.index(state)
