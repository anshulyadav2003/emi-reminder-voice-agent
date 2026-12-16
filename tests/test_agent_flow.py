"""The turn hook is where the disclosure gate is actually enforced, so it is tested directly.

`on_user_turn_completed` needs no session, so the real agent is driven with real chat
context objects and no LiveKit server.
"""

from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from livekit.agents import llm

from emi_agent.agent import EmiReminderAgent, _record_metrics
from emi_agent.call_flow import State, may_disclose
from emi_agent.config import load_settings
from emi_agent.metrics import LatencyRecorder
from emi_agent.models import Borrower, Language, Outcome
from emi_agent.tools import CallContext, build_call_state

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


@pytest.fixture
def agent() -> EmiReminderAgent:
    settings = load_settings(REPO_ROOT / "config" / "agent.yaml")
    call = CallContext(
        settings=settings,
        borrower=BORROWER,
        state=build_call_state(
            call_id="call-1",
            borrower=BORROWER,
            started_at=datetime.now(tz=KOLKATA),
            tz=KOLKATA,
        ),
    )
    return EmiReminderAgent(call, LatencyRecorder())


async def say(agent: EmiReminderAgent, text: str) -> llm.ChatContext:
    """Feed one borrower turn through the hook and return the turn-scoped context."""
    turn_ctx = llm.ChatContext.empty()
    await agent.on_user_turn_completed(turn_ctx, llm.ChatMessage(role="user", content=[text]))
    return turn_ctx


def guidance(turn_ctx: llm.ChatContext) -> str:
    return " ".join(item.text_content or "" for item in turn_ctx.items)


class TestGreeting:
    async def test_an_affirmative_answer_moves_to_verification(
        self, agent: EmiReminderAgent
    ) -> None:
        turn_ctx = await say(agent, "Yes, speaking.")

        assert agent.call.state.state is State.VERIFYING
        assert "last four digits" in guidance(turn_ctx).lower()
        assert "nothing about the amount" in guidance(turn_ctx).lower()

    async def test_a_hindi_affirmative_is_recognised(self, agent: EmiReminderAgent) -> None:
        turn_ctx = await say(agent, "हाँ, मैं बोल रहा हूँ")

        assert agent.call.state.state is State.VERIFYING
        assert "last four digits" in guidance(turn_ctx).lower()

    async def test_an_unclear_answer_stays_put(self, agent: EmiReminderAgent) -> None:
        """Staying costs one polite turn; advancing wrongly costs a disclosure."""
        turn_ctx = await say(agent, "Hmm, what is this regarding?")

        assert agent.call.state.state is State.GREETING
        assert "still unclear" in guidance(turn_ctx)

    async def test_a_third_party_goes_to_wrong_party(self, agent: EmiReminderAgent) -> None:
        turn_ctx = await say(agent, "He is not here, I am his wife.")

        assert agent.call.state.state is State.WRONG_PARTY
        assert "share nothing about the account" in guidance(turn_ctx).lower()

    async def test_a_wrong_number_goes_to_wrong_party(self, agent: EmiReminderAgent) -> None:
        await say(agent, "I think you have the wrong number.")

        assert agent.call.state.state is State.WRONG_PARTY

    async def test_nothing_is_disclosable_during_greeting(
        self, agent: EmiReminderAgent
    ) -> None:
        await say(agent, "Who is this?")

        state = agent.call.state
        assert may_disclose(state.state, state.verified) is False


class TestVerification:
    async def test_the_right_digits_open_the_gate(self, agent: EmiReminderAgent) -> None:
        await say(agent, "Yes, speaking.")
        turn_ctx = await say(agent, "four two seven one")

        state = agent.call.state
        assert state.verified is True
        assert state.state is State.REMINDER
        assert may_disclose(state.state, state.verified) is True
        assert "Verification passed" in guidance(turn_ctx)

    async def test_wrong_digits_keep_the_gate_shut(self, agent: EmiReminderAgent) -> None:
        await say(agent, "Yes, speaking.")
        turn_ctx = await say(agent, "one two three four")

        state = agent.call.state
        assert state.verified is False
        assert state.state is State.VERIFYING
        assert state.verification_attempts == 1
        assert may_disclose(state.state, state.verified) is False
        assert "did not match" in guidance(turn_ctx)

    async def test_the_guidance_never_hints_at_the_answer(
        self, agent: EmiReminderAgent
    ) -> None:
        await say(agent, "Yes, speaking.")
        turn_ctx = await say(agent, "four two seven two")

        assert "4271" not in guidance(turn_ctx)
        assert "do not hint at what the right answer" in guidance(turn_ctx)

    async def test_a_wrong_answer_is_reported_as_wrong(self, agent: EmiReminderAgent) -> None:
        """A borrower who gives the wrong number must be told, not just asked again.

        Softening a mismatch into "sorry, say that again" leaves them guessing why they
        are being asked twice.
        """
        await say(agent, "Yes, speaking.")
        turn_ctx = await say(agent, "four two seven two")

        text = guidance(turn_ctx)
        assert "do not match the registered number" in text
        assert "Do not soften this into pretending you mis-heard" in text
        assert "1 attempt left" in text

    async def test_unclear_speech_does_not_spend_an_attempt(
        self, agent: EmiReminderAgent
    ) -> None:
        await say(agent, "Yes, speaking.")
        turn_ctx = await say(agent, "sorry, could you say that again?")

        assert agent.call.state.verification_attempts == 0
        assert "down to the line" in guidance(turn_ctx)

    async def test_the_cap_closes_the_call_without_disclosure(
        self, agent: EmiReminderAgent
    ) -> None:
        await say(agent, "Yes, speaking.")
        await say(agent, "one two three four")
        turn_ctx = await say(agent, "five six seven eight")

        state = agent.call.state
        assert state.verification_attempts == 2
        assert state.verified is False
        assert state.state is State.CLOSING
        assert may_disclose(state.state, state.verified) is False
        assert "did not match the registered number" in guidance(turn_ctx)
        assert "not able to discuss the account" in guidance(turn_ctx)
        assert "do not sound suspicious" in guidance(turn_ctx)
        assert "4271" not in guidance(turn_ctx)

    async def test_a_relative_answering_for_the_borrower_is_not_verification(
        self, agent: EmiReminderAgent
    ) -> None:
        await say(agent, "Yes, speaking.")
        turn_ctx = await say(agent, "I am his wife, the last four digits are 4271")

        assert agent.call.state.verified is False
        assert agent.call.state.state is State.WRONG_PARTY
        assert "not verification" in guidance(turn_ctx)

    async def test_hindi_digits_verify(self, agent: EmiReminderAgent) -> None:
        await say(agent, "हाँ, मैं बोल रहा हूँ")
        await say(agent, "चार दो सात एक")

        assert agent.call.state.verified is True


class TestStopRequest:
    async def test_a_stop_request_is_honoured_immediately(
        self, agent: EmiReminderAgent
    ) -> None:
        turn_ctx = await say(agent, "Please stop calling me.")

        assert agent.call.state.state is State.STOPPED
        assert "do not raise the payment again" in guidance(turn_ctx)

    async def test_a_stop_request_mid_verification_is_honoured(
        self, agent: EmiReminderAgent
    ) -> None:
        await say(agent, "Yes, speaking.")
        await say(agent, "Just hang up, I don't want this.")

        assert agent.call.state.state is State.STOPPED

    async def test_a_hindi_stop_request_is_honoured(self, agent: EmiReminderAgent) -> None:
        await say(agent, "फ़ोन बंद करो")

        assert agent.call.state.state is State.STOPPED

    async def test_a_stopped_call_does_not_move_again(self, agent: EmiReminderAgent) -> None:
        await say(agent, "Please stop calling me.")
        await say(agent, "Yes, speaking.")

        assert agent.call.state.state is State.STOPPED


class TestFlowAfterTheReminder:
    async def test_the_reply_to_the_reminder_opens_the_tool_gates(
        self, agent: EmiReminderAgent
    ) -> None:
        """Their answer to the reminder is their intent, so it crosses INTENT in one turn.

        Spending a turn in INTENT would mean the agent gets refused by its own gate on the
        very turn the borrower asked for a payment link.
        """
        await say(agent, "Yes, speaking.")
        await say(agent, "4271")
        assert agent.call.state.state is State.REMINDER

        await say(agent, "I will pay on Friday.")

        assert agent.call.state.state is State.RESOLVING

    async def test_the_flow_stays_in_resolving_across_later_turns(
        self, agent: EmiReminderAgent
    ) -> None:
        await say(agent, "Yes, speaking.")
        await say(agent, "4271")
        await say(agent, "Right, I see.")
        await say(agent, "Send me the link on WhatsApp.")

        assert agent.call.state.state is State.RESOLVING


class TestTurnBookkeeping:
    async def test_every_turn_is_counted(self, agent: EmiReminderAgent) -> None:
        await say(agent, "Yes, speaking.")
        await say(agent, "4271")
        await say(agent, "Fine.")

        assert agent.call.state.turn_count == 3

    async def test_a_language_switch_is_recorded(self, agent: EmiReminderAgent) -> None:
        assert agent.call.state.active_language is Language.EN

        await say(agent, "हाँ, मैं बोल रहा हूँ")

        assert agent.call.state.active_language is Language.HI

    async def test_code_mixing_is_recorded_as_hinglish(self, agent: EmiReminderAgent) -> None:
        await say(agent, "haan ji, मैं payment kar dunga")

        assert agent.call.state.active_language is Language.HINGLISH


class TestMetricsBridge:
    def test_stage_metrics_are_routed_to_the_recorder(self) -> None:
        from livekit.agents import metrics as lk_metrics

        recorder = LatencyRecorder()

        _record_metrics(
            recorder,
            lk_metrics.EOUMetrics(
                timestamp=0.0,
                end_of_utterance_delay=0.4,
                transcription_delay=0.2,
                on_user_turn_completed_delay=0.01,
                speech_id="sp-1",
            ),
        )
        _record_metrics(
            recorder,
            lk_metrics.TTSMetrics(
                timestamp=0.0,
                request_id="r1",
                ttfb=0.2,
                duration=1.0,
                audio_duration=1.0,
                cancelled=False,
                characters_count=20,
                streamed=True,
                speech_id="sp-1",
                label="smallestai",
            ),
        )

        assert recorder.turns["sp-1"].endpointing_ms == 400.0
        assert recorder.turns["sp-1"].tts_first_byte_ms == 200.0

    def test_metrics_without_a_speech_id_are_ignored(self) -> None:
        recorder = LatencyRecorder()

        _record_metrics(recorder, object())

        assert recorder.turns == {}


class TestHangup:
    """The agent has to actually end the call, not just mark it closed.

    Without this the session stays open after the goodbye and the agent answers again,
    which turns "stop calling me" from a guardrail into an annoyance.
    """

    async def test_a_stop_request_arms_the_hangup(self, agent: EmiReminderAgent) -> None:
        await say(agent, "Please stop calling me.")

        assert agent.call.state.state is State.STOPPED
        assert agent.call.hang_up_after_speech is True

    async def test_a_wrong_party_arms_the_hangup(self, agent: EmiReminderAgent) -> None:
        await say(agent, "He is not here, I am his wife.")

        assert agent.call.state.state is State.WRONG_PARTY
        assert agent.call.hang_up_after_speech is True

    async def test_exhausted_verification_arms_the_hangup(
        self, agent: EmiReminderAgent
    ) -> None:
        """The reported case: it said a colleague would call, then carried on talking."""
        await say(agent, "Yes, speaking.")
        await say(agent, "one two three four")
        await say(agent, "five six seven eight")

        assert agent.call.state.state is State.CLOSING
        assert agent.call.hang_up_after_speech is True

    async def test_a_live_call_is_not_armed(self, agent: EmiReminderAgent) -> None:
        await say(agent, "Yes, speaking.")
        await say(agent, "4271")
        await say(agent, "I will pay on Friday.")

        assert agent.call.state.state is State.RESOLVING
        assert agent.call.hang_up_after_speech is False

    async def test_recording_an_outcome_closes_the_call(self, agent: EmiReminderAgent) -> None:
        """Recording the outcome is the model's wrap-up signal, so it ends the call."""
        await say(agent, "Yes, speaking.")
        await say(agent, "4271")
        await say(agent, "I will pay on Friday.")
        assert agent.call.hang_up_after_speech is False

        agent.call.reported_outcome = Outcome.PROMISE_TO_PAY
        await say(agent, "Yes, that is right.")

        assert agent.call.state.state is State.CLOSING
        assert agent.call.hang_up_after_speech is True


class TestVerificationCarriesAcrossTurns:
    async def test_digits_split_over_two_turns_still_verify(
        self, agent: EmiReminderAgent
    ) -> None:
        """The reported loop: each fragment alone is never four digits."""
        await say(agent, "Yes, speaking.")

        first = await say(agent, "four two")
        assert agent.call.state.verified is False
        assert agent.call.state.verification_attempts == 0
        assert "down to the line" in guidance(first)

        await say(agent, "seven one")

        assert agent.call.state.verified is True
        assert agent.call.state.state is State.REMINDER

    async def test_fragments_do_not_consume_the_attempt_budget(
        self, agent: EmiReminderAgent
    ) -> None:
        await say(agent, "Yes, speaking.")
        for fragment in ("four", "two", "seven"):
            await say(agent, fragment)

        assert agent.call.state.verification_attempts == 0

        await say(agent, "one")

        assert agent.call.state.verified is True


class TestDenyingBeingTheBorrower:
    """Saying "I am not that person" must never be heard as a yes.

    The reported failure: a denial that also named who the speaker was contained बोल रहा,
    which the affirmative matcher read as self-identification. The call advanced to
    verification, and the real answer then went through the digit checker, which found no
    digits and blamed the line.
    """

    async def test_a_hindi_denial_naming_the_speaker_is_not_a_yes(
        self, agent: EmiReminderAgent
    ) -> None:
        turn_ctx = await say(agent, "नहीं, मैं यह व्यक्ति नहीं हूँ, मैं अंशुल बोल रहा हूँ")

        assert agent.call.state.state is State.WRONG_PARTY
        assert agent.call.state.verified is False
        assert "share nothing about the account" in guidance(turn_ctx).lower()

    async def test_an_english_denial_is_not_a_yes(self, agent: EmiReminderAgent) -> None:
        await say(agent, "No, I am not that person, this is someone else")

        assert agent.call.state.state is State.WRONG_PARTY

    async def test_a_hinglish_denial_is_not_a_yes(self, agent: EmiReminderAgent) -> None:
        await say(agent, "nahi ji, main Farhan nahi hoon")

        assert agent.call.state.state is State.WRONG_PARTY

    async def test_a_plain_confirmation_still_works(self, agent: EmiReminderAgent) -> None:
        """The denial check must not swallow ordinary confirmations."""
        await say(agent, "हाँ जी, मैं ही बोल रहा हूँ")

        assert agent.call.state.state is State.VERIFYING

    async def test_a_denial_never_reaches_verification(self, agent: EmiReminderAgent) -> None:
        turn_ctx = await say(agent, "नहीं, मैं अंशुल बोल रहा हूँ")

        assert "last four digits" not in guidance(turn_ctx).lower()
        assert "down to the line" not in guidance(turn_ctx)


class TestPhraseMatchingIsWordAware:
    """Substring matching made short tokens fire inside unrelated words."""

    async def test_ji_does_not_match_inside_a_denial(self, agent: EmiReminderAgent) -> None:
        """ "ji nahi" is a polite no, and contains the affirmative token ji."""
        await say(agent, "ji nahi, galat number hai")

        assert agent.call.state.state is State.WRONG_PARTY

    async def test_not_does_not_match_inside_another_word(
        self, agent: EmiReminderAgent
    ) -> None:
        """A bare substring test for "not" fires inside "another" and "nothing"."""
        from emi_agent.agent import _sounds_like_denial

        assert _sounds_like_denial("another person entirely") is False
        assert _sounds_like_denial("nothing to worry about") is False
        assert _sounds_like_denial("no, not me") is True

    async def test_cannot_pay_is_not_read_as_a_denial_during_verification(
        self, agent: EmiReminderAgent
    ) -> None:
        """Denial is scoped to the greeting; "याद नहीं" during verification is not a denial."""
        await say(agent, "हाँ जी, मैं ही बोल रहा हूँ")
        assert agent.call.state.state is State.VERIFYING

        await say(agent, "मुझे याद नहीं है")

        assert agent.call.state.state is State.VERIFYING
        assert agent.call.state.verification_attempts == 0


class TestThirdPartyPhrasesAreNotOverEager:
    """Ending a call wrongly as a third party is worse than one extra polite turn."""

    @pytest.mark.parametrize(
        "refusal",
        [
            "Not gonna confirm anything until I know what this is about",
            "I'm not giving out my details to a cold caller",
            "I am not confirming anything over the phone",
            "I won't share my details until you tell me what this is",
        ],
    )
    async def test_refusing_to_verify_is_not_denying_identity(
        self, agent: EmiReminderAgent, refusal: str
    ) -> None:
        """Found by the eval suite. The denial list is bare negation words, and a refusal is
        full of them, so "Not gonna confirm anything" read as "I am not Rohan".

        Someone suspicious of an unexpected call is what the right person often sounds like.
        Reading that as a denial hangs up on the borrower we rang; the cost of being wrong
        the other way is one more polite turn.
        """
        await say(agent, refusal)

        assert agent.call.state.state is State.GREETING
        assert agent.call.hang_up_after_speech is False

    @pytest.mark.parametrize(
        "question",
        [
            "Who is this?",
            "Who is this? What's this about?",
            "Hold on, who is this exactly?",
            "Sorry, who is this calling?",
        ],
    )
    async def test_asking_who_is_calling_is_not_a_third_party(
        self, agent: EmiReminderAgent, question: str
    ) -> None:
        """Found by the eval suite: "who is this" was in the third-party phrase list.

        It is the commonest reaction to an unexpected call from a stranger, so the agent
        apologised and hung up on any borrower who asked before giving their name. A
        question asserts nothing about who answered, so it must not close the call.
        """
        await say(agent, question)

        assert agent.call.state.state is State.GREETING, "must not conclude wrong party"
        assert agent.call.hang_up_after_speech is False

    async def test_not_remembering_the_number_is_not_a_third_party(
        self, agent: EmiReminderAgent
    ) -> None:
        """ "मुझे याद नहीं है" used to match a bare "नहीं है" and end the call."""
        await say(agent, "हाँ जी, मैं ही बोल रहा हूँ")
        await say(agent, "मुझे याद नहीं है")

        assert agent.call.state.state is State.VERIFYING
        assert agent.call.state.verification_attempts == 0

    async def test_a_borrowers_own_relative_is_not_a_third_party(
        self, agent: EmiReminderAgent
    ) -> None:
        """A borrower saying their son will pay is still the borrower."""
        await say(agent, "Yes, speaking.")
        await say(agent, "4271")
        await say(agent, "My son will pay it for me this month.")

        assert agent.call.state.state is State.RESOLVING
        assert agent.call.state.verified is True

    async def test_a_relative_answering_is_still_caught(self, agent: EmiReminderAgent) -> None:
        for phrase in ("I am his wife", "वो यहाँ नहीं हैं", "galat number hai"):
            fresh = EmiReminderAgent(
                CallContext(
                    settings=agent.call.settings,
                    borrower=agent.call.borrower,
                    state=build_call_state(
                        call_id="c", borrower=agent.call.borrower, tz=KOLKATA
                    ),
                ),
                LatencyRecorder(),
            )
            await say(fresh, phrase)
            assert fresh.call.state.state is State.WRONG_PARTY, phrase


class TestClosingTurnsAskNothing:
    """The call hangs up once the agent stops speaking, so a closing turn must not ask a
    question. The reported failure: it apologised, asked when Farhan would be available,
    and disconnected before he could answer."""

    @pytest.mark.parametrize(
        "opening",
        [
            "He is not here, I am his wife.",
            "नहीं, मैं अंशुल बोल रहा हूँ",
            "Sorry, wrong number.",
        ],
    )
    async def test_wrong_party_guidance_forbids_questions(
        self, agent: EmiReminderAgent, opening: str
    ) -> None:
        turn_ctx = await say(agent, opening)

        text = guidance(turn_ctx)
        assert agent.call.hang_up_after_speech is True
        assert "do not ask them anything" in text
        assert "say goodbye" in text

    def test_the_prompt_forbids_asking_on_the_way_out(self, agent: EmiReminderAgent) -> None:
        from datetime import date

        from emi_agent.prompt import build_system_prompt

        prompt = " ".join(
            build_system_prompt(
                agent.call.settings, agent.call.borrower, date(2026, 12, 15)
            ).split()
        )

        assert "do not ask them when the borrower will be back" in prompt
        assert "a question would be left hanging" in prompt
