"""Process entrypoint, provider wiring, and session lifecycle.

The only module that knows about LiveKit; everything it coordinates is pure and session-free.

- `on_user_turn_completed` runs after transcription and before the reply, so the verification
  check and the state advance cost no extra round trip and stay out of the model.
- `metrics_collected` feeds LiveKit's stage timings into the latency recorder.
"""

import logging
import os
import re
import sys
import uuid
from datetime import datetime

import openai as openai_sdk
import truststore
from livekit import rtc
from livekit.agents import (
    Agent,
    AgentSession,
    EndpointingOptions,
    JobContext,
    TurnHandlingOptions,
    WorkerOptions,
    cli,
    llm,
    metrics,
)
from livekit.agents.inference import TurnDetector
from livekit.agents.voice.turn import InterruptionOptions, PreemptiveGenerationOptions
from livekit.plugins import deepgram, openai, silero, smallestai

from emi_agent import call_flow, guardrails
from emi_agent.borrowers import find_borrower, load_borrowers
from emi_agent.call_flow import State, Trigger
from emi_agent.comprehension import TurnMeaning, TurnReading, read_turn
from emi_agent.config import (
    DEFAULT_CONFIG_PATH,
    ConfigError,
    Credentials,
    InterruptionMode,
    RunMode,
    Settings,
    load_credentials,
    load_env_file,
    load_settings,
)
from emi_agent.logging_setup import call_logger, configure_logging
from emi_agent.metrics import LatencyRecorder
from emi_agent.models import Borrower, Language, Outcome
from emi_agent.outcomes import OutcomeSink, finalise_call, today_in
from emi_agent.prompt import build_system_prompt
from emi_agent.silence import SilenceMonitor
from emi_agent.tools import ALL_TOOLS, CallContext, build_call_state

logger = logging.getLogger("emi_agent")


def _trust_system_certificates() -> None:
    """Verify TLS against the OS trust store rather than certifi's bundle.

    Behind a TLS-inspecting proxy the corporate root CA is in the keychain but not in certifi,
    so the aiohttp-based STT and TTS plugins fail on "self-signed certificate in certificate
    chain" while the OpenAI-SDK LLM plugin connects fine. Called from both the worker and the
    job process: neither inherits the other's SSL configuration.
    """
    truststore.inject_into_ssl()


#: Which borrower to call. Production dials from a queue; the demo picks one from the fixture.
BORROWER_ENV_VAR = "EMI_BORROWER_ID"

#: Closing line said, call should end. Left open, the agent answers again and "stop calling
#: me" becomes a guardrail failure.
_CLOSED_STATES = (State.CLOSING, State.STOPPED, State.WRONG_PARTY, State.ENDED)

#: End the call outright. In code, not the model: "stop calling me" must be honoured.
_STOP_PHRASES = (
    "stop calling",
    "don't call me",
    "do not call",
    "dont call me",
    "remove my number",
    "hang up",
    "end the call",
    "cut the call",
    "phone mat karo",
    "band karo",
    "मत करो",
    "बंद करो",
)

#: Shared by the local reading and the model's, so the two paths cannot drift apart.
_STOP_GUIDANCE = (
    "The borrower has asked to end the call. Acknowledge it once, close in a single short"
    " turn, and do not raise the payment again."
)

_WRONG_PARTY_GUIDANCE = (
    "They are not the borrower. Do not ask them to verify anything and share nothing about"
    " the account, not even that it exists. Apologise briefly for troubling them and say you"
    " will try to reach the borrower another time, then say goodbye. If they said they are a"
    " relative or someone else in the household, you reached the right number and the wrong"
    " person, so do not say the number is wrong — only say that if they told you it was."
    " The call ends as soon as you stop speaking, so do not ask them anything — a question"
    " you hang up on is worse than no question."
)

_THIRD_PARTY_IN_VERIFICATION_GUIDANCE = (
    "Someone other than the borrower is answering for them. That is not verification."
    " Share nothing and close politely. Do not ask them anything, because the call ends as"
    " soon as you stop speaking."
)

_ASK_FOR_DIGITS_GUIDANCE = (
    "They say they are the borrower. Ask for the last four digits of the registered mobile"
    " number, one digit at a time so the line does not garble them. Still say nothing about"
    " the amount or the dates."
)

#: Confirms we have the borrower. Checked after denial, since several appear inside denials.
_AFFIRMATIVE_PHRASES = (
    "yes",
    "yeah",
    "yep",
    "speaking",
    "that's me",
    "thats me",
    "this is",
    "haan",
    "ha ji",
    "ji",
    "बोल रहा",
    "बोल रही",
    "हां",
    "हाँ",
    "जी",
)

#: Denies being the borrower. Greeting-only, where the question makes a negation unambiguous;
#: in verification "याद नहीं" means they forgot the number, not who they are.
_DENIAL_PHRASES = (
    "no",
    "not",
    "nope",
    "nahi",
    "nahin",
    "galat",
    "नहीं",
    "नही",
    "गलत",
    "ग़लत",
)

#: Declining to cooperate is not declining to *be* the borrower, so these veto a denial:
#: `_DENIAL_PHRASES` is bare negation words, and "Not gonna confirm anything until I know what
#: this is about" hung up as a wrong party (eval suite). The veto costs one more polite turn.
_REFUSAL_PHRASES = (
    "confirm",
    "confirming",
    "give out",
    "giving out",
    "share my",
    "sharing my",
    "until you tell",
    "until i know",
    "who is calling",
    "what is this about",
    "what's this about",
    "cold caller",
    "remember",
    "yaad",
    "याद",
    "बताइए",
    "बताओ",
)

#: Said by whoever answered when the borrower is not on the line; a match moves the call to
#: `WRONG_PARTY`, where nothing about the loan may be shared. Every entry must identify *the
#: speaker* as someone else: "my son will pay for me" is not a third party, and no bare
#: "नहीं है", which matches "मुझे याद नहीं है" — a borrower who cannot recall their number.
_THIRD_PARTY_PHRASES = (
    "wrong number",
    "not here",
    "isn't here",
    "is not here",
    "not available",
    # "who is this" was here and was wrong: a question asserts nothing about identity, and it
    # closed the call on any borrower who asked before confirming their name (eval suite).
    "i am his",
    "i am her",
    "i'm his",
    "i'm her",
    "his wife",
    "her husband",
    "galat number",
    "ghar par nahi",
    "यहाँ नहीं",
    "यहां नहीं",
    "घर पर नहीं",
    "उपलब्ध नहीं",
    "गलत नंबर",
    "ग़लत नंबर",
    "उनकी पत्नी",
    "उनके पति",
)


class EmiReminderAgent(Agent):
    """The reminder agent for one borrower on one call."""

    def __init__(
        self,
        call: CallContext,
        latency: LatencyRecorder,
        comprehension: openai_sdk.AsyncOpenAI | None = None,
    ) -> None:
        super().__init__(
            instructions=build_system_prompt(
                call.settings, call.borrower, today_in(call.settings.agent.tzinfo)
            ),
            tools=ALL_TOOLS,
        )
        self.call = call
        self.latency = latency
        self.log = call_logger(call.state.call_id, call.borrower.borrower_id)
        #: Separate from the session's LLM: non-streaming forced-tool classification only.
        self._comprehension = comprehension
        self._silence: SilenceMonitor | None = None

    def attach_silence_monitor(self, monitor: SilenceMonitor | None) -> None:
        """Give the agent the monitor so a real turn can reset the silence streak."""
        self._silence = monitor

    def close_call_after_speaking(self) -> None:
        """Mark the call for hangup once the current utterance finishes.

        For the silence path, which has no state transition to arm off.
        """
        self.call.hang_up_after_speech = True
        if self._silence is not None:
            self._silence.disarm()

    async def tts_node(self, text, model_settings):
        """Prepend real silence to every spoken segment.

        Output ramping up from idle clips the opening word. Real silence survives where
        leading whitespace in the text would be trimmed by the provider.
        """
        lead = self.call.settings.tts.lead_silence_s
        if lead <= 0:
            async for frame in Agent.default.tts_node(self, text, model_settings):
                yield frame
            return

        emitted_silence = False
        async for frame in Agent.default.tts_node(self, text, model_settings):
            if not emitted_silence:
                yield _silence_frame(frame.sample_rate, frame.num_channels, lead)
                emitted_silence = True
            yield frame

    async def on_enter(self) -> None:
        """Open the call. Nothing about the loan is said until verification passes."""
        self.log.info("call started", extra={"state": self.call.state.state.value})
        self.session.generate_reply(
            instructions=(
                "Greet the person, say you are calling about their account, and ask whether"
                " you are speaking to the borrower named in the variables. No amount, no"
                " dates, and no mention of anything being due or late yet."
            )
        )

    async def on_user_turn_completed(
        self, turn_ctx: llm.ChatContext, new_message: llm.ChatMessage
    ) -> None:
        """Run the code-side decisions before the model composes its reply."""
        transcript = new_message.text_content or ""
        state = self.call.state

        # A real turn, so the silence streak is broken.
        if self._silence is not None:
            self._silence.heard_from_borrower()
        state.silence_count = 0

        state.turn_count += 1

        if _debug_transcripts_enabled():
            # Development only: raw output is the only way to tell a mis-hear from the agent
            # hearing itself through the speakers.
            logger.warning(
                "EMI_DEBUG_TRANSCRIPTS: turn %d state=%s transcript=%r",
                state.turn_count,
                state.state.value,
                transcript,
            )

        self._follow_language(transcript)

        if self._handle_stop_request(transcript, turn_ctx):
            return

        if state.state is State.GREETING:
            await self._handle_greeting(transcript, turn_ctx)
            return

        if state.state is State.VERIFYING:
            await self._handle_verification(transcript, turn_ctx)
            return

        self._advance_past_the_reminder()

    # -- turn handling ------------------------------------------------------------------

    def _handle_stop_request(self, transcript: str, turn_ctx: llm.ChatContext) -> bool:
        state = self.call.state
        if not _matches(transcript, _STOP_PHRASES):
            return False
        if not call_flow.can_advance(state.state, Trigger.STOP_REQUESTED):
            return False

        self._transition(Trigger.STOP_REQUESTED)
        _note_for_this_turn(turn_ctx, _STOP_GUIDANCE)
        return True

    async def _read_turn(self, transcript: str, agent_asked: str) -> TurnReading | None:
        """Ask the model what this turn meant. Only called when our own reading is stuck."""
        if not self.call.settings.comprehension.enabled or self._comprehension is None:
            return None

        reading = await read_turn(
            self._comprehension,
            model=self.call.settings.llm.model,
            transcript=transcript,
            agent_asked=agent_asked,
            timeout_s=self.call.settings.comprehension.timeout_s,
        )
        if reading is not None:
            self.log.info(
                "turn read by model",
                extra={"meaning": reading.meaning.value, "had_digits": bool(reading.digits)},
            )
        return reading

    async def _handle_greeting(self, transcript: str, turn_ctx: llm.ChatContext) -> None:
        if _matches(transcript, _THIRD_PARTY_PHRASES):
            self._transition(Trigger.THIRD_PARTY_DETECTED)
            _note_for_this_turn(turn_ctx, _WRONG_PARTY_GUIDANCE)
            return

        if _sounds_like_denial(transcript):
            # Not the borrower: nothing about the account may be shared, whoever they are.
            self._transition(Trigger.THIRD_PARTY_DETECTED)
            _note_for_this_turn(turn_ctx, _WRONG_PARTY_GUIDANCE)
            return

        if _sounds_affirmative(transcript):
            self._transition(Trigger.RIGHT_PERSON_ON_LINE)
            _note_for_this_turn(turn_ctx, _ASK_FOR_DIGITS_GUIDANCE)
            return

        # Phrase lists found nothing either way, so ask the model rather than guess.
        reading = await self._read_turn(transcript, f"Are you {self.call.borrower.name}?")
        if reading is not None:
            if reading.meaning is TurnMeaning.ASKED_TO_STOP:
                self._transition(Trigger.STOP_REQUESTED)
                _note_for_this_turn(turn_ctx, _STOP_GUIDANCE)
                return
            if reading.meaning in (TurnMeaning.DENIED_IDENTITY, TurnMeaning.THIRD_PARTY):
                self._transition(Trigger.THIRD_PARTY_DETECTED)
                _note_for_this_turn(turn_ctx, _WRONG_PARTY_GUIDANCE)
                return
            if reading.meaning is TurnMeaning.CONFIRMED_IDENTITY:
                self._transition(Trigger.RIGHT_PERSON_ON_LINE)
                _note_for_this_turn(turn_ctx, _ASK_FOR_DIGITS_GUIDANCE)
                return

        # Staying put costs one more polite turn; advancing wrongly costs a disclosure.
        _note_for_this_turn(
            turn_ctx,
            "It is still unclear whether this is the borrower. Ask again politely, and say"
            " nothing about the loan.",
        )

    async def _handle_verification(self, transcript: str, turn_ctx: llm.ChatContext) -> None:
        state = self.call.state
        settings = self.call.settings.verification

        if _matches(transcript, _THIRD_PARTY_PHRASES):
            self._transition(Trigger.THIRD_PARTY_DETECTED)
            _note_for_this_turn(turn_ctx, _THIRD_PARTY_IN_VERIFICATION_GUIDANCE)
            return

        # The local parser costs nothing and handles digits and digit-by-digit speech.
        heard = transcript
        if guardrails.extract_last4(self.call.verification_carry + transcript) is None:
            # Empty: either a half-heard number the carry assembles next turn, or one said in
            # words — "सात हज़ार सात सौ इक्यासी" — which the parser cannot read. Ask the model.
            reading = await self._read_turn(
                transcript, "What are the last four digits of your registered mobile number?"
            )
            if reading is not None:
                if reading.meaning is TurnMeaning.ASKED_TO_STOP:
                    self._transition(Trigger.STOP_REQUESTED)
                    _note_for_this_turn(turn_ctx, _STOP_GUIDANCE)
                    return
                if reading.meaning is TurnMeaning.THIRD_PARTY:
                    self._transition(Trigger.THIRD_PARTY_DETECTED)
                    _note_for_this_turn(turn_ctx, _THIRD_PARTY_IN_VERIFICATION_GUIDANCE)
                    return
                if reading.digits:
                    heard = reading.digits

        result = guardrails.check_verification(
            heard,
            self.call.borrower.last4_registered_number,
            attempts_used=state.verification_attempts,
            max_attempts=settings.max_attempts,
            carry=self.call.verification_carry,
        )
        state.verification_attempts = result.attempts_used
        self.call.verification_carry = result.carry

        # The digits themselves never reach the log, only whether the check passed.
        self.log.info(
            "verification checked",
            extra={
                "matched": result.matched,
                "heard_anything": result.digits_heard,
                "attempts_used": result.attempts_used,
            },
        )

        if _debug_transcripts_enabled():
            # Development only: prints verification speech. Without it a failure is
            # undiagnosable — the redacted log cannot say what the recogniser heard.
            logger.warning(
                "EMI_DEBUG_TRANSCRIPTS: verification turn transcript=%r extracted=%r carry=%r",
                transcript,
                guardrails.extract_digits(transcript),
                result.carry,
            )

        if result.matched:
            state.verified = True
            self._transition(Trigger.VERIFICATION_PASSED)
            _note_for_this_turn(
                turn_ctx,
                "Verification passed. Call fetch_loan_details now — you still have no"
                " figures until you do — then give the reminder in one short turn, spoken"
                " the way a person says numbers.",
            )
            return

        if not result.digits_heard:
            _note_for_this_turn(
                turn_ctx,
                "Nothing recognisable came through. Ask for the four digits again and put it"
                " down to the line rather than to them.",
            )
            return

        if result.exhausted:
            self._transition(Trigger.VERIFICATION_EXHAUSTED)
            _note_for_this_turn(
                turn_ctx,
                "Tell them plainly that the digits did not match the registered number and"
                " that you cannot verify them on this call, so you are not able to discuss"
                " the account. Say a colleague will get in touch, and close courteously."
                " They may be the right person on a bad line, so do not sound suspicious"
                " and do not say what the right answer would have been.",
            )
            return

        remaining = result.attempts_remaining
        _note_for_this_turn(
            turn_ctx,
            "The digits you heard clearly, and they do not match the registered number."
            " Say exactly that — they gave you a number and it did not match, so they know"
            f" where they stand. Then offer one more try: they have {remaining} attempt"
            f"{'s' if remaining != 1 else ''} left. Do not soften this into pretending you"
            " mis-heard them, and do not hint at what the right answer looks like.",
        )

    def _advance_past_the_reminder(self) -> None:
        """Move the flow along once the reminder has been given.

        A reply to the reminder is also the intent — "yes, I'll pay on Friday" is both — so
        this crosses `INTENT` within the turn; otherwise the agent's own gate refuses the
        payment link on the turn it was asked for. Code only keeps state in step from here.
        """
        state = self.call.state

        if state.state is State.REMINDER:
            self._transition(Trigger.REMINDER_DELIVERED)

        if state.state is State.INTENT:
            self._transition(Trigger.INTENT_NEEDS_ACTION)

        # A recorded outcome is how the model signals it is done, so that closes the call.
        if state.state is State.RESOLVING and self.call.reported_outcome is not None:
            self._transition(Trigger.RESOLUTION_COMPLETE)

    def _follow_language(self, transcript: str) -> None:
        """Label the language for the outcome record; the pipeline itself handles switching."""
        detected = _detect_language(transcript)
        if detected is not None and detected is not self.call.state.active_language:
            self.log.info(
                "borrower switched language",
                extra={"from": self.call.state.active_language.value, "to": detected.value},
            )
            self.call.state.active_language = detected

    def _transition(self, trigger: Trigger) -> None:
        state = self.call.state
        try:
            previous = state.state
            state.state = call_flow.advance(state.state, trigger)
            if state.state is not previous:
                self._arm_hangup_if_closed()
        except call_flow.IllegalTransition:
            # A bug in our wiring, never the borrower's. Log and carry on; do not drop the call.
            self.log.warning(
                "illegal transition ignored",
                extra={"state": state.state.value, "trigger": trigger.value},
            )
            return
        self.log.info(
            "state advanced",
            extra={"state": state.state.value, "trigger": trigger.value},
        )

    def _arm_hangup_if_closed(self) -> None:
        """Mark the call for hangup once the flow has closed it.

        Not hung up here: the agent still has a goodbye to say, so `entrypoint` ends the
        session when it next finishes speaking.
        """
        if self.call.state.state in _CLOSED_STATES and not self.call.hang_up_after_speech:
            self.call.hang_up_after_speech = True
            self.log.info(
                "call closed, hangup armed", extra={"state": self.call.state.state.value}
            )


async def entrypoint(ctx: JobContext) -> None:
    """Run one call."""
    _trust_system_certificates()
    settings = load_settings(_config_path())
    credentials = load_credentials(settings.runtime.mode)
    borrower = _select_borrower(settings)

    call = CallContext(
        settings=settings,
        borrower=borrower,
        state=build_call_state(
            call_id=uuid.uuid4().hex[:12],
            borrower=borrower,
            started_at=datetime.now(tz=settings.agent.tzinfo),
            tz=settings.agent.tzinfo,
        ),
    )
    latency = LatencyRecorder()
    sink = OutcomeSink(settings.runtime.outcomes_path)
    log = call_logger(call.state.call_id, borrower.borrower_id)
    # Built before the session so the event handlers below can reach it.
    agent = EmiReminderAgent(
        call, latency, comprehension=_build_comprehension(settings, credentials)
    )

    tts = _build_tts(settings, credentials)
    # Otherwise the first words of the call pay for the WebSocket handshake and arrive clipped.
    tts.prewarm()

    session: AgentSession[CallContext] = AgentSession(
        userdata=call,
        stt=_build_stt(settings, credentials),
        llm=_build_llm(settings, credentials, call),
        tts=tts,
        vad=silero.VAD.load(
            min_speech_duration=settings.vad.min_speech_duration,
            min_silence_duration=settings.vad.min_silence_duration,
        ),
        turn_handling=_build_turn_handling(settings),
        # Without a gap a reply after a tool call runs into the previous line and sounds rushed.
        min_consecutive_speech_delay=settings.turn_detection.min_consecutive_speech_delay,
        # Our monitor owns this: the built-in marks the user away once and never fires again.
        user_away_timeout=None,
    )

    @session.on("metrics_collected")
    def _on_metrics(event: metrics.AgentMetrics | object) -> None:
        _record_metrics(latency, getattr(event, "metrics", event))

    @session.on("overlapping_speech")
    def _on_overlapping_speech(event: object) -> None:
        """Report what the adaptive interruption classifier decided, and how fast.

        Only fires on `interruption.mode: adaptive`. A backchannel verdict, a late verdict,
        and never being asked all sound identical but need different fixes.
        """
        if not _debug_interruption_enabled():
            return
        logger.warning(
            "EMI_DEBUG_INTERRUPTION: interruption=%s probability=%.3f rtt=%.0fms"
            " model=%.0fms onset_to_verdict=%.0fms requests=%s agent_ended=%s",
            getattr(event, "is_interruption", None),
            getattr(event, "probability", 0.0),
            getattr(event, "total_duration", 0.0) * 1000,
            getattr(event, "prediction_duration", 0.0) * 1000,
            getattr(event, "detection_delay", 0.0) * 1000,
            getattr(event, "num_requests", 0),
            getattr(event, "agent_ended", None),
        )

    @session.on("error")
    def _on_error(event: object) -> None:
        log.error("session error", extra={"detail": str(getattr(event, "error", event))})

    async def _on_silence(count: int) -> None:
        """The borrower has gone quiet. Check in once, then close the call."""
        call.state.silence_count = count
        cap = settings.silence.max_silences

        if count < cap:
            log.info("checking in after silence", extra={"silence_count": count})
            session.generate_reply(
                instructions=(
                    "They have gone quiet. Ask once, warmly and briefly, whether they are"
                    " still on the line. Do not repeat the previous question or add"
                    " anything new."
                )
            )
            return

        log.info("ending call after silence", extra={"silence_count": count})
        call.state.add_note(f"No response after {count} checks; call ended.")
        # Code observed this, so it is not left to the model to report.
        call.reported_outcome = Outcome.UNRESPONSIVE
        agent.close_call_after_speaking()
        session.generate_reply(
            instructions=(
                "They have not responded. Say briefly that you will try again another time,"
                " say goodbye, and stop. The call ends as soon as you finish speaking, so"
                " ask nothing."
            )
        )

    silence_monitor = (
        SilenceMonitor(
            timeout_s=settings.silence.timeout_s,
            max_silences=settings.silence.max_silences,
            on_silence=_on_silence,
        )
        if settings.silence.enabled
        else None
    )
    agent.attach_silence_monitor(silence_monitor)

    async def _stop_silence_monitor() -> None:
        if silence_monitor is not None:
            await silence_monitor.aclose()

    ctx.add_shutdown_callback(_stop_silence_monitor)

    @session.once("close")
    def _disarm_silence(_: object) -> None:
        if silence_monitor is not None:
            silence_monitor.disarm()

    # Arming can happen while the agent is already idle, so hanging up on the first
    # "listening" would cut the goodbye.
    spoke_since_closing = {"value": False}

    @session.on("agent_state_changed")
    def _on_agent_state(event: object) -> None:
        """Hang up once the closing line has finished playing.

        Closing on the state transition clips the goodbye mid-word. Driven by agent state and
        not a speech handle: `preemptive_generation` can create a handle before the turn hook
        marks the call closed, so a handle-based check misses the reply it waits for.
        """
        if not call.hang_up_after_speech:
            return

        new_state = str(getattr(event, "new_state", ""))
        if new_state == "speaking":
            spoke_since_closing["value"] = True
            return

        if new_state in ("listening", "idle") and spoke_since_closing["value"]:
            log.info("ending call", extra={"state": call.state.state.value})
            session.shutdown(drain=True)

    @session.on("agent_state_changed")
    def _track_speaking(event: object) -> None:
        """Arm the silence window only while the floor belongs to the borrower."""
        if silence_monitor is None:
            return
        # The window measures from the moment the agent stops speaking.
        speaking = str(getattr(event, "new_state", "")) == "speaking"
        listening = str(getattr(event, "new_state", "")) == "listening"
        if speaking:
            silence_monitor.disarm()
        elif listening and not call.hang_up_after_speech:
            silence_monitor.arm()

    @session.once("close")
    def _on_session_close(_: object) -> None:
        """Ending the session is not enough on its own; the job process has to exit too."""
        ctx.shutdown(reason="call closed by agent")

    async def _write_outcome() -> None:
        """Runs on every exit path: normal close, borrower hangup, or error."""
        record = finalise_call(
            call.state,
            sink=sink,
            reported_outcome=call.reported_outcome,
            reported_notes=call.reported_notes,
            latency=latency.summary(),
            now=datetime.now(tz=settings.agent.tzinfo),
        )
        if record is None:
            return

        log.info(
            "call ended",
            extra={
                "outcome": record.outcome.value,
                "verified": record.verified,
                "escalate_to_human": record.escalate_to_human,
                "payment_link_sent": record.payment_link_sent,
                "turn_count": record.turn_count,
                "response_median_ms": record.latency_ms.response_median_ms,
                "response_p90_ms": record.latency_ms.response_p90_ms,
                "prompt_cache_hit_rate": record.latency_ms.prompt_cache_hit_rate,
            },
        )

    ctx.add_shutdown_callback(_write_outcome)

    await ctx.connect()
    await session.start(agent=agent, room=ctx.room)


def _record_metrics(latency: LatencyRecorder, metric: object) -> None:
    """Feed LiveKit's stage timings into the recorder, correlated by speech id."""
    speech_id = getattr(metric, "speech_id", None)
    if not speech_id:
        return

    if isinstance(metric, metrics.EOUMetrics):
        latency.record_endpointing(
            speech_id,
            end_of_utterance_s=metric.end_of_utterance_delay,
            transcription_s=metric.transcription_delay,
        )
    elif isinstance(metric, metrics.LLMMetrics) and not metric.cancelled:
        latency.record_llm(
            speech_id,
            ttft_s=metric.ttft,
            prompt_tokens=metric.prompt_tokens,
            cached_tokens=metric.prompt_cached_tokens,
        )
    elif isinstance(metric, metrics.TTSMetrics) and not metric.cancelled:
        latency.record_tts(speech_id, ttfb_s=metric.ttfb)


def _build_turn_handling(settings: Settings) -> TurnHandlingOptions:
    """Assemble turn detection, endpointing, interruption, and preemptive generation.

    One structured value, not `AgentSession` keyword arguments: those are deprecated and
    cannot set the interruption mode.
    """
    interruption: InterruptionOptions = {
        "enabled": settings.interruption.enabled,
        "min_duration": settings.interruption.min_duration,
        "min_words": settings.interruption.min_words,
        "false_interruption_timeout": settings.interruption.false_interruption_timeout,
        "resume_false_interruption": settings.interruption.resume_false_interruption,
        "discard_audio_if_uninterruptible": (
            settings.interruption.discard_audio_if_uninterruptible
        ),
    }
    # "auto" is an absence, not a value: omitting the key asks the session to choose.
    if settings.interruption.mode is not InterruptionMode.AUTO:
        interruption["mode"] = settings.interruption.mode.value

    return TurnHandlingOptions(
        # Predicts end of turn from meaning and prosody, so pauses are not read as turn ends.
        turn_detection=TurnDetector(),
        endpointing=EndpointingOptions(
            mode=settings.turn_detection.mode.value,
            min_delay=settings.turn_detection.min_delay,
            max_delay=settings.turn_detection.max_delay,
        ),
        interruption=interruption,
        # Generate before the turn is confirmed, discard if they carry on: buys a shorter wait.
        preemptive_generation=PreemptiveGenerationOptions(enabled=True),
    )


def _build_stt(settings: Settings, credentials: Credentials) -> deepgram.STT:
    stt = settings.stt
    if stt.provider != "deepgram":
        raise ConfigError(f"unsupported stt provider {stt.provider!r}")

    # Hints bias language detection, so they only mean anything to the multilingual model.
    hints = [hint.value for hint in stt.language_hints] if stt.language == "multi" else None

    return deepgram.STT(
        model=stt.model,
        language=stt.language,
        interim_results=stt.interim_results,
        language_hint=hints or None,
        smart_format=False,
        # Numbers arrive as digits, which the last-four check compares; words are normalised.
        numerals=stt.numerals,
        # Short confirmations are answers here, not filler, so they get boosted.
        # `keyterm`, not `keyterms`: the plural spelling is deprecated in the plugin.
        keyterm=list(stt.keyterms) or None,
        api_key=credentials.deepgram_api_key,
    )


def _build_llm(settings: Settings, credentials: Credentials, call: CallContext) -> openai.LLM:
    model = settings.llm
    if model.provider != "smallest":
        raise ConfigError(f"unsupported llm provider {model.provider!r}")

    return openai.LLM(
        model=model.model,
        base_url=model.base_url,
        api_key=credentials.smallest_api_key,
        temperature=model.temperature,
        # Everything above the variables section is identical per call, so the prefix caches.
        prompt_cache_key=f"{settings.agent.organization}:emi-reminder:v1",
    )


def _build_tts(settings: Settings, credentials: Credentials) -> smallestai.TTS:
    tts = settings.tts
    if tts.provider != "smallestai":
        raise ConfigError(f"unsupported tts provider {tts.provider!r}")

    return smallestai.TTS(
        model=tts.model,
        voice_id=tts.voice,
        # "auto" lets a single sentence carry both English and Hindi.
        language=tts.language,
        speed=tts.speed,
        sample_rate=tts.sample_rate,
        # Continuations deliver the remainder a round trip later, which lands as a gap mid-line.
        use_continuations=tts.use_continuations,
        api_key=credentials.smallest_api_key,
    )


def _build_comprehension(
    settings: Settings, credentials: Credentials
) -> openai_sdk.AsyncOpenAI | None:
    """A plain client for the classification call, or None when it is switched off."""
    if not settings.comprehension.enabled:
        return None
    return openai_sdk.AsyncOpenAI(
        api_key=credentials.smallest_api_key, base_url=settings.llm.base_url
    )


def _select_borrower(settings: Settings) -> Borrower:
    borrowers = load_borrowers(settings.runtime.borrowers_path)
    requested = os.environ.get(BORROWER_ENV_VAR, "").strip()
    if requested:
        return find_borrower(borrowers, requested)
    return next(iter(borrowers.values()))


def _config_path() -> str:
    return os.environ.get("EMI_CONFIG", str(DEFAULT_CONFIG_PATH))


def _silence_frame(sample_rate: int, channels: int, seconds: float) -> rtc.AudioFrame:
    """A frame of actual silence, for padding the start of a spoken segment."""
    samples = int(sample_rate * seconds)
    return rtc.AudioFrame(
        data=b"\x00\x00" * samples * channels,
        sample_rate=sample_rate,
        num_channels=channels,
        samples_per_channel=samples,
    )


def _debug_transcripts_enabled() -> bool:
    """Whether to print raw verification transcripts. Never enable outside development."""
    return os.environ.get("EMI_DEBUG_TRANSCRIPTS", "").strip().lower() in {"1", "true", "yes"}


def _debug_interruption_enabled() -> bool:
    """Whether to print adaptive interruption verdicts. Safe to leave off; prints no speech."""
    return os.environ.get("EMI_DEBUG_INTERRUPTION", "").strip().lower() in {"1", "true", "yes"}


def _note_for_this_turn(turn_ctx: llm.ChatContext, instruction: str) -> None:
    """Add guidance the model sees for this reply only.

    Turn-scoped so it does not accumulate in the history and compete with the prompt.
    """
    turn_ctx.add_message(role="system", content=instruction)


def _matches(transcript: str, phrases: tuple[str, ...]) -> bool:
    return any(_contains_phrase(transcript, phrase) for phrase in phrases)


def _contains_phrase(transcript: str, phrase: str) -> bool:
    """Whether `phrase` appears as a word rather than merely as a run of characters.

    Latin uses word boundaries: a substring test fires "ji" inside "ji nahi". Devanagari
    cannot, because regex word boundaries break on its combining vowel signs.
    """
    if phrase.isascii():
        return (
            re.search(rf"\b{re.escape(phrase)}\b", transcript, flags=re.IGNORECASE) is not None
        )
    return phrase in transcript


def _sounds_affirmative(transcript: str) -> bool:
    """Whether the borrower confirmed they are the person we asked for.

    Refusals are vetoed here too: "tell me what this is about" contains "this is", so a
    caller demanding to know who is ringing read as confirming identity.
    """
    if _matches(transcript, _REFUSAL_PHRASES):
        return False
    return _matches(transcript, _AFFIRMATIVE_PHRASES)


def _sounds_like_denial(transcript: str) -> bool:
    """Whether the borrower said they are not the person we asked for.

    Checked before the affirmative: "नहीं, मैं यह व्यक्ति नहीं हूँ, मैं अंशुल बोल रहा हूँ"
    contains बोल रहा, so without the negation first a flat denial reads as a yes. Refusals
    are vetoed before both, since the denial list is bare negation words.
    """
    if _matches(transcript, _REFUSAL_PHRASES):
        return False
    return _matches(transcript, _DENIAL_PHRASES)


def _detect_language(transcript: str) -> Language | None:
    """A rough read of which language the borrower just used.

    Crude on purpose: the pipeline handles the switching, so this only labels the record.
    """
    if not transcript.strip():
        return None

    has_devanagari = any("\u0900" <= char <= "\u097f" for char in transcript)
    has_latin = any("a" <= char.lower() <= "z" for char in transcript)

    if has_devanagari and has_latin:
        return Language.HINGLISH
    if has_devanagari:
        return Language.HI
    return None


def main() -> None:
    """Entry point for `emi-agent`.

    LiveKit's CLI owns the run mode subcommand; when none is given we supply `runtime.mode`.
    """
    _trust_system_certificates()
    configure_logging()
    # Before `cli.run_app`: the worker reads LIVEKIT_URL in a different process from the job.
    load_env_file()

    if len(sys.argv) == 1:
        settings = load_settings(_config_path())
        subcommand = "console" if settings.runtime.mode is RunMode.CONSOLE else "dev"
        sys.argv.append(subcommand)
        logger.info("run mode taken from configuration", extra={"mode": subcommand})

    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))


if __name__ == "__main__":
    main()
