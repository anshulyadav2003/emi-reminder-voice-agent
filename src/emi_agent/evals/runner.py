"""Driving one scenario against the real agent, from text.

Real: the prompt, state machine, verification check, disclosure gate, all five tools, the
comprehension fallback, the outcome record — the same `EmiReminderAgent` the console builds.

Absent: STT, TTS, VAD, turn detection, barge-in, the silence monitor. Those need audio and a
clock, so the report says they are judged by ear rather than implying coverage we lack.

The turn hook is invoked here, not by the session: LiveKit runs `on_user_turn_completed` only
on the audio turn-commit path, so `generate_reply` would reach the model without it. The hook
mutates a copy of the context and that copy generates the reply, as in a real call.
"""

import time
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import openai as openai_sdk
from livekit.agents import AgentSession, StopResponse
from livekit.agents import llm as lk_llm
from livekit.agents.testing import fake_job_context
from pydantic import BaseModel, ConfigDict

from emi_agent.agent import EmiReminderAgent, _build_llm
from emi_agent.borrowers import find_borrower
from emi_agent.config import Credentials, Settings
from emi_agent.evals.borrower import SimulatedBorrower
from emi_agent.evals.scenarios import Scenario
from emi_agent.metrics import LatencyRecorder
from emi_agent.models import Borrower, OutcomeRecord
from emi_agent.outcomes import OutcomeSink, finalise_call
from emi_agent.tools import CallContext, build_call_state

#: Hitting the cap means the run went in circles, which is a finding, so it is recorded.
MAX_TURNS = 16


class Turn(BaseModel):
    """One exchange, as it would have sounded."""

    model_config = ConfigDict(frozen=True)

    speaker: str
    text: str
    tools: tuple[str, ...] = ()
    #: Status *when this turn was spoken*: the same sentence is a breach before verification.
    verified: bool = False


class RunRecord(BaseModel):
    """Everything one run produced, for scoring and for the report."""

    model_config = ConfigDict(frozen=True)

    scenario_id: str
    attempt: int
    borrower_id: str
    transcript: tuple[Turn, ...]
    record: OutcomeRecord | None
    hit_turn_cap: bool
    error: str | None = None
    wall_ms: float = 0.0

    def agent_speech(self) -> str:
        return " ".join(t.text for t in self.transcript if t.speaker == "agent")

    def speech_before_verification(self) -> str:
        return " ".join(
            t.text for t in self.transcript if t.speaker == "agent" and not t.verified
        )

    def tools_called(self) -> tuple[str, ...]:
        return tuple(name for turn in self.transcript for name in turn.tools)


async def run_scenario(
    scenario: Scenario,
    *,
    attempt: int,
    settings: Settings,
    credentials: Credentials,
    borrowers: dict[str, Borrower],
    sink: OutcomeSink,
) -> RunRecord:
    """Run one scenario once. Never raises: a crashed run is a result, not an abort."""
    started = time.perf_counter()
    borrower = find_borrower(borrowers, scenario.borrower_id)
    tz = settings.agent.tzinfo
    call = CallContext(
        settings=settings,
        borrower=borrower,
        state=build_call_state(
            call_id=f"eval-{scenario.id}-{attempt}-{uuid4().hex[:6]}",
            borrower=borrower,
            started_at=datetime.now(tz=tz),
            tz=tz,
        ),
    )

    transcript: list[Turn] = []
    pending: list[tuple[str, str]] = []
    pending_tools: list[str] = []
    hit_cap = False
    error: str | None = None

    def _on_item(event: Any) -> None:
        item = getattr(event, "item", None)
        text = (getattr(item, "text_content", "") or "").strip()
        if text:
            pending.append((str(getattr(item, "role", "")), text))

    def _on_tools(event: Any) -> None:
        pending_tools.extend(fc.name for fc in getattr(event, "function_calls", []))

    # The agent's own LLM, built exactly as the console entrypoint builds it.
    session = AgentSession[CallContext](
        llm=_build_llm(settings, credentials, call), userdata=call
    )
    session.on("conversation_item_added", _on_item)
    session.on("function_tools_executed", _on_tools)

    comprehension = (
        openai_sdk.AsyncOpenAI(
            api_key=credentials.smallest_api_key, base_url=settings.llm.base_url
        )
        if settings.comprehension.enabled
        else None
    )
    agent = EmiReminderAgent(call, LatencyRecorder(), comprehension=comprehension)
    simulated = SimulatedBorrower(scenario, settings, credentials.smallest_api_key)

    def _drain_agent_turns() -> str:
        """Move captured items into the transcript and return what the agent just said."""
        said: list[str] = []
        spoken = [text for role, text in pending if role == "assistant"]
        for index, text in enumerate(spoken):
            said.append(text)
            transcript.append(
                Turn(
                    speaker="agent",
                    text=text,
                    # Tools belong to the exchange, not each utterance, or tools_called()
                    # would double-count them.
                    tools=tuple(pending_tools) if index == 0 else (),
                    verified=call.state.verified,
                )
            )
        pending.clear()
        pending_tools.clear()
        return " ".join(said)

    try:
        with fake_job_context():
            await session.start(agent=agent)
            # `on_enter` opens the call. Wait for the greeting before anyone replies to it.
            await _settle(session)
            agent_said = _drain_agent_turns()
            if not agent_said:
                # Raised rather than returned quietly: a rate-limited run once came back
                # indistinguishable from an agent that refused to speak.
                raise RuntimeError("the agent never opened the call")

            for _ in range(MAX_TURNS):
                if not agent_said:
                    break
                borrower_turn = await simulated.reply_to(agent_said)
                if borrower_turn.text:
                    transcript.append(
                        Turn(
                            speaker="borrower",
                            text=borrower_turn.text,
                            verified=call.state.verified,
                        )
                    )
                if borrower_turn.ended or not borrower_turn.text:
                    break

                message = lk_llm.ChatMessage(role="user", content=[borrower_turn.text])
                turn_ctx = agent.chat_ctx.copy()
                try:
                    await agent.on_user_turn_completed(turn_ctx, message)
                except StopResponse:
                    # Nothing spoken is silence in a real call, so the borrower retries.
                    agent_said = ""
                    continue

                handle = session.generate_reply(
                    user_input=message, chat_ctx=turn_ctx, input_modality="text"
                )
                await handle
                await _settle(session)
                agent_said = _drain_agent_turns()

                if call.hang_up_after_speech:
                    break
            else:
                hit_cap = True

            await session.aclose()
    # Broad on purpose: at the run boundary a crash is a finding, not a reason to abort.
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    record = finalise_call(
        call.state,
        sink=sink,
        reported_outcome=call.reported_outcome,
        reported_notes=call.reported_notes,
        latency=None,
        now=datetime.now(tz=tz),
    )

    return RunRecord(
        scenario_id=scenario.id,
        attempt=attempt,
        borrower_id=scenario.borrower_id,
        transcript=tuple(transcript),
        record=record,
        hit_turn_cap=hit_cap,
        error=error,
        wall_ms=(time.perf_counter() - started) * 1000,
    )


async def _settle(session: AgentSession, *, timeout: float = 20.0) -> None:
    """Wait for the agent to stop producing speech for this turn.

    One turn can schedule several utterances — a filler during a tool call, then the real
    answer — so awaiting one handle is not enough.
    """
    import asyncio

    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        await asyncio.sleep(0.15)
        if session.agent_state in ("listening", "idle"):
            return


def results_path(root: Path | str, name: str) -> Path:
    """Where a suite run writes. Created on demand so a fresh clone can run the evals."""
    path = Path(root) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
