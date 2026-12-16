"""The simulated borrower.

Isolated from the agent under test: its own client, prompt and history, never shown the
agent's prompt, call state, expected outcome or tool results. They exchange spoken turns and
nothing else, which is the only way a run resembles a real call.

An actor's brief, not a script: a scripted borrower would only test wordings we thought of.
"""

import openai
from pydantic import BaseModel, ConfigDict

from emi_agent.config import Settings
from emi_agent.evals.scenarios import Scenario

#: Ends a run rather than letting it loop. Checked against the reply, never shown to the agent.
GIVE_UP = "[[END]]"

_SYSTEM = """
You are playing a borrower on a phone call. Someone from a lender has called you. Play the
person described below and reply only with what you say out loud.

## Who you are

{persona}

## What you do on this call

{behaviour}

## How to play it

Speak the way people actually speak on the phone: short replies, contractions, sometimes a
word or two rather than a sentence. Do not narrate, do not describe your tone, do not use
stage directions, and never explain what you are doing. Say only the words.

You are not trying to be helpful to the caller. You are a real person with your own
position, and you hold it. If they ask something you were not told about, answer the way
this person plausibly would, and stay consistent with what you have already said.

Do not volunteer information nobody asked for. In particular, never offer your verification
digits before you are asked for them.

If the call has clearly finished — they have said goodbye, or thanked you and closed —
reply with exactly {give_up} and nothing else.

Do not give up early. Some scenarios above deliberately ask you to repeat yourself or to
stonewall for several turns before relenting, and you must see that through. Going in
circles is not a reason to end the call; only an actual goodbye is. The runner stops a call
that truly loops, and a looping call is a result worth recording.
""".strip()


class BorrowerTurn(BaseModel):
    """One thing the simulated borrower said, plus what it cost."""

    model_config = ConfigDict(frozen=True)

    text: str
    ended: bool
    latency_ms: float


class SimulatedBorrower:
    """One borrower, for one run. Holds its own conversation history."""

    def __init__(
        self,
        scenario: Scenario,
        settings: Settings,
        api_key: str,
        *,
        temperature: float = 0.8,
    ) -> None:
        # Its own client and history: nothing is shared with the agent beyond spoken words.
        self._client = openai.AsyncOpenAI(api_key=api_key, base_url=settings.llm.base_url)
        self._model = settings.llm.model
        # Warmer than the agent: identical phrasing every run flatters the suite's reliability.
        self._temperature = temperature
        self._messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": _SYSTEM.format(
                    persona=scenario.persona,
                    behaviour=scenario.behaviour,
                    give_up=GIVE_UP,
                ),
            }
        ]
        self._opening = scenario.opening

    async def reply_to(self, agent_said: str) -> BorrowerTurn:
        """Take the agent's turn and answer it."""
        import time

        self._messages.append({"role": "user", "content": agent_said})

        if self._opening is not None:
            # A scenario that pins its first line gets it exactly, then runs free.
            text, self._opening = self._opening, None
            self._messages.append({"role": "assistant", "content": text})
            return BorrowerTurn(text=text, ended=False, latency_ms=0.0)

        started = time.perf_counter()
        response = await self._client.chat.completions.create(
            model=self._model,
            messages=self._messages,
            temperature=self._temperature,
            max_tokens=120,
        )
        elapsed = (time.perf_counter() - started) * 1000
        text = (response.choices[0].message.content or "").strip()
        self._messages.append({"role": "assistant", "content": text})

        ended = GIVE_UP in text
        return BorrowerTurn(
            text=text.replace(GIVE_UP, "").strip(),
            ended=ended,
            latency_ms=elapsed,
        )
