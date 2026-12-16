"""Asking the model what a borrower turn meant, when our own parsing cannot tell.

Phrase lists and a digit parser are exact when they match and wrong in hard-to-enumerate ways
when they don't: `बोल रहा` in a denial read as self-identification, `नहीं है` in "याद नहीं है"
as a third party, `सात हज़ार सात सौ इक्यासी` as 77 — Hindi digits parse, Hindi numbers do not.

So this is the fallback: the local parse runs first and costs nothing, which keeps the round
trip off the common path and spends it where code was guessing.

One forced tool call, no streaming, a hard timeout. On any failure the caller falls back to
its own reading — a provider hiccup must never block verification.
"""

import json
import logging
from enum import StrEnum

import openai
from pydantic import BaseModel, ConfigDict, ValidationError

from emi_agent.guardrails import LAST4_LENGTH, extract_digits

logger = logging.getLogger("emi_agent.comprehension")

#: Hard ceiling. A borrower is waiting, so a slow answer is worse than no answer.
DEFAULT_TIMEOUT_S = 1.5


class TurnMeaning(StrEnum):
    """What a borrower's turn meant, before the reminder has been given.

    Scoped to identity and verification: once the loan is being discussed the model drives
    directly and needs no classification from us.
    """

    CONFIRMED_IDENTITY = "confirmed_identity"
    DENIED_IDENTITY = "denied_identity"
    THIRD_PARTY = "third_party"
    GAVE_DIGITS = "gave_digits"
    ASKED_TO_STOP = "asked_to_stop"
    UNCLEAR = "unclear"


class TurnReading(BaseModel):
    """The model's reading of one turn."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    meaning: TurnMeaning
    #: Four digits if the borrower said a number, normalised to ASCII. Empty otherwise.
    digits: str = ""


_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "note_turn",
            "description": (
                "Record what the borrower's last turn meant. Call this exactly once."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "meaning": {
                        "type": "string",
                        "enum": [m.value for m in TurnMeaning],
                        "description": (
                            "confirmed_identity when they say they are the person asked"
                            " for; denied_identity when they say they are not;"
                            " third_party when someone else answered or it is a wrong"
                            " number; gave_digits when they spoke a number;"
                            " asked_to_stop when they want the call to end;"
                            " unclear when none of these fit."
                        ),
                    },
                    "digits": {
                        "type": "string",
                        "description": (
                            "If they spoke a number, write it as digits only, for example"
                            " 7781. A number said as words in any language becomes digits:"
                            " सात हज़ार सात सौ इक्यासी is 7781. Empty string if they did"
                            " not say a number."
                        ),
                    },
                },
                "required": ["meaning"],
            },
        },
    }
]

_INSTRUCTIONS = (
    "You classify one turn of a phone call. You do not reply to the borrower and you do not"
    " speak. Read what they said and call note_turn once with your reading.\n\n"
    "A sentence can deny being the person and still name who is speaking — treat that as"
    " denied_identity, not a confirmation. Someone answering for the borrower, or saying it"
    " is the wrong number, is third_party. A number spoken as words in any language is"
    " gave_digits, and you must write it out as digits.\n\n"
    "Refusing is not denying. A caller who will not confirm anything until they are told"
    " what the call is about, who will not give details to a stranger, who cannot remember"
    " their number, or who is simply demanding to know who is calling, has told you nothing"
    " about who they are — that is unclear. Only denied_identity when they actually say"
    " they are not that person. Suspicion of an unexpected call is what the right person"
    " sounds like, and treating it as a denial ends the call on them."
)


async def read_turn(
    client: openai.AsyncOpenAI,
    *,
    model: str,
    transcript: str,
    agent_asked: str,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> TurnReading | None:
    """Ask the model what this turn meant. Returns None if it could not be determined.

    `agent_asked` is the question the borrower is answering; "no" means something different
    after "are you Farhan?" than after "can you pay today?".
    """
    if not transcript.strip():
        return None

    try:
        response = await client.chat.completions.create(
            model=model,
            temperature=0.0,
            tools=_TOOL,
            # Electron answers in plain text otherwise, leaving nothing to route on. It also
            # silences the prose, which is fine: nothing here is ever spoken.
            tool_choice="required",
            timeout=timeout_s,
            messages=[
                {"role": "system", "content": _INSTRUCTIONS},
                {
                    "role": "user",
                    "content": (
                        f"The agent asked: {agent_asked}\nThe borrower replied: {transcript}"
                    ),
                },
            ],
        )
    except Exception as exc:
        logger.warning("turn comprehension unavailable: %s", type(exc).__name__)
        return None

    return _parse(response)


def _parse(response: object) -> TurnReading | None:
    choices = getattr(response, "choices", None) or []
    if not choices:
        return None

    calls = getattr(choices[0].message, "tool_calls", None) or []
    if not calls:
        return None

    try:
        payload = json.loads(calls[0].function.arguments or "{}")
    except (json.JSONDecodeError, AttributeError):
        return None

    # Normalised, not trusted: the guardrail comparison must run on a value code produced.
    digits = extract_digits(str(payload.get("digits") or ""))
    payload["digits"] = digits[-LAST4_LENGTH:] if len(digits) >= LAST4_LENGTH else digits

    try:
        return TurnReading.model_validate(payload)
    except ValidationError:
        logger.warning("turn comprehension returned an unrecognised reading")
        return None
