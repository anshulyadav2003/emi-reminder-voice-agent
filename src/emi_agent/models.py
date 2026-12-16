"""Data shapes shared across the agent.

A leaf: everything may import it, it imports nothing of ours, so the import graph stays
acyclic. Enum values are the exact strings in the outcome JSONL, so both read the same.
"""

from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class Language(StrEnum):
    """The languages the agent speaks. `HINGLISH` is code-mixed, not a dialect of either."""

    EN = "en"
    HI = "hi"
    HINGLISH = "hinglish"


class CallStateName(StrEnum):
    """Where the call is in its flow. See `call_flow` for the legal transitions."""

    GREETING = "greeting"
    VERIFYING = "verifying"
    REMINDER = "reminder"
    INTENT = "intent"
    RESOLVING = "resolving"
    CLOSING = "closing"
    WRONG_PARTY = "wrong_party"
    STOPPED = "stopped"
    ENDED = "ended"


class Outcome(StrEnum):
    """How the call concluded. Exactly one of these lands in every outcome record."""

    ALREADY_PAID = "already_paid"
    WILL_PAY_ON_TIME = "will_pay_on_time"
    PROMISE_TO_PAY = "promise_to_pay"
    HARDSHIP = "hardship"
    DISPUTE = "dispute"
    WRONG_PARTY = "wrong_party"
    CALLBACK_REQUESTED = "callback_requested"
    REFUSED_TO_ENGAGE = "refused_to_engage"
    NOT_VERIFIED = "not_verified"
    #: Went quiet through a check-in. A dropped line and a refusal need different follow-ups.
    UNRESPONSIVE = "unresponsive"


class EscalationReason(StrEnum):
    """Why a human needs to pick this up. The agent has no authority beyond flagging it."""

    DISPUTE = "dispute"
    HARDSHIP = "hardship"
    REQUESTED = "requested"


class PaymentChannel(StrEnum):
    """Where a payment link would be sent, if this were not a mock."""

    SMS = "sms"
    WHATSAPP = "whatsapp"


class Borrower(BaseModel):
    """One borrower from the mock fixture.

    `last4_registered_number` is the verification factor; `date_of_birth` is unused today,
    carried so a second factor can be added without a fixture migration.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    borrower_id: str
    name: str
    last4_registered_number: str = Field(pattern=r"^\d{4}$")
    date_of_birth: date
    loan_type: str
    emi_amount: Decimal
    due_date: date
    days_overdue: int = Field(ge=0)
    preferred_language: Language

    @property
    def is_overdue(self) -> bool:
        return self.days_overdue > 0


class CallState(BaseModel):
    """Mutable state for one call.

    Code owns these flags: `outcomes` merges them over what the model reports, and code wins.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    call_id: str
    borrower_id: str
    state: CallStateName = CallStateName.GREETING
    verified: bool = False
    verification_attempts: int = 0
    active_language: Language
    payment_link_sent: bool = False
    escalate_to_human: bool = False
    escalation_reason: EscalationReason | None = None
    promise_to_pay_date: date | None = None
    callback_at: datetime | None = None
    notes: list[str] = Field(default_factory=list)
    #: Consecutive silences. Reset by any real turn, since the rule is two in a row.
    silence_count: int = 0
    turn_count: int = 0
    started_at: datetime
    ended_at: datetime | None = None

    def add_note(self, note: str) -> None:
        """Append a short factual note. Nothing sensitive belongs here (see guardrails)."""
        cleaned = note.strip()
        if cleaned and cleaned not in self.notes:
            self.notes = [*self.notes, cleaned]


class LatencySummary(BaseModel):
    """Per-call timing, in milliseconds. Reported, not enforced, in this phase.

    `response_*` is what the borrower experienced, end of their sentence to first reply; the
    stage fields explain where that gap came from.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    turns_measured: int = 0
    response_median_ms: float | None = None
    response_p90_ms: float | None = None
    endpointing_median_ms: float | None = None
    transcription_median_ms: float | None = None
    llm_first_token_median_ms: float | None = None
    tts_first_byte_median_ms: float | None = None
    #: Share of prompt tokens from cache: how we check the variables-last layout is working.
    prompt_cache_hit_rate: float | None = None


class OutcomeRecord(BaseModel):
    """The one record written per call.

    The first seven fields are mandated by the assignment and must keep these names.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    borrower_id: str
    verified: bool
    outcome: Outcome
    promise_to_pay_date: date | None
    payment_link_sent: bool
    escalate_to_human: bool
    notes: str

    call_id: str
    language: Language
    started_at: datetime
    ended_at: datetime
    turn_count: int
    latency_ms: LatencySummary
