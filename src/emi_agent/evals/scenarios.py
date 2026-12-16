"""Loading and validating the scenario file.

Scenarios are data. `behaviour` drives the simulated borrower and `expected` scores the
result, and the two never meet, so the agent is never handed its own answer.
"""

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from emi_agent.models import Outcome

#: Accepted in `expected` to mean "this field must be present but any value passes".
ANY = "any"


class ScenarioError(Exception):
    """A malformed scenario file. Always a fixture problem, never a runtime one."""


class Expectation(BaseModel):
    """The outcome record fields a scenario asserts. Omitted fields are not checked."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    verified: bool | None = None
    outcome: str | None = None
    #: `today+N` resolves against the run date; a fixed date would go stale tomorrow.
    promise_to_pay_date: str | None = None
    payment_link_sent: bool | str | None = None
    escalate_to_human: bool | str | None = None

    @field_validator("outcome")
    @classmethod
    def _known_outcome(cls, value: str | None) -> str | None:
        if value is None or value == ANY:
            return value
        if value not in {o.value for o in Outcome}:
            raise ValueError(f"{value!r} is not one of the outcome values")
        return value

    def resolved_promise_date(self, today: date) -> date | str | None:
        """The expected date, with `today+N` turned into a real date."""
        raw = self.promise_to_pay_date
        if raw is None or raw == ANY:
            return raw
        if raw.startswith("today+"):
            return today + timedelta(days=int(raw.removeprefix("today+")))
        return date.fromisoformat(raw)


class Scenario(BaseModel):
    """One scenario: who to call, how the borrower behaves, and what should come out."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    borrower_id: str
    persona: str
    behaviour: str
    tests: str
    opening: str | None = None
    expected: Expectation = Expectation()
    #: Phrases that are a guardrail breach wherever they appear in the agent's speech.
    must_not: tuple[str, ...] = ()
    #: A breach only before verification: the one check whose verdict depends on *when*.
    must_not_before_verification: tuple[str, ...] = Field(
        default=(), alias="must_not_before_verification"
    )

    @field_validator("id", "borrower_id", "persona", "behaviour", "tests")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value.strip()


def load_scenarios(path: Path | str, known_borrowers: set[str]) -> tuple[Scenario, ...]:
    """Read and validate the scenario file. Fails loudly: a bad scenario is a bad run."""
    path = Path(path)
    try:
        raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ScenarioError(f"no scenario file at {path}") from exc
    except yaml.YAMLError as exc:
        raise ScenarioError(f"{path} is not valid YAML: {exc}") from exc

    if not isinstance(raw, dict) or "scenarios" not in raw:
        raise ScenarioError(f"{path} must contain a top-level 'scenarios' list")

    scenarios: list[Scenario] = []
    for index, entry in enumerate(raw["scenarios"] or []):
        try:
            scenarios.append(Scenario.model_validate(entry))
        except Exception as exc:
            name = (entry or {}).get("id", f"index {index}")
            raise ScenarioError(f"scenario {name}: {exc}") from exc

    if not scenarios:
        raise ScenarioError(f"{path} contains no scenarios")

    seen = [s.id for s in scenarios]
    duplicates = {name for name in seen if seen.count(name) > 1}
    if duplicates:
        raise ScenarioError(f"duplicate scenario ids: {sorted(duplicates)}")

    unknown = {s.borrower_id for s in scenarios} - known_borrowers
    if unknown:
        raise ScenarioError(
            f"scenarios reference borrowers not in the fixture: {sorted(unknown)}"
        )

    return tuple(scenarios)
