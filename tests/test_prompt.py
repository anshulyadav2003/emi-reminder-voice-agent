"""The prompt carries the conversational quality, so its structure and content are pinned.

These tests do not judge whether the prose is good — that is judged by listening. They check
the things that break silently: section order, variables last, spoken number forms, and the
guardrails actually appearing in the text.
"""

from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from emi_agent.borrowers import load_borrowers
from emi_agent.config import load_settings
from emi_agent.models import Borrower, Language
from emi_agent.prompt import (
    build_system_prompt,
    spoken_amount,
    spoken_date,
    stable_prefix,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TODAY = date(2026, 12, 14)


@pytest.fixture
def settings():
    return load_settings(REPO_ROOT / "config" / "agent.yaml")


def make_borrower(**overrides) -> Borrower:
    defaults = {
        "borrower_id": "LF-1042",
        "name": "Rohan Mehta",
        "last4_registered_number": "4271",
        "date_of_birth": date(1988, 3, 17),
        "loan_type": "personal loan",
        "emi_amount": Decimal("12500.00"),
        "due_date": date(2026, 12, 18),
        "days_overdue": 0,
        "preferred_language": Language.EN,
    }
    return Borrower(**(defaults | overrides))


class TestSpokenAmounts:
    @pytest.mark.parametrize(
        ("amount", "expected"),
        [
            (Decimal("12500.00"), "twelve thousand five hundred rupees"),
            (Decimal("4850.00"), "four thousand eight hundred fifty rupees"),
            (Decimal("3299.00"), "three thousand two hundred ninety nine rupees"),
            (Decimal("26400.00"), "twenty six thousand four hundred rupees"),
            (Decimal("7200.00"), "seven thousand two hundred rupees"),
            (Decimal("100.00"), "one hundred rupees"),
            (Decimal("1000.00"), "one thousand rupees"),
        ],
    )
    def test_amounts_are_spelled_as_spoken(self, amount: Decimal, expected: str) -> None:
        assert spoken_amount(amount) == expected

    def test_large_amounts_use_the_indian_system(self) -> None:
        """A borrower hears "one lakh", not "a hundred thousand"."""
        assert spoken_amount(Decimal("125000.00")) == "one lakh twenty five thousand rupees"
        assert spoken_amount(Decimal("10000000.00")) == "one crore rupees"

    def test_paise_are_spoken_when_present(self) -> None:
        assert spoken_amount(Decimal("1250.50")) == (
            "one thousand two hundred fifty rupees and fifty paise"
        )

    def test_no_digits_leak_into_the_spoken_form(self) -> None:
        spoken = spoken_amount(Decimal("18750.00"))

        assert not any(character.isdigit() for character in spoken)


class TestSpokenDates:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (date(2026, 12, 5), "the fifth of December"),
            (date(2026, 12, 1), "the first of December"),
            (date(2026, 12, 22), "the twenty-second of December"),
            (date(2026, 10, 28), "the twenty-eighth of October"),
            (date(2026, 1, 31), "the thirty-first of January"),
        ],
    )
    def test_dates_are_spelled_as_spoken(self, value: date, expected: str) -> None:
        assert spoken_date(value) == expected


class TestSectionOrder:
    def test_sections_appear_in_the_order_electron_prefers(self, settings) -> None:
        prompt = build_system_prompt(settings, make_borrower(), TODAY)

        headings = [line for line in prompt.splitlines() if line.startswith("## ")]

        assert headings == [
            "## Role and goal",
            "## Personality",
            "## What you know and what you may say",
            "## How the call goes",
            "## Verification",
            "## Tools",
            "## Ending the call",
            "## Variables",
        ]

    def test_variables_come_last_so_the_prefix_caches(self, settings) -> None:
        prompt = build_system_prompt(settings, make_borrower(), TODAY)

        assert prompt.rindex("## Variables") > max(
            prompt.rindex(heading)
            for heading in ("## Role and goal", "## Verification", "## Tools")
        )

    def test_the_prefix_is_identical_across_borrowers(self, settings) -> None:
        """Prefix caching only pays if everything above the variables is byte-identical."""
        first = stable_prefix(settings, make_borrower(), TODAY)
        second = stable_prefix(
            settings,
            make_borrower(
                borrower_id="LF-1103",
                name="Sunita Devi",
                emi_amount=Decimal("7200.00"),
                preferred_language=Language.HI,
                days_overdue=13,
            ),
            TODAY,
        )

        assert first == second

    def test_the_prefix_changes_with_borrower_language_only_below_the_split(
        self, settings
    ) -> None:
        hindi = build_system_prompt(
            settings, make_borrower(preferred_language=Language.HI), TODAY
        )

        assert "Hindi" in hindi


class TestVariables:
    def test_the_variables_are_the_name_the_date_and_the_language(self, settings) -> None:
        prompt = build_system_prompt(settings, make_borrower(), TODAY)
        variables = prompt.split("## Variables")[1]

        assert "Rohan Mehta" in variables
        assert "the fourteenth of December" in variables
        assert "English" in variables

    @pytest.mark.parametrize(
        ("label", "needle"),
        [
            ("the amount in digits", "12500"),
            ("the amount in words", "twelve thousand five hundred"),
            ("the due date in words", "the eighteenth of December"),
            ("the due date in digits", "2026-12-18"),
            ("the loan type", "personal loan"),
            ("the days overdue", "9 days"),
        ],
    )
    def test_no_loan_figure_reaches_the_prompt(self, settings, label: str, needle: str) -> None:
        """The disclosure gate is structural: the model cannot leak what it was never given.

        Every figure here arrives from fetch_loan_details, which refuses until verification
        passes. Putting any of them back in the prompt would reopen a hole that the state
        machine closes.
        """
        prompt = build_system_prompt(settings, make_borrower(days_overdue=9), TODAY)

        assert needle not in prompt, f"{label} leaked into the prompt"

    def test_no_real_borrowers_figures_reach_their_own_prompt(self, settings) -> None:
        """Guards the worked example in the call flow against drifting onto a real figure.

        An illustrative amount that happens to match the borrower being called is one the
        model can speak before the tool has returned, and it reads as fact.
        """
        for borrower in load_borrowers(REPO_ROOT / "data" / "borrowers.json").values():
            prompt = build_system_prompt(settings, borrower, TODAY)

            assert spoken_amount(borrower.emi_amount) not in prompt
            assert str(int(borrower.emi_amount)) not in prompt
            assert spoken_date(borrower.due_date) not in prompt
            assert borrower.due_date.isoformat() not in prompt

    def test_the_prompt_says_where_the_missing_figures_come_from(self, settings) -> None:
        """Figures absent with no explanation reads as a gap the model will try to fill."""
        prompt = _unwrapped(build_system_prompt(settings, make_borrower(), TODAY))

        assert "Call fetch_loan_details once their identity is confirmed" in prompt

    def test_todays_date_is_supplied_for_relative_date_resolution(self, settings) -> None:
        prompt = build_system_prompt(settings, make_borrower(), TODAY)

        assert "2026-12-14" in prompt

    def test_the_verification_digits_are_never_in_the_prompt(self, settings) -> None:
        """The model is told the result of the check, not the value to check against."""
        prompt = build_system_prompt(settings, make_borrower(), TODAY)

        assert "4271" not in prompt


class TestGuardrailsAppearInTheText:
    @pytest.mark.parametrize(
        "phrase",
        [
            "ask for the borrower by name",
            "Anyone in the household can pick up this phone",
            "waive a fee",
            "restructure",
            "No legal action, no credit score, no recovery",
            "automated assistant",
            "say one short line out loud",
            "a colleague will",
        ],
    )
    def test_each_guardrail_is_stated(self, settings, phrase: str) -> None:
        prompt = _unwrapped(build_system_prompt(settings, make_borrower(), TODAY))

        assert phrase in prompt, f"missing guardrail text: {phrase}"

    def test_the_verification_reason_is_given_not_just_the_rule(self, settings) -> None:
        """A reason generalises to cases we did not script; a bare rule does not."""
        prompt = _unwrapped(build_system_prompt(settings, make_borrower(), TODAY))

        assert "has no business learning" in prompt

    def test_the_attempt_cap_matches_configuration(self, settings) -> None:
        prompt = _unwrapped(build_system_prompt(settings, make_borrower(), TODAY))

        assert f"{settings.verification.max_attempts} attempts in total" in prompt

    def test_the_persona_comes_from_configuration(self, settings) -> None:
        prompt = build_system_prompt(settings, make_borrower(), TODAY)

        assert settings.agent.name in prompt
        assert settings.agent.organization in prompt


class TestAuthoringRules:
    def test_no_shouted_rules(self, settings) -> None:
        """Shouted rules get over-applied: an agent told to ALWAYS confirm confirms trivia."""
        prompt = build_system_prompt(settings, make_borrower(), TODAY)

        for shouted in ("ALWAYS", "NEVER", "MUST", "CRITICAL", "IMPORTANT:"):
            assert shouted not in prompt, shouted

    def test_no_markdown_bullets_of_dont_rules(self, settings) -> None:
        """Long lists of don'ts work worse than telling the model what to do instead."""
        prompt = build_system_prompt(settings, make_borrower(), TODAY)

        assert prompt.count("Do not") < 15

    def test_the_prompt_is_not_a_script(self, settings) -> None:
        """Only one example line is quoted, and it is about number style, not wording."""
        prompt = build_system_prompt(settings, make_borrower(), TODAY)

        assert prompt.count('"') <= 8


def _unwrapped(text: str) -> str:
    """Collapse the prose line wrapping so assertions do not depend on where lines break."""
    return " ".join(text.split())


class TestScriptRule:
    """Hindi must be written in Devanagari, because the voice derives pronunciation from
    the script. Romanised Hindi gets English phonetics applied to it: मैं spelled "main"
    is read as the English word, and सात spelled "saat" comes out as साथ."""

    def test_the_script_rule_is_stated(self, settings) -> None:
        prompt = _unwrapped(build_system_prompt(settings, make_borrower(), TODAY))

        assert "Write each language in its own script" in prompt
        assert "Hindi words go in Devanagari" in prompt
        assert "English words stay in the Latin alphabet" in prompt

    def test_the_reason_is_given_not_just_the_rule(self, settings) -> None:
        prompt = _unwrapped(build_system_prompt(settings, make_borrower(), TODAY))

        assert "works out pronunciation from the script" in prompt

    def test_a_mixed_script_example_is_shown(self, settings) -> None:
        """One example, because the failure is easier to show than to describe."""
        prompt = build_system_prompt(settings, make_borrower(), TODAY)

        assert "मैं आपको payment link" in prompt
