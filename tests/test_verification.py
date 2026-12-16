"""Digit extraction decides whether the disclosure gate opens, so it is tested broadly.

The guiding rule under test: extraction returns None rather than guessing. A re-ask costs
one polite turn, a wrong match costs a disclosure.
"""

import pytest

from emi_agent.guardrails import check_verification, extract_last4, normalise_unicode_digits


class TestPlainDigits:
    @pytest.mark.parametrize(
        ("transcript", "expected"),
        [
            ("4271", "4271"),
            ("It's 4271", "4271"),
            ("my number ends in 4271, yes", "4271"),
            ("4271.", "4271"),
            ("the last four digits are 4271", "4271"),
            ("last 4 digits 8392", "8392"),
        ],
    )
    def test_digits_are_read_directly(self, transcript: str, expected: str) -> None:
        assert extract_last4(transcript) == expected

    def test_the_phrase_last_four_does_not_contribute_a_digit(self) -> None:
        """ "last four digits" contains "four"; without stripping it we would read 44271."""
        assert extract_last4("the last four digits are four two seven one") == "4271"


class TestSpokenEnglish:
    @pytest.mark.parametrize(
        ("transcript", "expected"),
        [
            ("four two seven one", "4271"),
            ("eight three nine two", "8392"),
            ("five five one six", "5516"),
            ("two two zero eight", "2208"),
            ("nine one three four", "9134"),
            ("six oh four three", "6043"),
            ("seven seven eight one", "7781"),
        ],
    )
    def test_digit_by_digit(self, transcript: str, expected: str) -> None:
        assert extract_last4(transcript) == expected

    @pytest.mark.parametrize(
        ("transcript", "expected"),
        [
            ("forty two seventy one", "4271"),
            ("eighty three ninety two", "8392"),
            ("fifty five sixteen", "5516"),
            ("twenty two zero eight", "2208"),
            ("sixty forty three", "6043"),
        ],
    )
    def test_grouped_forms(self, transcript: str, expected: str) -> None:
        assert extract_last4(transcript) == expected

    def test_repeat_words(self) -> None:
        assert extract_last4("double seven eight one") == "7781"
        assert extract_last4("triple two eight") == "2228"

    def test_digits_embedded_in_a_longer_sentence(self) -> None:
        assert extract_last4("umm I think it is four two seven one, right?") == "4271"


class TestSpokenHindi:
    @pytest.mark.parametrize(
        ("transcript", "expected"),
        [
            ("चार दो सात एक", "4271"),
            ("आठ तीन नौ दो", "8392"),
            ("पांच पांच एक छह", "5516"),
            ("दो दो शून्य आठ", "2208"),
        ],
    )
    def test_devanagari_words(self, transcript: str, expected: str) -> None:
        assert extract_last4(transcript) == expected

    def test_devanagari_numerals(self) -> None:
        assert extract_last4("४२७१") == "4271"
        assert normalise_unicode_digits("४२७१") == "4271"

    def test_romanised_hindi(self) -> None:
        assert extract_last4("chaar do saat ek") == "4271"
        assert extract_last4("aath teen nau do") == "8392"

    def test_mixed_hindi_and_english(self) -> None:
        assert extract_last4("last four digits हैं चार दो सात एक") == "4271"


class TestRefusalToGuess:
    @pytest.mark.parametrize(
        "transcript",
        [
            "",
            "hello?",
            "who is this",
            "I don't remember",
            "427",
            "four two seven",
            "42715",
            "four two seven one five",
            "yes speaking",
            "कौन बोल रहा है",
        ],
    )
    def test_anything_that_is_not_four_digits_returns_none(self, transcript: str) -> None:
        assert extract_last4(transcript) is None

    def test_a_longer_number_is_not_silently_trimmed(self) -> None:
        assert extract_last4("my number is 9876543210") is None


class TestCheckVerification:
    def test_a_match_passes_without_spending_an_attempt(self) -> None:
        result = check_verification(
            "four two seven one", "4271", attempts_used=0, max_attempts=2
        )

        assert result.matched is True
        assert result.digits_heard is True
        assert result.attempts_used == 0
        assert result.exhausted is False

    def test_a_wrong_answer_spends_an_attempt(self) -> None:
        result = check_verification("1234", "4271", attempts_used=0, max_attempts=2)

        assert result.matched is False
        assert result.digits_heard is True
        assert result.attempts_used == 1
        assert result.attempts_remaining == 1
        assert result.exhausted is False

    def test_unclear_speech_does_not_spend_an_attempt(self) -> None:
        """A mumble is a line problem, not a failed answer. Re-ask without penalty."""
        result = check_verification("sorry, what?", "4271", attempts_used=0, max_attempts=2)

        assert result.matched is False
        assert result.digits_heard is False
        assert result.attempts_used == 0
        assert result.attempts_remaining == 2

    def test_the_second_wrong_answer_exhausts_the_cap(self) -> None:
        result = check_verification("1234", "4271", attempts_used=1, max_attempts=2)

        assert result.matched is False
        assert result.attempts_used == 2
        assert result.attempts_remaining == 0
        assert result.exhausted is True

    def test_a_correct_answer_after_one_failure_still_passes(self) -> None:
        result = check_verification("4271", "4271", attempts_used=1, max_attempts=2)

        assert result.matched is True
        assert result.exhausted is False

    def test_result_reveals_nothing_about_the_expected_value(self) -> None:
        """Near-miss and far-miss must be indistinguishable in everything but the echo.

        `carry` differs because it holds the digits the borrower themselves said, which the
        caller already has. Nothing in the result may depend on the stored digits beyond
        the boolean match.
        """
        near = check_verification("4272", "4271", attempts_used=0, max_attempts=2)
        far = check_verification("1111", "4271", attempts_used=0, max_attempts=2)

        assert near.model_dump(exclude={"carry"}) == far.model_dump(exclude={"carry"})

    def test_carry_depends_on_the_transcript_not_the_stored_digits(self) -> None:
        against_one = check_verification("4272", "4271", attempts_used=0, max_attempts=2)
        against_other = check_verification("4272", "9999", attempts_used=0, max_attempts=2)

        assert against_one.carry == against_other.carry

    def test_a_single_attempt_cap_is_honoured(self) -> None:
        result = check_verification("1234", "4271", attempts_used=0, max_attempts=1)

        assert result.exhausted is True


class TestDigitsSplitAcrossTurns:
    """A borrower reading digits with pauses gets their turn closed mid-number.

    Before the carry, each fragment parsed to None, which re-asked without spending an
    attempt — so the agent asked forever and the call could never pass verification.
    """

    def test_two_fragments_assemble(self) -> None:
        first = check_verification("Seven seven.", "7781", attempts_used=0, max_attempts=2)

        assert first.matched is False
        assert first.digits_heard is False
        assert first.attempts_used == 0, "a half-heard number must not spend an attempt"
        assert first.carry == "77"

        second = check_verification(
            "Eight one.", "7781", attempts_used=0, max_attempts=2, carry=first.carry
        )

        assert second.matched is True

    def test_four_single_digit_turns_assemble(self) -> None:
        carry = ""
        for fragment in ("Seven.", "Seven.", "Eight.", "One."):
            result = check_verification(
                fragment, "7781", attempts_used=0, max_attempts=2, carry=carry
            )
            carry = result.carry

        assert result.matched is True

    def test_hindi_fragments_assemble(self) -> None:
        first = check_verification("सात सात", "7781", attempts_used=0, max_attempts=2)
        second = check_verification(
            "आठ एक", "7781", attempts_used=0, max_attempts=2, carry=first.carry
        )

        assert second.matched is True

    def test_a_complete_answer_supersedes_earlier_fragments(self) -> None:
        """Stale fragments must not poison a later full answer."""
        result = check_verification(
            "seven seven eight one", "7781", attempts_used=0, max_attempts=2, carry="12"
        )

        assert result.matched is True

    def test_a_complete_wrong_answer_clears_the_carry(self) -> None:
        """A full four digits was a real answer, so the retry starts clean."""
        wrong = check_verification("7782", "7781", attempts_used=0, max_attempts=3)

        assert wrong.attempts_used == 1
        assert wrong.carry == ""

        retry = check_verification(
            "seven seven eight one", "7781", attempts_used=1, max_attempts=3, carry=wrong.carry
        )

        assert retry.matched is True

    def test_fragments_never_loop_forever_on_a_wrong_number(self) -> None:
        """Once four digits are assembled, a wrong answer spends an attempt as normal."""
        first = check_verification("One two.", "7781", attempts_used=0, max_attempts=2)
        second = check_verification(
            "Three four.",
            "7781",
            attempts_used=first.attempts_used,
            max_attempts=2,
            carry=first.carry,
        )

        assert second.digits_heard is True
        assert second.attempts_used == 1

    def test_non_numeric_turns_leave_the_carry_alone(self) -> None:
        result = check_verification(
            "sorry, what?", "7781", attempts_used=0, max_attempts=2, carry="77"
        )

        assert result.carry == "77"
        assert result.attempts_used == 0
