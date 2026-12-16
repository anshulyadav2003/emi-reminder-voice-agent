"""Rules we refuse to leave to the model.

Verification is compared in code, never inside the model, and the digits never reach a log
line. Pure and called from the turn path, so it must stay cheap.
"""

import re
import unicodedata

from pydantic import BaseModel, ConfigDict

#: Spoken digits, English and Hindi; Devanagari numerals are already digits to Python.
_UNIT_WORDS: dict[str, str] = {
    # English
    "zero": "0",
    "oh": "0",
    "o": "0",
    "nought": "0",
    "naught": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    # Hindi, Devanagari
    "शून्य": "0",
    "एक": "1",
    "दो": "2",
    "तीन": "3",
    "चार": "4",
    "पांच": "5",
    "पाँच": "5",
    "छह": "6",
    "छे": "6",
    "सात": "7",
    "आठ": "8",
    "नौ": "9",
    # Hindi, romanised: some recognisers transliterate rather than render Devanagari
    "shunya": "0",
    "ek": "1",
    "do": "2",
    "teen": "3",
    "char": "4",
    "chaar": "4",
    "panch": "5",
    "paanch": "5",
    "chhe": "6",
    "chah": "6",
    "saat": "7",
    "aath": "8",
    "nau": "9",
}

#: Tens words combine with a following unit: "forty two" is 42, not 40 then 2.
_TENS_WORDS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fourty": 40,  # common recogniser spelling
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

#: "nineteen" style words, which people use for pairs such as "nineteen ninety".
_TEEN_WORDS: dict[str, int] = {
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

_REPEAT_WORDS: dict[str, int] = {"double": 2, "triple": 3, "treble": 3}

#: Stripped before parsing: the phrase contains "four" and would add a spurious digit.
_PHRASE_NOISE = re.compile(
    r"\b(?:the\s+)?last\s+(?:four|4)\s*(?:digits?|numbers?)?\b"
    r"|\b(?:four|4)\s+digits?\b"
    r"|\bआखिरी\s+चार\b"
    r"|\bचार\s+अंक(?:ों)?\b",
    flags=re.IGNORECASE,
)

#: A contiguous group of exactly four digits, the common recogniser output.
_FOUR_DIGIT_GROUP = re.compile(r"(?<!\d)(\d{4})(?!\d)")

#: Splits on whitespace and punctuation, not `\w`: that shreds "चार" into "च" and "र".
_TOKEN = re.compile(r"\d+|[^\s\d.,;:!?()\[\]{}<>/\\|_+=-]+", flags=re.UNICODE)

LAST4_LENGTH = 4


class VerificationResult(BaseModel):
    """The outcome of checking one borrower turn against the stored digits.

    `digits_heard` sets the tone: nothing recognisable is an unclear line, so re-ask without
    burning an attempt; digits that did not match are a real failure.

    `carry` holds leftover digits, because pauses close a turn mid-number — without it
    "seven seven" then "eight one" is never four digits and the agent asks forever.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    matched: bool
    digits_heard: bool
    attempts_used: int
    attempts_remaining: int
    carry: str = ""

    @property
    def exhausted(self) -> bool:
        return not self.matched and self.attempts_remaining <= 0


def normalise_unicode_digits(text: str) -> str:
    """Fold Devanagari and other Unicode numerals down to ASCII digits."""
    folded = []
    for char in text:
        if char.isdigit() and not char.isascii():
            try:
                folded.append(str(unicodedata.digit(char)))
                continue
            except (TypeError, ValueError):  # pragma: no cover - defensive
                pass
        folded.append(char)
    return "".join(folded)


def extract_last4(transcript: str) -> str | None:
    """Pull four spoken digits out of a borrower turn, or return None.

    Handles plain digits, digit-by-digit English and Hindi, "forty two seventy one" groups,
    and "double seven" repeats. None rather than a guess below four digits: a re-ask costs a
    polite turn, a wrong match costs a disclosure.
    """
    if not transcript:
        return None

    text = normalise_unicode_digits(transcript)
    text = _PHRASE_NOISE.sub(" ", text)

    direct = _FOUR_DIGIT_GROUP.search(text)
    if direct:
        return direct.group(1)

    digits = _digits_from_words(text)
    return digits if len(digits) == LAST4_LENGTH else None


def extract_digits(transcript: str) -> str:
    """Every digit in a turn, in order, however many there are.

    Not insisting on four is what lets digits spoken across several turns be stitched.
    """
    if not transcript:
        return ""

    text = normalise_unicode_digits(transcript)
    text = _PHRASE_NOISE.sub(" ", text)
    return _digits_from_words(text)


def check_verification(
    transcript: str,
    expected_last4: str,
    attempts_used: int,
    max_attempts: int,
    carry: str = "",
) -> VerificationResult:
    """Compare what the borrower said against the stored digits.

    `carry` holds digits from the previous turn, so a number read with pauses still assembles;
    only the last four are compared, so a fresh answer supersedes earlier fragments. Pure, and
    it reports matched or not and nothing else, so it cannot reveal which part was wrong.
    """
    accumulated = carry + extract_digits(transcript)

    if len(accumulated) < LAST4_LENGTH:
        # Re-ask without spending an attempt: a half-heard number is a line problem.
        return VerificationResult(
            matched=False,
            digits_heard=False,
            attempts_used=attempts_used,
            attempts_remaining=max(max_attempts - attempts_used, 0),
            carry=accumulated,
        )

    heard = accumulated[-LAST4_LENGTH:]

    if heard == expected_last4:
        return VerificationResult(
            matched=True,
            digits_heard=True,
            attempts_used=attempts_used,
            attempts_remaining=max(max_attempts - attempts_used, 0),
        )

    spent = attempts_used + 1
    return VerificationResult(
        matched=False,
        digits_heard=True,
        attempts_used=spent,
        attempts_remaining=max(max_attempts - spent, 0),
        # Cleared on purpose: carrying a tail forward would shift the window on the retry.
        carry="",
    )


def _digits_from_words(text: str) -> str:
    tokens = [token.lower() for token in _TOKEN.findall(text)]
    digits: list[str] = []
    index = 0

    while index < len(tokens):
        token = tokens[index]

        if token.isdigit():
            digits.append(token)
            index += 1
            continue

        repeat = _REPEAT_WORDS.get(token)
        if repeat and index + 1 < len(tokens):
            following = _UNIT_WORDS.get(tokens[index + 1])
            if following is not None:
                digits.append(following * repeat)
                index += 2
                continue

        tens = _TENS_WORDS.get(token)
        if tens is not None:
            unit = _UNIT_WORDS.get(tokens[index + 1]) if index + 1 < len(tokens) else None
            if unit is not None and unit != "0":
                digits.append(str(tens + int(unit)))
                index += 2
            else:
                digits.append(str(tens))
                index += 1
            continue

        teen = _TEEN_WORDS.get(token)
        if teen is not None:
            digits.append(str(teen))
            index += 1
            continue

        unit = _UNIT_WORDS.get(token)
        if unit is not None:
            digits.append(unit)
        index += 1

    return "".join(digits)


# --------------------------------------------------------------------------------------
# Redaction: every log line passes through here, so it cannot be forgotten at a call site.
# --------------------------------------------------------------------------------------

REDACTED = "[redacted]"

#: Never reach a log line. Case-insensitive substrings, so `expected_last4` is covered too.
_SENSITIVE_KEY_PARTS = (
    "last4",
    "digit",
    "dob",
    "date_of_birth",
    "token",
    "secret",
    "api_key",
    "password",
    "payment_link",
    "link_url",
    "transcript",
    "utterance",
)

#: Logged verbatim: reconstructing a call needs these, and a `borrower_id` of "LF-1042" is
#: not a leak. Only as fields; message prose is still scanned.
_IDENTIFIER_KEYS = frozenset(
    {
        "call_id",
        "borrower_id",
        "reference",
        # Framework correlation ids: masking a digit run inside them breaks the trail.
        "job_id",
        "request_id",
        "speech_id",
        "room",
        "tid",
    }
)

#: For values interpolated into a message rather than passed as their own field.
_TEXT_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Any run of four or more digits: last-four values, card-like numbers, phone numbers.
    re.compile(r"(?<!\d)\d{4,}(?!\d)"),
    # ISO dates, which is how a date of birth would appear.
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    # Mock payment link tokens.
    re.compile(r"\bpay\.lumen[\w./-]*", flags=re.IGNORECASE),
)


def is_sensitive_key(key: str) -> bool:
    """Whether a log field name holds something that must never be written."""
    lowered = key.lower()
    return any(part in lowered for part in _SENSITIVE_KEY_PARTS)


def redact_text(text: str) -> str:
    """Mask sensitive values inside a free-text string."""
    for pattern in _TEXT_PATTERNS:
        text = pattern.sub(REDACTED, text)
    return text


def redact(fields: dict[str, object]) -> dict[str, object]:
    """Return a copy of `fields` safe to log.

    Everything not keyed as sensitive is still scanned as text, since a borrower's digits can
    arrive inside an otherwise innocent message.
    """
    safe: dict[str, object] = {}
    for key, value in fields.items():
        if is_sensitive_key(key):
            safe[key] = REDACTED
        elif key in _IDENTIFIER_KEYS:
            safe[key] = value
        elif isinstance(value, str):
            safe[key] = redact_text(value)
        elif isinstance(value, dict):
            safe[key] = redact(value)  # type: ignore[arg-type]
        else:
            safe[key] = value
    return safe
