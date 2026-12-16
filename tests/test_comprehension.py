"""The model is consulted only when our own parsing is stuck, so its failure must be safe.

Every path that cannot produce a confident reading has to return None, because the caller
falls back to the local reading and a verification turn must never be blocked by a provider
problem.
"""

from types import SimpleNamespace

import pytest

from emi_agent.comprehension import TurnMeaning, TurnReading, _parse, read_turn


def tool_response(arguments: str) -> SimpleNamespace:
    """The shape of a chat completion carrying one tool call."""
    call = SimpleNamespace(function=SimpleNamespace(name="note_turn", arguments=arguments))
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[call]))]
    )


class FakeClient:
    """Stands in for the OpenAI client. Returns a canned response or raises."""

    def __init__(self, response: object = None, error: Exception | None = None) -> None:
        self._response = response
        self._error = error
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self._error is not None:
            raise self._error
        return self._response


class TestParsing:
    def test_a_well_formed_reading_is_returned(self) -> None:
        reading = _parse(tool_response('{"meaning": "denied_identity", "digits": ""}'))

        assert reading == TurnReading(meaning=TurnMeaning.DENIED_IDENTITY, digits="")

    def test_digits_are_normalised_by_our_own_parser(self) -> None:
        """The comparison downstream is a guardrail, so it runs on a value code produced."""
        reading = _parse(tool_response('{"meaning": "gave_digits", "digits": "7781"}'))

        assert reading is not None
        assert reading.digits == "7781"

    def test_devanagari_digits_from_the_model_are_folded(self) -> None:
        reading = _parse(tool_response('{"meaning": "gave_digits", "digits": "७७८१"}'))

        assert reading is not None
        assert reading.digits == "7781"

    def test_a_longer_number_is_trimmed_to_the_last_four(self) -> None:
        reading = _parse(tool_response('{"meaning": "gave_digits", "digits": "9876543210"}'))

        assert reading is not None
        assert reading.digits == "3210"

    def test_a_missing_digits_field_is_fine(self) -> None:
        reading = _parse(tool_response('{"meaning": "confirmed_identity"}'))

        assert reading is not None
        assert reading.digits == ""

    @pytest.mark.parametrize(
        "payload",
        ['{"meaning": "something_else"}', "{}", "not json at all", ""],
    )
    def test_anything_unrecognised_returns_none(self, payload: str) -> None:
        assert _parse(tool_response(payload)) is None

    def test_a_response_without_a_tool_call_returns_none(self) -> None:
        """Electron answers in plain text unless forced, and there is nothing to route on."""
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=None))]
        )

        assert _parse(response) is None

    def test_an_empty_response_returns_none(self) -> None:
        assert _parse(SimpleNamespace(choices=[])) is None


class TestReadTurn:
    async def test_a_reading_is_returned(self) -> None:
        client = FakeClient(tool_response('{"meaning": "gave_digits", "digits": "7781"}'))

        reading = await read_turn(
            client, model="electron", transcript="सात हज़ार सात सौ इक्यासी", agent_asked="digits?"
        )

        assert reading is not None
        assert reading.meaning is TurnMeaning.GAVE_DIGITS
        assert reading.digits == "7781"

    async def test_the_tool_call_is_forced(self) -> None:
        """Without this Electron replies in prose and the classification is lost."""
        client = FakeClient(tool_response('{"meaning": "unclear"}'))

        await read_turn(client, model="electron", transcript="hmm", agent_asked="digits?")

        assert client.calls[0]["tool_choice"] == "required"
        assert client.calls[0]["temperature"] == 0.0

    async def test_the_question_asked_is_included(self) -> None:
        """ "No" means something different after "are you Farhan?" than after "can you pay?"."""
        client = FakeClient(tool_response('{"meaning": "denied_identity"}'))

        await read_turn(
            client, model="electron", transcript="नहीं", agent_asked="Are you Farhan Qureshi?"
        )

        sent = str(client.calls[0]["messages"])
        assert "Are you Farhan Qureshi?" in sent
        assert "नहीं" in sent

    async def test_a_provider_failure_falls_back_rather_than_raising(self) -> None:
        client = FakeClient(error=TimeoutError("too slow"))

        reading = await read_turn(
            client, model="electron", transcript="कुछ", agent_asked="digits?"
        )

        assert reading is None

    async def test_an_empty_transcript_is_not_sent(self) -> None:
        client = FakeClient(tool_response('{"meaning": "unclear"}'))

        reading = await read_turn(client, model="electron", transcript="   ", agent_asked="?")

        assert reading is None
        assert client.calls == []

    async def test_the_timeout_is_passed_through(self) -> None:
        client = FakeClient(tool_response('{"meaning": "unclear"}'))

        await read_turn(
            client, model="electron", transcript="hmm", agent_asked="?", timeout_s=0.8
        )

        assert client.calls[0]["timeout"] == 0.8
