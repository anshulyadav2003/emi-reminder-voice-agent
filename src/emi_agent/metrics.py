"""Per-turn latency measurement.

LiveKit already instruments the pipeline and correlates stages by `speech_id`, so this
re-times nothing; it collects the framework's numbers per turn and summarises at call end:

    endpointing wait → transcription → LLM first token → TTS first byte

No LiveKit imports — `agent.py` feeds the numbers in — which keeps the summary maths
testable without a session. Nothing is enforced or printed mid-call either: instrumentation
that adds latency defeats its own purpose.
"""

from dataclasses import dataclass, field
from statistics import median

from emi_agent.models import LatencySummary


@dataclass
class TurnLatency:
    """Stage timings for one agent turn, in milliseconds.

    Stages arrive from separate events, so every field is optional until its event fires.
    """

    speech_id: str
    endpointing_ms: float | None = None
    transcription_ms: float | None = None
    llm_first_token_ms: float | None = None
    tts_first_byte_ms: float | None = None

    @property
    def response_ms(self) -> float | None:
        """What the borrower waited: endpointing, then generation, then synthesis.

        Transcription is excluded: it overlaps the endpointing window, so counting it
        would double-count.
        """
        if self.tts_first_byte_ms is None:
            return None
        parts = [self.endpointing_ms, self.llm_first_token_ms, self.tts_first_byte_ms]
        return sum(part for part in parts if part is not None)

    @property
    def complete(self) -> bool:
        return self.response_ms is not None


@dataclass
class LatencyRecorder:
    """Collects turn timings for one call and summarises them at the end."""

    turns: dict[str, TurnLatency] = field(default_factory=dict)
    prompt_tokens: int = 0
    cached_prompt_tokens: int = 0

    def record_endpointing(
        self, speech_id: str, *, end_of_utterance_s: float, transcription_s: float | None = None
    ) -> None:
        turn = self._turn(speech_id)
        turn.endpointing_ms = _ms(end_of_utterance_s)
        if transcription_s is not None:
            turn.transcription_ms = _ms(transcription_s)

    def record_llm(
        self,
        speech_id: str,
        *,
        ttft_s: float,
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
    ) -> None:
        self._turn(speech_id).llm_first_token_ms = _ms(ttft_s)
        self.prompt_tokens += max(prompt_tokens, 0)
        self.cached_prompt_tokens += max(cached_tokens, 0)

    def record_tts(self, speech_id: str, *, ttfb_s: float) -> None:
        # Only the first segment matters: later ones play after the borrower stopped waiting.
        turn = self._turn(speech_id)
        if turn.tts_first_byte_ms is None:
            turn.tts_first_byte_ms = _ms(ttfb_s)

    def completed_turns(self) -> list[TurnLatency]:
        return [turn for turn in self.turns.values() if turn.complete]

    def summary(self) -> LatencySummary:
        """Median and p90 of the borrower's wait, plus per-stage medians."""
        completed = self.completed_turns()
        if not completed:
            return LatencySummary(prompt_cache_hit_rate=self._cache_hit_rate())

        responses = [turn.response_ms for turn in completed if turn.response_ms is not None]
        return LatencySummary(
            turns_measured=len(completed),
            response_median_ms=round(median(responses), 1),
            response_p90_ms=round(percentile(responses, 90), 1),
            endpointing_median_ms=_median_of(turn.endpointing_ms for turn in completed),
            transcription_median_ms=_median_of(turn.transcription_ms for turn in completed),
            llm_first_token_median_ms=_median_of(turn.llm_first_token_ms for turn in completed),
            tts_first_byte_median_ms=_median_of(turn.tts_first_byte_ms for turn in completed),
            prompt_cache_hit_rate=self._cache_hit_rate(),
        )

    def _turn(self, speech_id: str) -> TurnLatency:
        if speech_id not in self.turns:
            self.turns[speech_id] = TurnLatency(speech_id=speech_id)
        return self.turns[speech_id]

    def _cache_hit_rate(self) -> float | None:
        if self.prompt_tokens <= 0:
            return None
        return round(self.cached_prompt_tokens / self.prompt_tokens, 3)


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile.

    Over interpolation because with a handful of turns an interpolated p90 reports a latency
    nobody experienced.
    """
    if not values:
        raise ValueError("percentile of an empty sequence")

    ordered = sorted(values)
    rank = max(1, min(len(ordered), ceil_int(pct / 100 * len(ordered))))
    return ordered[rank - 1]


def ceil_int(value: float) -> int:
    whole = int(value)
    return whole if value == whole else whole + 1


def _median_of(values) -> float | None:
    present = [value for value in values if value is not None]
    return round(median(present), 1) if present else None


def _ms(seconds: float) -> float:
    return max(seconds * 1000.0, 0.0)
