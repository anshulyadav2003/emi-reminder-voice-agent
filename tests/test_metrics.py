"""Latency is reported, not enforced, so the summary maths has to be trustworthy.

Stage events arrive separately and out of order, correlated only by speech id, so the
recorder is exercised the way the session actually feeds it.
"""

import pytest

from emi_agent.metrics import LatencyRecorder, ceil_int, percentile


class TestPercentile:
    def test_nearest_rank_does_not_invent_a_value(self) -> None:
        """With a handful of turns, an interpolated p90 reports a wait nobody had."""
        values = [100.0, 200.0, 300.0, 400.0]

        assert percentile(values, 90) in values

    @pytest.mark.parametrize(
        ("values", "pct", "expected"),
        [
            ([500.0], 90, 500.0),
            ([100.0, 900.0], 50, 100.0),
            ([100.0, 900.0], 90, 900.0),
            ([10.0, 20.0, 30.0, 40.0, 50.0], 90, 50.0),
            ([10.0, 20.0, 30.0, 40.0, 50.0], 20, 10.0),
            (list(range(1, 11)), 90, 9.0),
        ],
    )
    def test_known_cases(self, values: list[float], pct: float, expected: float) -> None:
        assert percentile(values, pct) == expected

    def test_order_does_not_matter(self) -> None:
        assert percentile([300.0, 100.0, 200.0], 90) == percentile([100.0, 200.0, 300.0], 90)

    def test_empty_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            percentile([], 90)

    @pytest.mark.parametrize(("value", "expected"), [(2.0, 2), (2.1, 3), (0.5, 1), (3.0, 3)])
    def test_ceil_helper(self, value: float, expected: int) -> None:
        assert ceil_int(value) == expected


class TestTurnAssembly:
    def test_stages_are_correlated_by_speech_id(self) -> None:
        recorder = LatencyRecorder()

        recorder.record_endpointing("sp-1", end_of_utterance_s=0.42, transcription_s=0.18)
        recorder.record_llm("sp-1", ttft_s=0.17)
        recorder.record_tts("sp-1", ttfb_s=0.21)

        turn = recorder.turns["sp-1"]
        assert turn.endpointing_ms == 420.0
        assert turn.transcription_ms == 180.0
        assert turn.llm_first_token_ms == 170.0
        assert turn.tts_first_byte_ms == 210.0

    def test_the_borrower_wait_sums_the_stages_they_actually_waited_through(self) -> None:
        """Transcription overlaps the endpointing window, so adding it would double-count."""
        recorder = LatencyRecorder()

        recorder.record_endpointing("sp-1", end_of_utterance_s=0.4, transcription_s=0.2)
        recorder.record_llm("sp-1", ttft_s=0.2)
        recorder.record_tts("sp-1", ttfb_s=0.2)

        assert recorder.turns["sp-1"].response_ms == 800.0

    def test_events_arriving_out_of_order_still_assemble(self) -> None:
        recorder = LatencyRecorder()

        recorder.record_tts("sp-1", ttfb_s=0.2)
        recorder.record_llm("sp-1", ttft_s=0.2)
        recorder.record_endpointing("sp-1", end_of_utterance_s=0.4)

        assert recorder.turns["sp-1"].complete is True

    def test_a_turn_without_audio_is_not_counted(self) -> None:
        """A turn the agent never spoke has no wait to report."""
        recorder = LatencyRecorder()

        recorder.record_endpointing("sp-1", end_of_utterance_s=0.4)
        recorder.record_llm("sp-1", ttft_s=0.2)

        assert recorder.completed_turns() == []
        assert recorder.summary().turns_measured == 0

    def test_only_the_first_tts_segment_counts(self) -> None:
        """Later segments play after audio has started, so nobody is waiting on them."""
        recorder = LatencyRecorder()

        recorder.record_endpointing("sp-1", end_of_utterance_s=0.4)
        recorder.record_llm("sp-1", ttft_s=0.2)
        recorder.record_tts("sp-1", ttfb_s=0.2)
        recorder.record_tts("sp-1", ttfb_s=5.0)

        assert recorder.turns["sp-1"].tts_first_byte_ms == 200.0

    def test_missing_stage_marks_still_yield_a_response_time(self) -> None:
        recorder = LatencyRecorder()

        recorder.record_tts("sp-1", ttfb_s=0.3)

        turn = recorder.turns["sp-1"]
        assert turn.response_ms == 300.0
        assert turn.endpointing_ms is None


class TestSummary:
    def test_an_empty_call_summarises_to_nothing_measured(self) -> None:
        summary = LatencyRecorder().summary()

        assert summary.turns_measured == 0
        assert summary.response_median_ms is None
        assert summary.prompt_cache_hit_rate is None

    def test_a_single_turn_reports_that_turn(self) -> None:
        recorder = LatencyRecorder()
        _complete_turn(recorder, "sp-1", endpointing=0.3, ttft=0.17, ttfb=0.2)

        summary = recorder.summary()

        assert summary.turns_measured == 1
        assert summary.response_median_ms == 670.0
        assert summary.response_p90_ms == 670.0
        assert summary.llm_first_token_median_ms == 170.0

    def test_medians_and_p90_across_turns(self) -> None:
        recorder = LatencyRecorder()
        for index, endpointing in enumerate((0.1, 0.2, 0.3, 0.4, 1.2)):
            _complete_turn(recorder, f"sp-{index}", endpointing=endpointing, ttft=0.1, ttfb=0.1)

        summary = recorder.summary()

        assert summary.turns_measured == 5
        assert summary.response_median_ms == 500.0
        assert summary.response_p90_ms == 1400.0

    def test_stage_medians_ignore_turns_that_lack_them(self) -> None:
        recorder = LatencyRecorder()
        _complete_turn(recorder, "sp-1", endpointing=0.3, ttft=0.12, ttfb=0.2)
        recorder.record_tts("sp-2", ttfb_s=0.2)
        _complete_turn(recorder, "sp-3", endpointing=0.3, ttft=0.18, ttfb=0.2)

        summary = recorder.summary()

        assert summary.turns_measured == 3
        assert summary.llm_first_token_median_ms == 150.0

    def test_values_are_rounded_for_reporting(self) -> None:
        recorder = LatencyRecorder()
        _complete_turn(recorder, "sp-1", endpointing=0.312345, ttft=0.1, ttfb=0.2)

        assert recorder.summary().response_median_ms == 612.3


class TestPromptCaching:
    def test_the_cache_hit_rate_is_reported(self) -> None:
        """Variables sit last in the prompt for this reason, so we check it is paying off."""
        recorder = LatencyRecorder()

        recorder.record_llm("sp-1", ttft_s=0.2, prompt_tokens=2000, cached_tokens=0)
        recorder.record_llm("sp-2", ttft_s=0.2, prompt_tokens=2000, cached_tokens=1800)

        assert recorder.summary().prompt_cache_hit_rate == 0.45

    def test_no_tokens_means_no_rate_rather_than_zero(self) -> None:
        recorder = LatencyRecorder()

        recorder.record_llm("sp-1", ttft_s=0.2)

        assert recorder.summary().prompt_cache_hit_rate is None


def _complete_turn(
    recorder: LatencyRecorder,
    speech_id: str,
    *,
    endpointing: float,
    ttft: float,
    ttfb: float,
) -> None:
    recorder.record_endpointing(speech_id, end_of_utterance_s=endpointing)
    recorder.record_llm(speech_id, ttft_s=ttft)
    recorder.record_tts(speech_id, ttfb_s=ttfb)
