"""The silence monitor is the only thing that can act when the borrower stops responding.

It runs on a real clock in a live call, so these tests use a short window and assert the
timing behaviour directly rather than mocking time.
"""

import asyncio

import pytest

from emi_agent.silence import SilenceMonitor

WINDOW = 0.05
SETTLE = WINDOW * 3


def make_monitor(max_silences: int = 2) -> tuple[SilenceMonitor, list[int]]:
    fired: list[int] = []

    async def on_silence(count: int) -> None:
        fired.append(count)

    return (
        SilenceMonitor(timeout_s=WINDOW, max_silences=max_silences, on_silence=on_silence),
        fired,
    )


class TestFiring:
    async def test_it_fires_after_the_window(self) -> None:
        monitor, fired = make_monitor()

        monitor.arm()
        await asyncio.sleep(SETTLE)

        assert fired == [1]

    async def test_it_does_not_fire_before_the_window(self) -> None:
        monitor, fired = make_monitor()

        monitor.arm()
        await asyncio.sleep(WINDOW / 4)

        assert fired == []
        await monitor.aclose()

    async def test_consecutive_silences_count_up(self) -> None:
        """The second silence is what ends the call, so the count has to carry."""
        monitor, fired = make_monitor()

        monitor.arm()
        await asyncio.sleep(SETTLE)
        monitor.arm()
        await asyncio.sleep(SETTLE)

        assert fired == [1, 2]
        assert monitor.count == 2


class TestResetting:
    async def test_a_real_turn_clears_the_streak(self) -> None:
        """Two silences means two in a row, not two in a call."""
        monitor, fired = make_monitor()

        monitor.arm()
        await asyncio.sleep(SETTLE)
        assert monitor.count == 1

        monitor.heard_from_borrower()
        monitor.arm()
        await asyncio.sleep(SETTLE)

        assert fired == [1, 1], "the second silence should count as a first again"
        assert monitor.count == 1

    async def test_hearing_from_the_borrower_closes_the_window(self) -> None:
        monitor, fired = make_monitor()

        monitor.arm()
        monitor.heard_from_borrower()
        await asyncio.sleep(SETTLE)

        assert fired == []
        assert monitor.armed is False

    async def test_disarming_does_not_count_a_silence(self) -> None:
        monitor, fired = make_monitor()

        monitor.arm()
        monitor.disarm()
        await asyncio.sleep(SETTLE)

        assert fired == []
        assert monitor.count == 0


class TestRobustness:
    async def test_arming_twice_does_not_double_fire(self) -> None:
        """The agent can return to listening more than once; only one window may be open."""
        monitor, fired = make_monitor()

        monitor.arm()
        monitor.arm()
        monitor.arm()
        await asyncio.sleep(SETTLE)

        assert fired == [1]

    async def test_nothing_fires_after_close(self) -> None:
        monitor, fired = make_monitor()

        monitor.arm()
        await monitor.aclose()
        await asyncio.sleep(SETTLE)

        assert fired == []

    async def test_arming_after_close_is_ignored(self) -> None:
        """The call is over; a late event must not resurrect the timer."""
        monitor, fired = make_monitor()

        await monitor.aclose()
        monitor.arm()
        await asyncio.sleep(SETTLE)

        assert fired == []
        assert monitor.armed is False

    async def test_close_leaves_no_pending_task(self) -> None:
        monitor, _ = make_monitor()

        monitor.arm()
        await monitor.aclose()

        assert monitor.armed is False

    async def test_a_failing_handler_does_not_propagate(self) -> None:
        """A silence must never take the call down with it."""

        async def boom(count: int) -> None:
            raise RuntimeError("handler exploded")

        monitor = SilenceMonitor(timeout_s=WINDOW, max_silences=2, on_silence=boom)

        monitor.arm()
        await asyncio.sleep(SETTLE)

        assert monitor.count == 1

    async def test_close_is_safe_when_never_armed(self) -> None:
        monitor, _ = make_monitor()

        await monitor.aclose()

        assert monitor.armed is False

    @pytest.mark.parametrize("cap", [1, 3])
    async def test_the_cap_is_carried_not_enforced_here(self, cap: int) -> None:
        """The monitor counts and reports; the caller decides what the cap means."""
        monitor, fired = make_monitor(max_silences=cap)

        for _ in range(cap):
            monitor.arm()
            await asyncio.sleep(SETTLE)

        assert fired == list(range(1, cap + 1))
