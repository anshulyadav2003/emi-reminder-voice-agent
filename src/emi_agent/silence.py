"""Watching for the borrower going quiet.

A silent borrower produces no turn, so nothing in the prompt can react. This gives the call a
clock: a window opens when the agent stops speaking, silence through it triggers a check-in,
and a second consecutive silence ends the call.

Not LiveKit's `user_away_timeout`, which marks the user away once and stays there, so a
still-silent borrower never produces the second transition the two-strike rule needs.

Driven from outside and never looking at the session, which makes it testable without audio.
"""

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable

logger = logging.getLogger("emi_agent.silence")


class SilenceMonitor:
    """Fires a callback when the borrower has been quiet for `timeout_s`.

    Armed when the agent stops speaking; a real turn cancels it and resets the count, since
    the rule is two silences *in a row*, not two in a call.
    """

    def __init__(
        self,
        *,
        timeout_s: float,
        max_silences: int,
        on_silence: Callable[[int], Awaitable[None]],
    ) -> None:
        self._timeout_s = timeout_s
        self._max_silences = max_silences
        self._on_silence = on_silence
        self._task: asyncio.Task[None] | None = None
        self._count = 0
        self._closed = False

    @property
    def count(self) -> int:
        """Consecutive silences so far."""
        return self._count

    @property
    def armed(self) -> bool:
        return self._task is not None and not self._task.done()

    def arm(self) -> None:
        """Open a fresh window. Safe to call repeatedly; the previous one is discarded."""
        if self._closed:
            return
        self.disarm()
        self._task = asyncio.create_task(self._wait())

    def disarm(self) -> None:
        """Close the window without counting a silence."""
        if self._task is not None and not self._task.done():
            self._task.cancel()
        self._task = None

    def heard_from_borrower(self) -> None:
        """A real turn arrived: close the window and forget the earlier silences."""
        self.disarm()
        self._count = 0

    async def aclose(self) -> None:
        """Stop for good. Called when the call ends, so no task outlives the session."""
        self._closed = True
        task = self._task
        self.disarm()
        if task is not None:
            # Let the cancellation settle rather than leaving a pending task behind.
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def _wait(self) -> None:
        try:
            await asyncio.sleep(self._timeout_s)
        except asyncio.CancelledError:
            return

        if self._closed:
            return

        self._count += 1
        logger.info(
            "borrower silent", extra={"silence_count": self._count, "cap": self._max_silences}
        )
        try:
            await self._on_silence(self._count)
        except Exception:
            logger.exception("silence handler failed")
