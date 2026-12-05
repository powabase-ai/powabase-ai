"""Drive a blocking generator on a worker thread so an SSE response can send
keepalive comments while the generator produces nothing.

A model streamed without tools yields its first content chunk only after it
has finished reasoning, which can take minutes. Reading that generator on the
response thread leaves the connection silent for as long, and a proxy with an
idle timeout (60 s is a common default) closes it mid-body. With the generator
on a worker, the response thread waits on a queue instead and can write an SSE
comment frame whenever the wait runs past ``KEEPALIVE_INTERVAL_SECONDS``.
"""

from __future__ import annotations

import contextvars
import queue
import threading
from collections.abc import Generator
from typing import Any

# Well under the common 60 s proxy idle timeout.
KEEPALIVE_INTERVAL_SECONDS = 15.0

# Yielded by ``GeneratorPump.items`` when the wrapped generator has produced
# nothing for the idle interval.
KEEPALIVE = object()

_ITEM, _RETURN, _RAISE = "item", "return", "raise"


class GeneratorPump:
    """Run ``gen`` to completion on a daemon thread, in a copy of the
    creator's context, and hand its items over through a queue.

    The worker keeps running when nobody is reading, so a caller that stops
    early (a client disconnect) can pass the rest of the stream to another
    consumer with a fresh ``items()`` call: items are delivered once each, in
    order, to whichever consumer reads next.
    """

    def __init__(self, gen: Generator[Any, None, Any]):
        self._queue: queue.Queue = queue.Queue()
        self._ended = False
        ctx = contextvars.copy_context()
        threading.Thread(
            target=ctx.run, args=(self._drive, gen), name="stream-pump", daemon=True
        ).start()

    def _drive(self, gen: Generator[Any, None, Any]) -> None:
        try:
            while True:
                self._queue.put((_ITEM, next(gen)))
        except StopIteration as stop:
            self._queue.put((_RETURN, stop.value))
        except BaseException as exc:  # noqa: BLE001 — re-raised in the consumer
            self._queue.put((_RAISE, exc))

    def items(self, idle_seconds: float | None = None) -> Generator[Any, None, Any]:
        """Yield the wrapped generator's items and return its return value
        (or raise its exception), like iterating it directly.

        With ``idle_seconds``, also yield ``KEEPALIVE`` each time that long
        passes without an item. Once the end has been delivered, a new call
        behaves like an exhausted generator: it returns ``None`` at once.
        """
        while not self._ended:
            try:
                kind, value = self._queue.get(timeout=idle_seconds)
            except queue.Empty:
                yield KEEPALIVE
                continue
            if kind == _ITEM:
                yield value
                continue
            self._ended = True
            if kind == _RAISE:
                raise value
            return value
        return None
