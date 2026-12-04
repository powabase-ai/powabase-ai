"""GeneratorPump: drive a blocking generator on a worker thread so an SSE
response can send keepalive comments while the generator produces nothing.

A reasoning model streamed without tools yields its first content chunk only
after it finishes thinking, which can take minutes. Reading it on the response
thread left the connection silent for that long, and proxies with a 60 s idle
timeout closed it mid-body.
"""

from __future__ import annotations

import contextvars
import threading

import pytest

from agentic_project_service.services.stream_pump import KEEPALIVE, GeneratorPump


def _drain(it):
    items = []
    try:
        while True:
            items.append(next(it))
    except StopIteration as stop:
        return items, stop.value


def test_items_arrive_in_order_and_the_return_value_comes_through():
    def gen():
        yield "a"
        yield "b"
        return "done"

    items, value = _drain(GeneratorPump(gen()).items())
    assert items == ["a", "b"]
    assert value == "done"


def test_the_generators_exception_is_raised_in_the_consumer():
    def gen():
        yield "a"
        raise ValueError("provider failed")

    it = GeneratorPump(gen()).items()
    assert next(it) == "a"
    with pytest.raises(ValueError, match="provider failed"):
        next(it)


def test_a_silent_generator_produces_keepalives_until_its_first_item():
    release = threading.Event()

    def gen():
        release.wait(timeout=5)
        yield "first"
        return "out"

    it = GeneratorPump(gen()).items(idle_seconds=0.02)
    assert next(it) is KEEPALIVE
    assert next(it) is KEEPALIVE
    release.set()
    rest, value = _drain(it)
    assert [x for x in rest if x is not KEEPALIVE] == ["first"]
    assert value == "out"


def test_no_keepalive_without_an_idle_interval():
    release = threading.Event()

    def gen():
        release.wait(timeout=5)
        yield "x"

    pump = GeneratorPump(gen())
    threading.Timer(0.1, release.set).start()
    items, _ = _drain(pump.items())
    assert items == ["x"]


def test_a_second_consumer_continues_where_the_first_stopped():
    # The SSE response hands the rest of the stream to a background finisher
    # when the client disconnects: nothing may be lost or repeated.
    def gen():
        yield 1
        yield 2
        yield 3
        return "end"

    pump = GeneratorPump(gen())
    first = pump.items()
    assert next(first) == 1
    first.close()
    items, value = _drain(pump.items())
    assert items == [2, 3]
    assert value == "end"


def test_after_the_end_a_new_consumer_sees_an_exhausted_generator():
    def gen():
        yield 1
        return "end"

    pump = GeneratorPump(gen())
    _drain(pump.items())
    assert _drain(pump.items()) == ([], None)


def test_the_generator_runs_in_the_creators_context():
    var: contextvars.ContextVar[str] = contextvars.ContextVar("var", default="unset")
    token = var.set("caller")
    try:

        def gen():
            yield var.get()

        pump = GeneratorPump(gen())
    finally:
        var.reset(token)
    items, _ = _drain(pump.items())
    assert items == ["caller"]
