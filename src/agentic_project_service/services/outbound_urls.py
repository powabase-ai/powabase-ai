"""Checks for outbound URLs that a tenant, an end user or a model chooses.

The checks themselves live in ``agentic.outbound``:

- ``safe_request`` makes a request to such a URL. It resolves the host once,
  refuses it when any address is not public, connects only to the addresses it
  checked and checks every redirect hop the same way. Use it for every request
  to such a URL.
- ``check_url`` only resolves and checks. It cannot protect a request made
  later (the host can resolve differently by then), so it is for a clear
  error before anything is saved or handed to someone else's client.

Whatever the reason a URL is refused (an internal address, a host that does
not resolve, a malformed URL), the model, the API caller or the end user is
shown the same text, ``REFUSED_URL_MESSAGE`` (``str()`` of every
``SSRFError``). Different texts would tell a project which internal host
names exist. agentic logs the reason once, at WARNING, with the host but never
the path or query; the ``log_label`` this module passes says where.

``AGENTIC_OUTBOUND_ALLOW`` (comma-separated networks, addresses or exact host
names) admits internal targets an operator chooses, e.g. on a self-hosted stack
that calls its own services. It is empty by default.

This module also reads response bodies under a size cap and a total time
limit (``fetch``), for the requests the service makes to such URLs itself.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from email.message import Message
from typing import Any
from urllib.parse import urlsplit

import requests
from agentic.outbound import REFUSED_URL_MESSAGE, SSRFError, check_url, safe_request

__all__ = [
    "REFUSED_URL_MESSAGE",
    "BodyDeadlineExceeded",
    "Fetched",
    "decode_text",
    "fetch",
    "host_of",
    "internal_url_error",
    "read_body",
    "url_is_allowed",
]

_CHUNK_BYTES = 65536


def host_of(url: Any) -> str:
    """The URL's host for a log line ("?" when there is none). Never the path
    or query: they can carry tokens."""
    try:
        return urlsplit(str(url)).hostname or "?"
    except ValueError:
        return "?"


def url_is_allowed(url: str, *, log_label: str | None = None) -> bool:
    """True when ``url`` is http(s) and its host resolves only to allowed
    addresses. A host that does not resolve is refused. agentic logs a
    refusal, with ``log_label``."""
    try:
        check_url(url, log_label=log_label)
    except SSRFError:
        return False
    return True


def internal_url_error(url: Any, field: str) -> str | None:
    """Why ``url`` may not be used as ``field``, or None.

    Refuses a URL that is not http(s), is malformed, has a host that does not
    resolve, or whose host resolves to an address that is not public (unless
    AGENTIC_OUTBOUND_ALLOW admits it). Each refusal gives the same message,
    ``"<field>: <REFUSED_URL_MESSAGE>"``; agentic logs the reason. An absent
    or empty value is left to the caller's own rules.

    Use it where the request is made later or by someone else: when a URL is
    saved (a clear 400; the request is checked again when it is made), or
    before handing a URL to a service that fetches it itself, such as
    Firecrawl. It does not protect a request this process makes: use
    ``safe_request`` for that.
    """
    if url is None or url == "":
        return None
    if not isinstance(url, str):
        return f"{field} must be a string"
    try:
        check_url(url, log_label=field)
    except SSRFError:
        return f"{field}: {REFUSED_URL_MESSAGE}"
    return None


# ---------------------------------------------------------------------------
# Reading response bodies
# ---------------------------------------------------------------------------


class BodyDeadlineExceeded(requests.Timeout):
    """The response body was not read within the total time limit."""


def read_body(
    resp: requests.Response, max_bytes: int, *, deadline_s: float | None = None
) -> tuple[bytes, bool]:
    """Read the body of a response opened with ``stream=True``.

    Returns ``(body, complete)``. At most ``max_bytes`` are read: a larger
    body is cut there and ``complete`` is False. ``deadline_s`` limits the
    time the whole body may take (a request's ``timeout`` only limits each
    wait for the next bytes, so a server sending one byte at a time could
    otherwise hold the request for ever); past it ``BodyDeadlineExceeded`` (a
    ``requests.Timeout``) is raised. Each read returns as soon as some bytes
    arrive, so the limit is overrun by at most one read timeout.
    """
    start = time.monotonic()
    read1 = getattr(resp.raw, "read1", None)
    if callable(read1):
        chunks = iter(lambda: read1(_CHUNK_BYTES, decode_content=True), b"")
    else:
        chunks = resp.iter_content(chunk_size=_CHUNK_BYTES)
    body = bytearray()
    for chunk in chunks:
        body.extend(chunk)
        if len(body) > max_bytes:
            return bytes(body[:max_bytes]), False
        if deadline_s is not None and time.monotonic() - start > deadline_s:
            raise BodyDeadlineExceeded(f"Response body not read within {deadline_s:g} s")
    return bytes(body), True


def decode_text(body: bytes, content_type: str | None) -> str:
    """Decode a body as text: with the charset the ``Content-Type`` names, or
    as UTF-8 when it names none.

    ``requests`` decodes ``text/*`` without a charset as ISO-8859-1, which
    turns UTF-8 pages (the usual case) into wrong text: ``/über`` would
    become ``/Ã¼ber``. Bytes that do not decode are replaced.
    """
    charset = None
    if content_type:
        message = Message()
        message["content-type"] = content_type
        charset = message.get_param("charset")
    if isinstance(charset, str) and charset.strip():
        try:
            return body.decode(charset.strip().strip("'\""), errors="replace")
        except LookupError:
            pass
    return body.decode("utf-8", errors="replace")


@dataclass(frozen=True)
class Fetched:
    """A response read by ``fetch``; the connection is already closed."""

    response: requests.Response
    body: bytes
    complete: bool

    @property
    def status_code(self) -> int:
        return self.response.status_code

    @property
    def content_type(self) -> str | None:
        return self.response.headers.get("content-type")

    @property
    def text(self) -> str:
        return decode_text(self.body, self.content_type)

    def raise_for_status(self) -> None:
        self.response.raise_for_status()


def fetch(
    method: str,
    url: str,
    *,
    max_bytes: int,
    timeout: float,
    deadline_s: float | None = None,
    log_label: str | None = None,
    **kwargs: Any,
) -> Fetched:
    """``safe_request`` with the body read under ``max_bytes`` and
    ``deadline_s`` (see ``read_body``): a larger body is cut, not refused.
    ``timeout`` is passed to the request, ``log_label`` to agentic's refusal
    log line.

    Raises what ``safe_request`` raises (``SSRFError`` for a refused URL or
    redirect) and ``BodyDeadlineExceeded``.
    """
    with safe_request(
        method, url, timeout=timeout, stream=True, log_label=log_label, **kwargs
    ) as resp:
        body, complete = read_body(resp, max_bytes, deadline_s=deadline_s)
    return Fetched(resp, body, complete)
