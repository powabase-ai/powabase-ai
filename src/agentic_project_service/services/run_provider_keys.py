"""Provider keys a caller supplies for one agent or orchestration run.

A run request may carry ``provider_keys``: a JSON object of provider name to
API key, e.g. ``{"openai": "sk-..."}``. Every model call of that run to a named
provider is then made with the caller's key instead of the project's key or
the platform's key: the agent's (and every sub-agent's and the supervisor's)
chat completions, their fallback model and compaction calls, and, at query
time, query enrichment, query embeddings, reranking and tree search. A
provider the map does not name keeps the key it has today. ``google`` covers
Gemini (``gemini/...``) models; a Vertex AI model is refused in a run that
names ``google`` (Vertex authenticates with cloud credentials, not a key).

There is no fallback for a named provider. A key the provider rejects fails
the run: on the model call itself, and on retrieval too (reranking, query
enrichment, tree search, knowledge-base search), which otherwise degrade
quietly. The project's key for that provider is never tried, and an agent on a
named provider does not move to a fallback model of a provider the map does
not name.

The keys are write-only and memory-only. They are taken out of the request
body as soon as they are read, held in an ``agentic.llm.ProviderKeys``
(immutable, no key in its repr, cannot be pickled), never written to a row, a
log line, an event or a response, and redacted (this run's keys only, in JSON
values, never in serialized text) from errors, events, tool results and
responses. A run row records only which providers the caller supplied a key
for (``caller_key_providers``), and every charge posted inside the run through
the billing port carries the same list in its metadata.

The scope is a ContextVar: it follows the run into the threads the routes
start with ``contextvars.copy_context().run``. A thread that may outlive the
request re-enters it with :func:`in_run_key_scope`; a streamed response is
produced with the scope opened around each step and closed between steps, so
a server thread never keeps the keys past a step of the run.
"""

from __future__ import annotations

import functools
import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from agentic.llm import ProviderKeys, provider_keys_scope
from agentic.llm.provider_keys import (
    current_provider_keys,
    is_caller_key_rejection,
    redact,
    scoped_key_for_model,
)

from . import billing_port as billing
from .provider_validator import key_format_error

__all__ = [
    "FIELD",
    "RUN_KEY_PROVIDERS",
    "accepts_run_provider_keys",
    "caller_key_providers",
    "caller_key_rejected",
    "in_run_key_scope",
    "redact",
    "refuses_run_provider_keys",
    "reraise_caller_key_rejection",
    "run_key_scope",
    "scoped_key_for_model",
    "take_run_provider_keys",
]

FIELD = "provider_keys"

# The providers a project can store a key for (routes/ai_provider_keys.py's
# ALLOWED_PROVIDERS; a test keeps this a superset of it), plus the two whose
# rerank and embedding models knowledge bases use and the platform otherwise
# pays for with its env keys (COHERE_API_KEY, VOYAGE_API_KEY).
RUN_KEY_PROVIDERS = frozenset(
    {"openai", "anthropic", "google", "openrouter", "berget", "lyceum", "cohere", "voyage"}
)

# No provider issues keys shorter than this or without both letters and
# digits; anything else is a value pasted by mistake, and a short one would
# also make redaction replace ordinary text.
MIN_KEY_LENGTH = 20
MAX_KEY_LENGTH = 1024

# Operator switch (pod env, not a project setting a tenant could change). On
# (1, true, yes or on, any case), provider keys are accepted only on a request
# the proxy in front of the service marks X-Forwarded-Proto: https; a request
# without the header, or with any other value, is refused.
REQUIRE_HTTPS_ENV = "RUN_PROVIDER_KEYS_REQUIRE_HTTPS"
_SWITCH_ON = ("1", "true", "yes", "on")


class RunKeyRequestError(Exception):
    """Why a run request's ``provider_keys`` is refused, with the HTTP status
    to answer. The message never quotes a key or a provider name the caller
    sent (a key pasted where the name goes would be echoed)."""

    def __init__(self, status: int, message: str, code: str):
        self.status = status
        self.code = code
        super().__init__(message)

    def response_body(self) -> dict[str, str]:
        return {"error": str(self), "code": self.code}


def _refuse(message: str, status: int = 400, code: str = "invalid_provider_keys"):
    raise RunKeyRequestError(status, message, code)


def _forwarded_over_https(headers: Any) -> bool:
    proto = (headers.get("X-Forwarded-Proto") or "").split(",")[0].strip().lower()
    return proto == "https"


def take_run_provider_keys(
    data: dict, *, is_service_role: bool, headers: Any = None
) -> ProviderKeys | None:
    """Remove ``provider_keys`` from the parsed request body ``data`` and
    return it as a :class:`ProviderKeys`, or None when the body has none.

    Raises :class:`RunKeyRequestError` (nothing about the keys is logged) when:

    * an end user's token sends it (403): keys come from the project's own
      backend, which calls with the service role key;
    * the billing adapter of this deployment cannot meter a run on a caller's
      key (501), so such a run would be charged as if the platform paid;
    * ``RUN_PROVIDER_KEYS_REQUIRE_HTTPS`` is on and the request is not marked
      ``X-Forwarded-Proto: https`` (400);
    * it is not an object of 1 to ``len(RUN_KEY_PROVIDERS)`` known providers
      (case-insensitive, each once), each with a string key of printable ASCII
      without whitespace, ``"`` or ``\\``, 20 to 1024 characters, holding
      letters and digits; surrounding whitespace is stripped (400).

    The checks run in that order, so a 403 or 501 says nothing about the keys.

    ``null`` and ``{}`` count as absent.
    """
    if not isinstance(data, dict) or FIELD not in data:
        return None
    raw = data.pop(FIELD)
    if raw is None or raw == {}:
        return None
    if not is_service_role:
        _refuse(
            "provider_keys may only be set with the project's service role key",
            status=403,
            code="provider_keys_forbidden",
        )
    if not billing.supports_caller_keys():
        _refuse(
            "provider_keys is not supported by this deployment",
            status=501,
            code="provider_keys_unsupported",
        )
    if (
        headers is not None
        and os.environ.get(REQUIRE_HTTPS_ENV, "").strip().lower() in _SWITCH_ON
        and not _forwarded_over_https(headers)
    ):
        _refuse("provider_keys may only be sent over HTTPS", code="provider_keys_require_https")
    if not isinstance(raw, dict):
        _refuse("provider_keys must be an object of provider name to API key")
    if len(raw) > len(RUN_KEY_PROVIDERS):
        _refuse(f"provider_keys may name at most {len(RUN_KEY_PROVIDERS)} providers")
    known = ", ".join(sorted(RUN_KEY_PROVIDERS))
    cleaned: dict[str, str] = {}
    for provider, key in raw.items():
        name = provider.strip().lower() if isinstance(provider, str) else None
        if name not in RUN_KEY_PROVIDERS:
            _refuse(f"provider_keys names a provider that is not one of: {known}")
        if name in cleaned:
            _refuse("provider_keys names a provider twice")
        if not isinstance(key, str):
            _refuse(f"provider_keys.{name} must be a string")
        key = key.strip()
        if not MIN_KEY_LENGTH <= len(key) <= MAX_KEY_LENGTH:
            _refuse(
                f"provider_keys.{name} must be {MIN_KEY_LENGTH} to {MAX_KEY_LENGTH} characters long"
            )
        format_error = key_format_error(key)
        if format_error:
            _refuse(f"provider_keys.{name}: {format_error}")
        if '"' in key or "\\" in key:
            # No provider's keys hold them, and JSON escapes them, so a key
            # with one would slip past the redaction of serialized text.
            _refuse(f'provider_keys.{name} must not contain " or \\')
        if not any(c.isalpha() for c in key) or not any(c.isdigit() for c in key):
            _refuse(f"provider_keys.{name} must hold letters and digits")
        cleaned[name] = key
    try:
        return ProviderKeys(cleaned)
    except ValueError as exc:  # agentic's own checks; its messages quote no key
        _refuse(f"provider_keys: {exc}")


def caller_key_providers() -> list[str] | None:
    """The providers the open run-key scope has a caller's key for, sorted, or
    None outside such a scope. What run rows and charges record."""
    keys = current_provider_keys()
    if not keys:
        return None
    return sorted(keys.providers)


@contextmanager
def run_key_scope(keys: ProviderKeys | None) -> Iterator[ProviderKeys | None]:
    """Use the caller's ``keys`` for the model calls inside this block, and tell
    the billing adapter which providers are on the caller's keys. None opens
    nothing."""
    if not keys:
        yield None
        return
    with (
        provider_keys_scope(keys, refuse_uncovered_fallback=True) as scoped,
        billing.caller_keys_scope(scoped.providers),
    ):
        yield scoped


def caller_key_rejected(exc: BaseException | None) -> bool:
    """Whether ``exc`` is the rejection of a call made on the run's caller's
    key: a provider the caller named refused it (401 / 403), had no usable key,
    or the call was refused by the scope (a Vertex model under ``google``).
    Such a run fails instead of degrading (retrieval without reranking, without
    enrichment, without documents). Anything else, a rejected project or
    platform key for a provider the caller did not name included, keeps its
    usual handling."""
    return is_caller_key_rejection(exc)


def reraise_caller_key_rejection(exc: BaseException) -> None:
    """Raise ``exc`` again when :func:`caller_key_rejected` says so. Call it
    first in an ``except`` that would otherwise degrade."""
    if caller_key_rejected(exc):
        raise exc


def in_run_key_scope(fn: Callable[..., Any]) -> Callable[..., Any]:
    """``fn``, run inside the run-key scope open where this is called.

    For a thread target that may outlive the request (a run finishing after
    the client disconnected): the thread's copied context already carries the
    keys, and re-entering the scope keeps them registered for redaction until
    ``fn`` returns. Without an open scope ``fn`` is returned as is.
    """
    keys = current_provider_keys()
    if not keys:
        return fn

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with run_key_scope(keys):
            return fn(*args, **kwargs)

    return wrapper


def _redact_sse_line(line: str, keys: ProviderKeys) -> str:
    """One line of an SSE chunk: a ``data:`` line's JSON is redacted value by
    value and serialized again; any other line is left as written (the routes
    write only comments and JSON data lines)."""
    if not line.startswith("data: "):
        return line
    payload = line[len("data: ") :]
    try:
        value = json.loads(payload)
    except ValueError:
        return f"data: {redact(payload, keys)}"
    cleaned = redact(value, keys)
    if cleaned is value:
        return line
    return f"data: {json.dumps(cleaned)}"


def _redact_chunk(chunk, keys: ProviderKeys):
    """A streamed chunk with this run's keys redacted. A key split across two
    chunks is not caught; only the model could write the key, and it never
    sees it."""
    is_bytes = isinstance(chunk, bytes)
    text = chunk.decode("utf-8", errors="surrogateescape") if is_bytes else chunk
    if not isinstance(text, str):
        return chunk
    lines = text.split("\n")
    cleaned_lines = [_redact_sse_line(line, keys) for line in lines]
    if all(a is b for a, b in zip(cleaned_lines, lines, strict=True)):
        return chunk
    cleaned = "\n".join(cleaned_lines)
    return cleaned.encode("utf-8", errors="surrogateescape") if is_bytes else cleaned


def _stream_in_scope(iterable, keys: ProviderKeys):
    """``iterable`` (a streamed response body), produced step by step inside the
    run-key scope, and redacted chunk by chunk.

    The body's generator runs after the view has returned, so the view's scope
    is closed by then. The scope is opened for each step and closed again
    before the chunk is handed to the server, and the body is closed inside it
    too (on a client disconnect its GeneratorExit handlers hand the run to a
    background thread, which must find the scope open). So the server thread's
    context holds the keys only while a step of this run runs, never between
    steps or after the response: a thread reused for the next request starts
    without them.

    Not ``iterate_within``'s context of its own: Flask's ``stream_with_context``
    pushes the request context in the view's context when the body is
    created, so the body's last step, which pops it, must run in that context.
    Threads a step starts copy the scope; one that outlives the step opens it
    again itself (``in_run_key_scope``), or its calls to the caller's providers
    are refused rather than made on another key.
    """
    it = iter(iterable)
    try:
        while True:
            with run_key_scope(keys):
                try:
                    chunk = next(it)
                except StopIteration:
                    return
            yield _redact_chunk(chunk, keys)
    finally:
        close = getattr(iterable, "close", None)
        if close is not None:
            with run_key_scope(keys):
                close()


def _redact_response(response, keys: ProviderKeys) -> None:
    """Redact a complete (not streamed) response body: a JSON body value by
    value, then serialized again; any other body as text."""
    body = response.get_data(as_text=True)
    if response.is_json:
        try:
            value = json.loads(body)
        except ValueError:
            value = None
        else:
            cleaned = redact(value, keys)
            if cleaned is not value:
                response.set_data(json.dumps(cleaned))
            return
    cleaned_text = redact(body, keys)
    if cleaned_text is not body:
        response.set_data(cleaned_text)


def accepts_run_provider_keys(view: Callable[..., Any]) -> Callable[..., Any]:
    """Route decorator: the view's run uses the caller's ``provider_keys``.

    Place it below the auth and admission decorators. It takes the field out
    of the request's parsed JSON body (``request.get_json()`` hands the view
    the same dict, without the field), answers the request itself when the
    field is refused (:func:`take_run_provider_keys`), and runs the view, and
    the body of a streamed response it returns, inside :func:`run_key_scope`.
    """
    from flask import Response, jsonify, request

    from ..auth import is_service_role_request

    @functools.wraps(view)
    def decorated(*args, **kwargs):
        data = request.get_json(silent=True)
        try:
            keys = take_run_provider_keys(
                data if isinstance(data, dict) else {},
                is_service_role=is_service_role_request(),
                headers=request.headers,
            )
        except RunKeyRequestError as exc:
            return jsonify(exc.response_body()), exc.status
        if keys is None:
            return view(*args, **kwargs)
        with run_key_scope(keys):
            rv = view(*args, **kwargs)
        response = rv[0] if isinstance(rv, tuple) else rv
        if isinstance(response, Response):
            if response.is_streamed:
                response.response = _stream_in_scope(response.response, keys)
            else:
                _redact_response(response, keys)
        return rv

    return decorated


def refuses_run_provider_keys(view: Callable[..., Any]) -> Callable[..., Any]:
    """Route decorator for a run route that does not take ``provider_keys``
    (yet): a body that sends it is refused (400) rather than run silently on
    the project's keys."""
    from flask import jsonify, request

    @functools.wraps(view)
    def decorated(*args, **kwargs):
        data = request.get_json(silent=True)
        if isinstance(data, dict) and data.get(FIELD) not in (None, {}):
            data.pop(FIELD, None)
            return jsonify(
                {
                    "error": "provider_keys is not supported on this route; "
                    "agent and orchestration runs accept it",
                    "code": "provider_keys_not_supported_here",
                }
            ), 400
        return view(*args, **kwargs)

    return decorated
