"""Provider keys a caller supplies for one agent or orchestration run.

A run request may carry ``provider_keys``: a JSON object of provider name to
API key, e.g. ``{"openai": "sk-..."}``. Every model call of that run to a named
provider is then made with the caller's key instead of the project's key or
the platform's key: the agent's (and every sub-agent's and the supervisor's)
chat completions, their fallback model and compaction calls, and, at query
time, query enrichment, query embeddings, reranking and tree search. A
provider the map does not name keeps the project's key as before.

There is no fallback for a named provider. A rejected or exhausted caller key
fails the call (and so usually the run) with the provider's error; the
project's key for that provider is never tried.

The keys are write-only and memory-only. They are taken out of the request
body as soon as they are read, held in an ``agentic.llm.ProviderKeys``
(no key in its repr, cannot be pickled), never written to a row, a log line,
an event or a response, and redacted from error texts and tool results. A
run row records only which providers the caller supplied a key for
(``caller_key_providers``), and every charge posted inside the run carries
the same list in its metadata.

The scope is a ContextVar: it follows the run into the threads the routes
start with ``contextvars.copy_context().run``. A thread that may outlive the
request re-enters it with :func:`in_run_key_scope`, so the keys stay
registered for redaction for as long as the run uses them.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from agentic.llm import ProviderKeys, provider_keys_scope
from agentic.llm.provider_keys import current_provider_keys, redact, scoped_key_for_model

from . import billing_port as billing
from .provider_validator import key_format_error

__all__ = [
    "FIELD",
    "RUN_KEY_PROVIDERS",
    "accepts_run_provider_keys",
    "caller_key_providers",
    "in_run_key_scope",
    "redact",
    "refuses_run_provider_keys",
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

# No provider issues keys this short or this long; anything outside is a
# value pasted by mistake, refused before it reaches a provider.
MIN_KEY_LENGTH = 8
MAX_KEY_LENGTH = 1024

# Operator switch (pod env, not a project setting a tenant could change):
# refuse provider keys on a request that reached the edge over plain HTTP, as
# the X-Forwarded-Proto header the proxy in front of the service sets says.
REQUIRE_HTTPS_ENV = "RUN_PROVIDER_KEYS_REQUIRE_HTTPS"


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


def _forwarded_over_http(headers: Any) -> bool:
    proto = (headers.get("X-Forwarded-Proto") or "").split(",")[0].strip().lower()
    return proto == "http"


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
    * ``RUN_PROVIDER_KEYS_REQUIRE_HTTPS`` is on and the request reached the
      proxy over plain HTTP (400);
    * it is not an object of 1 to ``len(RUN_KEY_PROVIDERS)`` known providers,
      each with a string key of plain ASCII without ``"`` or ``\\``, 8 to
      1024 characters (400).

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
        and os.environ.get(REQUIRE_HTTPS_ENV, "").strip().lower() in ("1", "true", "yes", "on")
        and _forwarded_over_http(headers)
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
            # with one would slip past the redaction of stored JSON.
            _refuse(f'provider_keys.{name} must not contain " or \\')
        cleaned[name] = key
    return ProviderKeys(cleaned)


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
    with provider_keys_scope(keys) as scoped, billing.caller_keys_scope(scoped.providers):
        yield scoped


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


def _redact_chunk(chunk):
    if isinstance(chunk, bytes):
        text = chunk.decode("utf-8", errors="surrogateescape")
        cleaned = redact(text)
        return chunk if cleaned is text else cleaned.encode("utf-8", errors="surrogateescape")
    return redact(chunk)


def _iter_in_scope(iterable, keys: ProviderKeys):
    """``iterable``'s items, produced inside the run-key scope and redacted.

    A streamed response's generator runs after the view has returned, so the
    view's scope is closed by then; this one is open for as long as the
    response is being produced, in the thread producing it (the pattern the
    routes already use for the run id). Every chunk is redacted on its way
    out, a last guard for an error text a route formats itself.
    """
    with run_key_scope(keys):
        try:
            for chunk in iterable:
                yield _redact_chunk(chunk)
        finally:
            # Close the inner stream here, inside the scope: on a client
            # disconnect its GeneratorExit handlers hand the run to a
            # background thread, which must still find the keys (and their
            # redaction and billing scope) open.
            close = getattr(iterable, "close", None)
            if close is not None:
                close()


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
            if isinstance(response, Response) and not response.is_streamed:
                # A non-streamed answer is complete here: redact it while the
                # keys are still registered.
                body = response.get_data(as_text=True)
                cleaned = redact(body)
                if cleaned is not body:
                    response.set_data(cleaned)
        if isinstance(response, Response) and response.is_streamed:
            response.response = _iter_in_scope(response.response, keys)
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
