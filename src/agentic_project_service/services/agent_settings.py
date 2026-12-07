"""Keys of an agent's ``settings`` that the service checks and hands to agentic.

An agent's ``settings`` is a free-form JSON object; most keys are read where
they are used and are not checked when stored. The ones here have a fixed
type that agentic enforces, so a wrong value is refused when the agent is
created or updated instead of failing every run.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import litellm
from agentic.llm.routing import supports_parallel_tool_calls

# Whether the model may call several tools in one step. Passed to
# ``agentic.Agent(parallel_tool_calls=...)``, which sends it to the provider on
# every step that offers tools the model may call. Unset (or null), nothing is
# sent and the provider's default applies (parallel calls allowed).
#
# Only for a model that takes it (``supports_parallel_tool_calls``): litellm
# refuses the parameter for the OpenAI o-series, Ollama and Cohere before
# sending anything. agentic then leaves it out and logs a warning; the service
# refuses the setting when it is saved, so the user hears it there. litellm
# accepts it for Gemini and Bedrock and drops it, so there it has no effect.
PARALLEL_TOOL_CALLS = "parallel_tool_calls"


def agent_model_error(data: dict) -> str | None:
    """Why the ``model`` in a create or update body cannot be stored, or None
    when it can: it must be a string, or null or absent for the default."""
    model = data.get("model")
    if model is not None and not isinstance(model, str):
        return "model must be a string"
    return None


def agent_settings_error(settings: Any, model: str | None = None) -> str | None:
    """Why ``settings`` cannot be stored for an agent on ``model``, or None
    when it can. Without a ``model`` only the types are checked."""
    if not isinstance(settings, dict):
        return None
    value = settings.get(PARALLEL_TOOL_CALLS)
    if value is not None and not isinstance(value, bool):
        return f"settings.{PARALLEL_TOOL_CALLS} must be true, false or null"
    if model is not None:
        return parallel_tool_calls_model_error(settings, model)
    return None


def parallel_tool_calls_model_error(settings: Any, model: str) -> str | None:
    """Why ``model`` cannot run with the ``parallel_tool_calls`` in
    ``settings``, or None when it can (or the setting is unset)."""
    value = settings.get(PARALLEL_TOOL_CALLS) if isinstance(settings, dict) else None
    if not isinstance(value, bool) or supports_parallel_tool_calls(model):
        return None
    if not _model_is_known(model):
        return (
            f"settings.{PARALLEL_TOOL_CALLS} cannot be checked for the model {model}: "
            "the model is unknown. Set it to null, or choose another model."
        )
    return (
        f"settings.{PARALLEL_TOOL_CALLS} is not supported by the model {model}: "
        "its provider refuses the parameter. Set it to null, or choose another model."
    )


def _model_is_known(model: Any) -> bool:
    """Whether litellm can tell which provider ``model`` belongs to."""
    if not isinstance(model, str):
        return False
    try:
        with _quiet_litellm():
            litellm.get_llm_provider(model)
    except Exception:
        return False
    return True


_quiet_lock = threading.Lock()
_quiet_depth = 0
_quiet_previous = False


@contextmanager
def _quiet_litellm() -> Iterator[None]:
    """litellm prints a "Provider List" banner to stdout for every model it
    cannot resolve; here that is an answer, not an error. As agentic does it:
    the flag is process-global, so overlapping uses on other threads are
    counted, the first in sets it and the last out restores it."""
    global _quiet_depth, _quiet_previous
    with _quiet_lock:
        if _quiet_depth == 0:
            _quiet_previous = litellm.suppress_debug_info
            litellm.suppress_debug_info = True
        _quiet_depth += 1
    try:
        yield
    finally:
        with _quiet_lock:
            _quiet_depth -= 1
            if _quiet_depth == 0:
                litellm.suppress_debug_info = _quiet_previous


def agent_parallel_tool_calls_kwargs(settings: Any) -> dict[str, bool]:
    """The ``parallel_tool_calls`` argument for ``agentic.Agent``: present only
    when the agent sets it, so an agent without the setting is built exactly
    as before."""
    value = settings.get(PARALLEL_TOOL_CALLS) if isinstance(settings, dict) else None
    return {PARALLEL_TOOL_CALLS: value} if isinstance(value, bool) else {}
