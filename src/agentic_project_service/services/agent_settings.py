"""Keys of an agent's ``settings`` that the service checks and hands to agentic.

An agent's ``settings`` is a free-form JSON object; most keys are read where
they are used and are not checked when stored. The ones here have a fixed
type that agentic enforces, so a wrong value is refused when the agent is
created or updated instead of failing every run.
"""

from __future__ import annotations

from typing import Any

# Whether the model may call several tools in one step. Passed to
# ``agentic.Agent(parallel_tool_calls=...)``, which sends it to the provider on
# every step that offers tools the model may call. Unset (or null), nothing is
# sent and the provider's default applies (parallel calls allowed).
PARALLEL_TOOL_CALLS = "parallel_tool_calls"


def agent_settings_error(settings: Any) -> str | None:
    """Why ``settings`` cannot be stored, or None when it can."""
    if not isinstance(settings, dict):
        return None
    value = settings.get(PARALLEL_TOOL_CALLS)
    if value is not None and not isinstance(value, bool):
        return f"settings.{PARALLEL_TOOL_CALLS} must be true, false or null"
    return None


def agent_parallel_tool_calls_kwargs(settings: Any) -> dict[str, bool]:
    """The ``parallel_tool_calls`` argument for ``agentic.Agent``: present only
    when the agent sets it, so an agent without the setting is built exactly
    as before."""
    value = settings.get(PARALLEL_TOOL_CALLS) if isinstance(settings, dict) else None
    return {PARALLEL_TOOL_CALLS: value} if isinstance(value, bool) else {}
