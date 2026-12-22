"""Orchestration execution service."""

import json
import logging
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import text

from agentic import Agent
from agentic.orchestration.orchestration import Orchestration

from ..db import AI_SCHEMA, db
from ..models.tenant import (
    Agent as AgentModel,
    OrchestrationEntityModel,
    OrchestrationModel,
    OrchestrationRunModel,
    OrchestrationSessionModel,
    Tool,
)
from ..services.agent_settings import agent_parallel_tool_calls_kwargs
from ..services.citation_registry import emitting_as
from ..services.citations import build_citation_instruction
from ..services.hook_loader import load_hooks_for_agent, load_tool_rules_for_agent
from ..services.ai_provider_keys_resolver import (
    get_user_provider_keys_with_dropped,
    resolve_api_key_or_raise_for_drop_using,
)
from ..services.run_provider_keys import caller_key_providers, redact
from ..services.session import SessionNotAccessible, same_uuid
from ..services.settings_registry import get_setting
from ..services.tool_caller import ToolCaller
from ..services.tool_registry import build_custom_tool, load_all_tools_for_agent

logger = logging.getLogger(__name__)

# Appended to the supervisor's instructions in a run that collects citations.
# Its sub-agents' answers carry run-wide keys, so a marker the supervisor
# keeps names the same unit in its own answer. Only the supervisor strategy
# reads it: the sequential strategy needs none (its answer is the last
# agent's own), and the parallel strategy's merging agent has a fixed prompt
# the engine does not let a host extend, so it is not told to keep markers.
SUPERVISOR_CITATION_INSTRUCTION = (
    "The specialists' answers may carry citation markers such as [3]. When your "
    "answer uses a statement that carries a marker, keep the marker next to it, "
    "exactly as written. Do not renumber markers and do not add markers of your own."
)


def supervisor_tool_name_error(name: str, taken: set[str]) -> str | None:
    """Why a tool named ``name`` cannot be one of a supervisor's own tools
    next to those named in ``taken``, or None.

    The engine keeps the supervisor's tools in one map by name, its
    delegations (``delegate_to_<agent>``) included, and adds tool entities
    last: a tool named like a delegation would silently replace it, and of
    two tools with one name only the last would remain.
    """
    if name.startswith("delegate_to_"):
        return "a supervisor tool's name must not start with 'delegate_to_'"
    if name in taken:
        return f"this orchestration already has a tool named {name!r}"
    return None


def _runtime_kbs_for_agent(configs: list[dict] | None, agent_id: str) -> list[dict] | None:
    """The runtime KB entries a sub-agent gets: those naming no agent, plus
    those whose ``agent_ids`` include it. ``agent_ids`` is routing only and
    never reaches the tool builder.

    A knowledge base may appear in several entries (each scoped to other
    agents); the route's validation guarantees no agent matches two of them,
    so each agent gets at most one entry per knowledge base, which the tool
    builder's per-id config map relies on."""
    if configs is None:
        return None
    scoped = [
        {k: v for k, v in c.items() if k != "agent_ids"}
        for c in configs
        if not c.get("agent_ids") or agent_id in c["agent_ids"]
    ]
    return scoped or None


def _delegate_config(entity_config: dict | None, agent_settings: dict) -> dict:
    """The entity config an agent runs with in the orchestration: the agent's
    own ``max_steps`` unless the entity sets one for this orchestration.

    An agent with no ``max_steps`` of its own keeps the engine's limit for a
    delegated run (10), which is lower than the 25 it gets when run alone
    (routes/agents.py). Raising it here would change every existing
    orchestration, so it is left as it was; set ``max_steps`` on the agent or
    on the entity to change it."""
    config = dict(entity_config or {})
    max_steps = agent_settings.get("max_steps")
    if (
        "max_steps" not in config
        and isinstance(max_steps, int)
        and not isinstance(max_steps, bool)
    ):
        config["max_steps"] = max_steps
    return config


def _delegate_run_options(agent_settings: dict, agent_id: str) -> dict:
    """What the agent runs with alone (routes/agents.py) and must keep when an
    orchestration runs it: its fallback model, its timeout, the input rules of
    its tools and its hooks.

    The rules and hooks are the agent's guardrails; without them a tool call
    the agent refuses alone would go through here. ``approval`` hooks are the
    exception: an orchestration has no approve endpoint, so they are left out
    (as they are for the orchestration's own hooks) and the tool runs without
    the approval, as it did before hooks were passed at all.
    """
    options = {
        key: agent_settings[key]
        for key in ("fallback_model", "timeout_seconds")
        if agent_settings.get(key) is not None
    }
    tool_rules = load_tool_rules_for_agent(agent_id)
    if tool_rules:
        options["tool_rules"] = tool_rules
    hooks = load_hooks_for_agent(agent_id, approval=False)
    if hooks:
        options["hooks"] = hooks
    return options


def build_orchestration(
    orch_id: str,
    runtime_kb_configs: list[dict] | None = None,
    *,
    caller: ToolCaller,
    citations_enabled: bool = False,
) -> tuple[OrchestrationModel, Orchestration]:
    """Build a core Orchestration object from DB models.

    ``caller`` is who the run acts for; sub-agents' data tools act as it.
    Required, so a new call site cannot leave the tools acting for nobody.

    A ``tool`` entity is a tool the supervisor calls itself. One whose tool
    no longer exists, is named ``delegate_to_*`` or shares its name with an
    earlier tool entity is skipped with a warning (see
    ``supervisor_tool_name_error``). Its ``role_description``, if any, is
    added to the description the supervisor's model reads; its ``config`` is
    not used.

    ``citations_enabled``: each sub-agent is told to cite what it uses, as an
    agent run with citations is, and the supervisor to keep their markers
    (the parallel strategy's merging agent cannot be told; see
    ``SUPERVISOR_CITATION_INSTRUCTION``). Each sub-agent's tools then also
    name that agent on the citation units they register.

    Returns (orm_model, core_orchestration).
    """
    orch_row = db.session.get(OrchestrationModel, orch_id)
    if not orch_row:
        raise ValueError(f"Orchestration {orch_id} not found")

    entities = (
        OrchestrationEntityModel.query.filter_by(orchestration_id=orch_id)
        .order_by(OrchestrationEntityModel.position)
        .all()
    )

    raw_settings = orch_row.settings or {}

    # Frontend stores orchestrator_config nested inside settings;
    # fall back to the top-level column for API-written data.
    orchestrator_config = (
        raw_settings.get("orchestrator_config") or orch_row.orchestrator_config or {}
    )

    # Pass settings without the nested orchestrator_config to avoid duplication,
    # but use a copy to avoid mutating the ORM object (which could be flushed).
    settings = {k: v for k, v in raw_settings.items() if k != "orchestrator_config"}

    # Resolve provider keys ONCE for the orchestrator + every sub-agent.
    # Fixes issue #246's adjacent bug: the previous _resolve_api_key_for_model
    # read provider keys from x-provider-key-* HTTP headers that nothing
    # upstream sets anymore. For Anthropic / Google / OpenRouter (no env-var
    # fallback on per-project pods) every orchestration run silently passed
    # api_key=None to litellm. The canonical DB-based resolver in
    # services.ai_provider_keys_resolver is what routes/agents.py uses.
    provider_keys, dropped = get_user_provider_keys_with_dropped()

    orchestrator_config = dict(orchestrator_config)
    orchestrator_model = orchestrator_config.get("model") or settings.get("model")
    if orchestrator_model and not orchestrator_config.get("api_key"):
        # Raises ProviderKeyDecryptDropped if the orchestrator's provider was
        # just self-healed for an undecryptable row — caller's SSE generator
        # surfaces it as a clear "please re-add" error event.
        resolved_key = resolve_api_key_or_raise_for_drop_using(
            orchestrator_model, provider_keys, dropped
        )
        if resolved_key:
            orchestrator_config["api_key"] = resolved_key
    if citations_enabled:
        additional = orchestrator_config.get("additional_instructions") or ""
        orchestrator_config["additional_instructions"] = (
            f"{additional}\n\n{SUPERVISOR_CITATION_INSTRUCTION}".strip()
        )

    orchestration = Orchestration(
        name=orch_row.name,
        description=orch_row.description or "",
        strategy=orch_row.strategy,
        orchestrator_config=orchestrator_config,
        settings=settings,
    )

    tool_names: set[str] = set()
    for entity in entities:
        if entity.entity_type == "agent":
            agent_row = db.session.get(AgentModel, entity.entity_ref_id)
            if not agent_row:
                logger.warning(
                    "Agent %s not found for entity %s",
                    entity.entity_ref_id,
                    entity.id,
                )
                continue
            system_prompt = agent_row.system_prompt or ""
            if citations_enabled:
                system_prompt = f"{system_prompt}\n\n{build_citation_instruction()}".strip()
            agent_settings = agent_row.settings or {}
            agent = Agent(
                model=agent_row.model,
                system_prompt=system_prompt,
                name=agent_row.name,
                api_key=resolve_api_key_or_raise_for_drop_using(
                    agent_row.model, provider_keys, dropped
                ),
                temperature=agent_settings.get("temperature"),
                max_tokens=agent_settings.get("max_tokens"),
                reasoning_effort=(agent_row.settings or {}).get("reasoning_effort"),
                **agent_parallel_tool_calls_kwargs(agent_row.settings),
            )
            # Load tools for this sub-agent
            agent_tools = load_all_tools_for_agent(
                str(agent_row.id),
                db.session,
                max_tool_output_length=get_setting("MAX_TOOL_OUTPUT_LENGTH"),
                default_max_result_chars=get_setting("DEFAULT_MAX_RESULT_CHARS"),
                runtime_kb_configs=_runtime_kbs_for_agent(runtime_kb_configs, str(agent_row.id)),
                caller=caller,
            )
            if citations_enabled:
                emitting_as(agent_tools, agent_id=str(agent_row.id), agent_name=agent_row.name)

            entity_config = _delegate_config(entity.config, agent_settings)
            orchestration.add_entity(
                entity_type="agent",
                agent=agent,
                role_description=entity.role_description,
                config=entity_config,
                position=entity.position or 0,
                agent_tools=agent_tools,
                run_options=_delegate_run_options(agent_settings, str(agent_row.id)),
                # Pass through the registered agent's UUID so DelegateTool
                # can echo it back via on_run_complete; without this, child
                # agent_runs persist with agent_id NULL, the per-agent
                # dashboard breakdown under-counts, and the
                # idx_agent_runs_agent_created index sits on NULLs.
                agent_id=str(agent_row.id),
            )
        elif entity.entity_type == "tool":
            # A tool the supervisor calls itself, next to its delegations.
            tool_row = db.session.get(Tool, entity.entity_ref_id)
            if not tool_row:
                logger.warning(
                    "Tool %s not found for entity %s",
                    entity.entity_ref_id,
                    entity.id,
                )
                continue
            # Checked here and not only when the entity is added: the tool
            # can be renamed afterwards, and rows can predate the route's
            # check or be inserted directly. The first tool of a name (by
            # position) is kept.
            name_error = supervisor_tool_name_error(tool_row.name, tool_names)
            if name_error:
                logger.warning(
                    "Tool entity %s (tool %s) of orchestration %s is skipped: %s",
                    entity.id,
                    entity.entity_ref_id,
                    orch_id,
                    name_error,
                )
                continue
            tool_names.add(tool_row.name)
            tool = build_custom_tool(
                tool_row,
                max_tool_output_length=get_setting("MAX_TOOL_OUTPUT_LENGTH"),
                default_max_result_chars=get_setting("DEFAULT_MAX_RESULT_CHARS"),
            )
            # The engine shows the supervisor's model only the tool's own
            # description. The entity's role_description says when this
            # supervisor should use the tool, so it is added to it.
            role = (entity.role_description or "").strip()
            if role:
                tool.description = f"{tool.description or ''}\n\n{role}".strip()
            orchestration.add_entity(
                entity_type="tool",
                tool=tool,
                role_description=entity.role_description,
                config=entity.config or {},
                position=entity.position or 0,
            )

    return orch_row, orchestration


def get_or_create_orchestration_session(
    orchestration_id: str,
    session_id: str | None = None,
    user_id: str | None = None,
    *,
    end_user_id: str | None = None,
    metadata: dict | None = None,
) -> tuple[str, str, bool]:
    """Get or create an orchestration session.

    ``end_user_id`` is the end user a run acts for, or None for the service
    role. When set, a named session must already exist and be this user's own
    session of this orchestration, and without a name a new one is created
    owned by this user; anything else raises :class:`SessionNotAccessible`.
    End users never name a new session (see ``session_accessible_to`` in
    services/session.py for why).

    ``metadata`` is stored on a newly created session only.

    Returns (db_session_uuid, session_id, is_new).
    """
    if end_user_id is not None:
        if session_id:
            return _end_user_existing_session(orchestration_id, session_id, end_user_id)
        return _bind_end_user_session(
            orchestration_id, f"orch_sess_{uuid.uuid4().hex[:12]}", end_user_id
        )

    if session_id:
        existing = OrchestrationSessionModel.query.filter_by(session_id=session_id).first()
        if existing:
            return str(existing.id), existing.session_id, False

    new_session_id = session_id or f"orch_sess_{uuid.uuid4().hex[:12]}"
    session = OrchestrationSessionModel(
        session_id=new_session_id,
        orchestration_id=orchestration_id,
        user_id=user_id,
        metadata_=metadata or {},
    )
    db.session.add(session)
    db.session.flush()
    return str(session.id), new_session_id, True


def _end_user_existing_session(
    orchestration_id: str, session_id: str, end_user_id: str
) -> tuple[str, str, bool]:
    """The end user's own existing session of this orchestration, or SessionNotAccessible."""
    existing = db.session.execute(
        text(
            f"""
            SELECT id, orchestration_id, user_id FROM "{AI_SCHEMA}".orchestration_sessions
            WHERE session_id = :session_id
            """
        ),
        {"session_id": session_id},
    ).fetchone()
    if (
        existing is None
        or not same_uuid(existing[2], end_user_id)
        or not same_uuid(existing[1], orchestration_id)
    ):
        raise SessionNotAccessible(session_id)
    return str(existing[0]), session_id, False


def _bind_end_user_session(
    orchestration_id: str, session_id: str, end_user_id: str
) -> tuple[str, str, bool]:
    """Create ``session_id`` for the end user, or return it if it is theirs.

    Atomic for the same reason as the agent sessions' bind in
    services/session.py: the route's ownership check runs before the
    orchestration is built, and another caller can create the id meanwhile.
    ``session_id`` is unique, so of two concurrent creators exactly one
    inserts, and the other is refused unless it is the same user and
    orchestration.
    """
    inserted = db.session.execute(
        text(
            f"""
            INSERT INTO "{AI_SCHEMA}".orchestration_sessions
                (session_id, orchestration_id, user_id)
            VALUES (:session_id, :orchestration_id, :user_id)
            ON CONFLICT (session_id) DO NOTHING
            RETURNING id
            """
        ),
        {
            "session_id": session_id,
            "orchestration_id": orchestration_id,
            "user_id": end_user_id,
        },
    ).fetchone()
    if inserted is not None:
        return str(inserted[0]), session_id, True

    existing = db.session.execute(
        text(
            f"""
            SELECT id, orchestration_id, user_id FROM "{AI_SCHEMA}".orchestration_sessions
            WHERE session_id = :session_id
            """
        ),
        {"session_id": session_id},
    ).fetchone()
    if (
        existing is None
        or not same_uuid(existing[2], end_user_id)
        or not same_uuid(existing[1], orchestration_id)
    ):
        raise SessionNotAccessible(session_id)
    return str(existing[0]), session_id, False


def create_orchestration_run(
    session_uuid: str,
    orchestration_id: str,
    message: str,
    reasoning_requested: bool = False,
) -> tuple[str, str]:
    """Create an orchestration run record.

    Returns (db_run_uuid, run_id).
    """
    run_id = f"orch_run_{uuid.uuid4().hex[:12]}"
    run = OrchestrationRunModel(
        session_id=session_uuid,
        run_id=run_id,
        orchestration_id=orchestration_id,
        status="running",
        input_messages=[{"role": "user", "content": message}],
        started_at=datetime.now(UTC),
        reasoning_requested=reasoning_requested,
        caller_key_providers=caller_key_providers(),
    )
    db.session.add(run)
    db.session.flush()
    return str(run.id), run_id


def update_orchestration_run(
    run_id: str,
    status: str | None = None,
    content: str | None = None,
    events: list[dict] | None = None,
    usage: dict | None = None,
    error: str | None = None,
    model: str | None = None,
) -> None:
    """Update an orchestration run by run_id.

    `usage` is unpacked into typed columns (the `usage` JSONB column was
    dropped in migration 0019). `model` is optional; orchestrations often
    don't have a single model (supervisor + entities mix), in which case
    the caller may omit it and the column stays NULL.
    """
    from .session import _unpack_usage  # local import avoids cycle

    updates = []
    params: dict[str, Any] = {"run_id": run_id}

    if status is not None:
        updates.append("status = :status")
        params["status"] = status
    if content is not None:
        updates.append("content = :content")
        params["content"] = content
    if events is not None:
        updates.append("events = CAST(:events AS jsonb)")
        params["events"] = json.dumps(redact(events))
    if usage is not None:
        tokens = _unpack_usage(usage)
        updates.append("prompt_tokens = :prompt_tokens")
        updates.append("completion_tokens = :completion_tokens")
        updates.append("reasoning_tokens = :reasoning_tokens")
        updates.append("cached_tokens = :cached_tokens")
        updates.append("cache_creation_tokens = :cache_creation_tokens")
        updates.append("total_tokens = :total_tokens")
        params.update(tokens)
    if error is not None:
        updates.append("error = :error")
        params["error"] = redact(error)
    elif status == "completed":
        # A completed run has no error, including one the stale-run cleanup
        # may have written while the run was in fact still going.
        updates.append("error = NULL")
    if model is not None:
        updates.append("model = :model")
        params["model"] = model

    updates.append("completed_at = NOW()")

    if updates:
        set_clause = ", ".join(updates)
        db.session.execute(
            text(
                f'UPDATE "{AI_SCHEMA}".orchestration_runs SET {set_clause} WHERE run_id = :run_id'
            ),
            params,
        )
