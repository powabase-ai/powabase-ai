"""Orchestration CRUD, entity management, and execution endpoints."""

import contextvars
import json
import logging
import os
import queue
import threading
import time
import uuid as _uuid

import litellm
from flask import Blueprint, Response, current_app, jsonify, request, stream_with_context
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from agentic.agent.rules import validate_condition
from agentic.agent.hooks import (
    BLOCKING_ONLY_HOOK_TYPES,
    HOOK_EVENTS,
    HOOK_TYPES,
    TOOL_SCOPED_HOOK_EVENTS,
    NON_BLOCKING_HOOK_EVENTS,
)
from agentic.agent.message import Message
from agentic.execution.status import ExecutionStatus

from ..auth import (
    end_user_run_body_error,
    get_current_user_id,
    is_service_role_request,
    require_service_role,
    require_user_auth,
)
from ..db import db, AI_SCHEMA
from ..models.tenant import (
    Agent as AgentModel,
    AgentRun,
    AgentRunStatus,
    Hook,
    OrchestrationEntityModel,
    OrchestrationModel,
    OrchestrationRunModel,
    OrchestrationSessionModel,
    Tool as ToolModel,
)
from ..services import billing_port as billing
from ..services.outbound_urls import internal_url_error
from ..services.ai_provider_keys_resolver import ProviderKeyDecryptDropped, ProviderKeyMissing
from ..services.citation_registry import (
    CitationRegistry,
    citation_registry_var,
    track_tool_call_id,
)
from ..services.citations import parse_citations_from_response, persist_orchestration_citations
from ..services.context_handler import resolve_tool_call_image_refs
from ..services.llm_availability import check_model_available
from ..services.run_gate import admit_run, current_slot
from ..services.run_lifetime import RunLifetime, start_carried_on
from ..services.run_provider_keys import accepts_run_provider_keys, in_run_key_scope
from ..services.run_context import (
    reset_run_id,
    set_run_id,
)
from ..services.session import (
    SessionNotAccessible,
    _load_tool_calls_for_runs,
    fetch_citations_for_runs,
    persist_agent_run,
    session_id_error,
    strip_citation_markers,
)
from ..services.tool_caller import ToolCaller
from ._runtime_kb import validate_runtime_knowledge_bases
from ._session_metadata import parse_session_metadata

logger = logging.getLogger(__name__)

# Pre-op estimate: 1 orchestration_run base fee + headroom for ~50 internal
# ops (delegated agent tool calls, retrievals).
# Pre-op balance gate: minimum free-tier balance (in millicents) required
# to START an orchestration. Caught during v1.5 launch smoke test 2026-05-27
# (post-merge, in feat/v15-key-gate-ux): a 5-agent Opus-4-1 supervisor cost
# ~50,000 mc in practice but the original 51 mc gate let any non-empty
# org start, so balance ran out mid-stream and 6 llm_calls returned
# 402 from billing-service — the LLM call had already executed (post-
# charge metering) so the platform absorbed ~$0.20 of Anthropic spend per
# blocked run with NO ledger debit. This bump catches the obvious "user
# is broke" case at run start. It does NOT eliminate mid-stream
# overrun for larger runs — that requires pre-authorization / reservation
# (architectural, follow-up issue). 20,000 mc ≈ $0.20 covers ~10 average
# Opus-4-1 calls which matches typical multi-agent supervisor cost.
_ORCHESTRATION_RUN_ESTIMATED_COST = 20_000

orchestrations_bp = Blueprint("orchestrations", __name__, url_prefix="/api/orchestrations")


# The keys naming the sub-agent that showed a citation unit; every unit of an
# orchestration run carries them, null when not recorded.
_NO_EMITTER = {"agent_id": None, "agent_name": None, "execution_id": None}


def _final_answer_withheld(events) -> bool:
    """True if agentic withheld the final answer of an agent in the run (it
    held tool-call markup, a tool call the model wrote as text; see
    ``agentic.llm.clean_final_answer``): the streamed buffer holds text from
    before the markup, which must not become the answer. As in
    routes/agents.py."""
    return any(e.get("type") == "final_answer_withheld" for e in events)


def _preresponse_edited(events, *, supervised: bool) -> bool:
    """True if a PreResponse hook modified or blocked the answer for this run.

    A sub-agent's own PreResponse hooks run too. Under the supervisor strategy
    (``supervised``) they edit what the supervisor reads, not the run's
    answer, so only the supervisor's own events count (``depth`` 0, or no
    ``depth`` from an engine that does not stamp its events). The other
    strategies' answer is made of their agents' answers, so every agent's
    hook counts.
    """
    for e in events:
        if (
            e.get("type") == "hook_result"
            and e.get("hook_event") == "PreResponse"
            and (e.get("modified") or e.get("blocked"))
        ):
            depth = e.get("depth")
            if supervised and isinstance(depth, int) and depth > 0:
                continue
            return True
    return False


class _PartialAnswer:
    """What a streamed run falls back to when it ends without an answer.

    A run that fails, or whose supervisor's final step writes nothing, has no
    output content. Storing and sending "" would wipe text the user was
    reading, so the answer falls back to the last partial answer:

    * supervisor strategy: the text the supervisor itself last wrote, i.e.
      the content deltas of its most recent step that wrote any, or the
      partial text agentic preserved (its ``chunk`` event) when that step's
      stream broke. A sub-agent's text is never used. An event is the
      supervisor's own when it carries ``depth`` 0 or, from an engine that
      does not stamp its events, when it arrives outside a
      ``delegation_started`` .. ``delegation_completed`` pair;
    * other strategies have no supervisor, and their agents' deltas can
      interleave: the partial text agentic preserved for the last agent
      whose stream broke (the last ``chunk`` event), on a failed run only.
    """

    def __init__(self):
        # Set by the engine's own ``orchestration_started`` event.
        self._supervised = False
        self._open_delegations = 0
        self._step = ""  # the supervisor's text in the step being streamed
        self._earlier = ""  # its text in the latest earlier step that wrote any

    def feed(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "orchestration_started":
            self._supervised = event.get("strategy") == "supervisor"
            return
        if not self._supervised:
            if kind == "chunk" and event.get("content"):
                self._step = event["content"]
            return
        if kind == "delegation_started":
            self._open_delegations += 1
            return
        if kind == "delegation_completed":
            self._open_delegations = max(0, self._open_delegations - 1)
            return
        depth = event.get("depth")
        if (depth if isinstance(depth, int) else self._open_delegations) > 0:
            return
        if kind == "step_started":
            if self._step.strip():
                self._earlier = self._step
            self._step = ""
        elif kind == "content_delta":
            self._step += event.get("delta") or ""
        elif kind == "chunk" and event.get("content"):
            # agentic's own cleaned copy of the broken step's text.
            self._step = event["content"]

    def text(self, *, failed: bool) -> str:
        if not self._supervised and not failed:
            return ""
        from agentic.llm import clean_final_answer

        return clean_final_answer(self._step if self._step.strip() else self._earlier) or ""


def _load_sub_agent_models(orch_id: str) -> list[str]:
    """Return the model strings for every sub-agent referenced by the orchestration.

    Sub-agents are invoked via INTERNAL Python code (DelegateTool /
    SequentialEngine / ParallelEngine), not via HTTP, so they bypass
    ``run_agent``'s own check_model_available gate. We enumerate them here so
    the orchestration run handler can fail fast at entry when any sub-agent's
    model has neither a project BYOK key nor a platform env key — instead of
    surfacing LiteLLM's generic "Missing API Key" deep in a sub-agent's
    ReAct loop. Mirrors the build_orchestration enumeration in
    services/orchestration.py (entity_type='agent' rows only).
    """
    entities = (
        OrchestrationEntityModel.query.filter_by(orchestration_id=orch_id)
        .order_by(OrchestrationEntityModel.position)
        .all()
    )
    models: list[str] = []
    for entity in entities:
        if entity.entity_type != "agent":
            continue
        agent_row = db.session.get(AgentModel, entity.entity_ref_id)
        if agent_row is None or not agent_row.model:
            continue
        models.append(agent_row.model)
    return models


def _verify_orchestration_session_access(session_id: str):
    """Return None if caller may access session, else a (response, 404) tuple.

    Service-role callers bypass the check. For user-scoped callers, return 404
    (not 403) on both "not found" and "owned by someone else" to avoid leaking
    session existence. Mirrors routes/sessions.py:_verify_session_access.
    """
    shape_error = session_id_error(session_id)
    if shape_error:
        return jsonify({"error": shape_error}), 400
    if is_service_role_request():
        return None

    session = OrchestrationSessionModel.query.filter_by(session_id=session_id).first()
    if session is None:
        return jsonify({"error": "Session not found"}), 404

    caller = get_current_user_id()
    if session.user_id is None or str(session.user_id) != caller:
        return jsonify({"error": "Session not found"}), 404
    return None


def _end_user_may_run_in_session(session_id: str, orch_id: str, user_id: str | None) -> bool:
    """Whether an end user may run ``orch_id`` in the session named ``session_id``.

    Only an existing session that is the caller's own and belongs to this
    orchestration. An end user never names a new session (they omit the id and
    the run creates one): a backend's ids can be guessable, and a session
    planted under one would feed the backend's later runs and expose them.
    Ownerless sessions, which a backend started, belong to no end user.
    Continuing a session replays its history to the model and saves the run
    under the session's owner, so any other answer leaks it.
    """
    session = OrchestrationSessionModel.query.filter_by(session_id=session_id).first()
    if session is None:
        return False
    if session.user_id is None or user_id is None or str(session.user_id) != user_id:
        return False
    try:
        return _uuid.UUID(str(session.orchestration_id)) == _uuid.UUID(orch_id)
    except ValueError:
        return False


def _tool_entity_error(orch: OrchestrationModel, entity_ref_id) -> str | None:
    """Why ``entity_ref_id`` cannot be a tool entity of ``orch``, or None.

    A tool entity is a tool the supervisor calls itself; the sequential and
    parallel strategies have no supervisor and would ignore it.
    """
    if orch.strategy != "supervisor":
        return "tool entities are only supported for supervisor-strategy orchestrations"
    try:
        tool_id = _uuid.UUID(str(entity_ref_id))
    except ValueError:
        return "entity_ref_id must be the id of a tool"
    tool = db.session.get(ToolModel, tool_id)
    if tool is None:
        return "entity_ref_id must be the id of a tool"
    # Early feedback only: build_orchestration applies the same rule on every
    # run, since a tool can be renamed after it was attached.
    from ..services.orchestration import supervisor_tool_name_error

    attached = OrchestrationEntityModel.query.filter_by(
        orchestration_id=orch.id, entity_type="tool"
    ).all()
    taken = {
        row.name
        for row in (db.session.get(ToolModel, e.entity_ref_id) for e in attached)
        if row is not None
    }
    return supervisor_tool_name_error(tool.name, taken)


def _require_uuid(value: str, label: str = "id"):
    """Return a 404 response tuple if value is not a valid UUID, else None."""
    try:
        _uuid.UUID(value)
        return None
    except ValueError:
        return jsonify({"error": f"Invalid {label}"}), 404


# ---------------------------------------------------------------------------
# Orchestration CRUD
# ---------------------------------------------------------------------------


@orchestrations_bp.route("", methods=["POST"])
@require_service_role
def create_orchestration():
    data = request.get_json()
    name = data.get("name")
    if not name:
        return jsonify({"error": "name is required"}), 400

    orch = OrchestrationModel(
        name=name,
        description=data.get("description", ""),
        strategy=data.get("strategy", "supervisor"),
        orchestrator_config=data.get("orchestrator_config", {}),
        settings=data.get("settings", {}),
    )
    db.session.add(orch)
    db.session.commit()

    return (
        jsonify(
            {
                "id": str(orch.id),
                "name": orch.name,
                "description": orch.description,
                "strategy": orch.strategy,
                "orchestrator_config": orch.orchestrator_config,
                "settings": orch.settings,
            }
        ),
        201,
    )


@orchestrations_bp.route("", methods=["GET"])
@require_service_role
def list_orchestrations():
    """List orchestrations.

    Back-compat: calls with no ``limit`` or ``offset`` return every row in
    the existing ``{ orchestrations: [...] }`` envelope (no pagination
    fields) to preserve the public API contract documented in
    api/_data/guides/orchestration.ts. Calls that send either param opt
    into the paginated envelope with ``total/limit/offset``.

    All calls receive the new per-row aggregate fields ``entity_count``,
    ``session_count``, and ``last_run_at`` (additive — existing customer
    code ignoring them keeps working).
    """
    from ..services.list_params import parse_list_params, escape_like, ListParamsError

    try:
        limit, offset, q, sort, order = parse_list_params(
            request,
            sort_allowed={"created_at", "name", "updated_at", "last_run_at"},
            default_unpaginated=True,
        )
    except ListParamsError as e:
        return jsonify({"error": str(e)}), e.status

    where_clause = ""
    params: dict = {}
    if q:
        where_clause = "WHERE o.name ILIKE :q_like"
        params["q_like"] = f"%{escape_like(q)}%"

    if sort == "last_run_at":
        order_by = f"last_run_at {order.upper()} NULLS LAST, o.id ASC"
    else:
        order_by = f"o.{sort} {order.upper()}, o.id ASC"

    limit_offset_clause = ""
    # When default_unpaginated=True, parse_list_params returns both as None or
    # both as ints — checking either is sufficient. Consistent with the
    # pagination-metadata gate further down (`if limit is not None`).
    if limit is not None:
        limit_offset_clause = "LIMIT :limit OFFSET :offset"
        params["limit"] = limit
        params["offset"] = offset

    rows_sql = f"""
        SELECT
          o.id, o.name, o.description, o.strategy, o.settings,
          o.created_at, o.updated_at,
          (SELECT COUNT(*) FROM "{AI_SCHEMA}".orchestration_entities WHERE orchestration_id = o.id) AS entity_count,
          (SELECT COUNT(*) FROM "{AI_SCHEMA}".orchestration_sessions WHERE orchestration_id = o.id) AS session_count,
          (SELECT MAX(orun.created_at)
             FROM "{AI_SCHEMA}".orchestration_runs orun
             JOIN "{AI_SCHEMA}".orchestration_sessions os ON os.id = orun.session_id
             WHERE os.orchestration_id = o.id) AS last_run_at
        FROM "{AI_SCHEMA}".orchestrations o
        {where_clause}
        ORDER BY {order_by}
        {limit_offset_clause}
    """
    rows = db.session.execute(text(rows_sql), params)

    orchestrations = []
    for row in rows:
        orchestrations.append(
            {
                "id": str(row.id),
                "name": row.name,
                "description": row.description,
                "strategy": row.strategy,
                "settings": row.settings,
                "created_at": row.created_at.isoformat() if row.created_at else None,
                "updated_at": row.updated_at.isoformat() if row.updated_at else None,
                "entity_count": int(row.entity_count),
                "session_count": int(row.session_count),
                "last_run_at": row.last_run_at.isoformat() if row.last_run_at else None,
            }
        )

    response: dict = {"orchestrations": orchestrations}

    # Include pagination metadata only when the caller opted into pagination.
    if limit is not None:
        count_sql = f'SELECT COUNT(*) FROM "{AI_SCHEMA}".orchestrations o {where_clause}'
        count_params = {k: v for k, v in params.items() if k not in ("limit", "offset")}
        total = db.session.execute(text(count_sql), count_params).scalar()
        response["total"] = total
        response["limit"] = limit
        response["offset"] = offset

    return jsonify(response)


@orchestrations_bp.route("/<orch_id>", methods=["GET"])
@require_service_role
def get_orchestration(orch_id):
    orch = db.session.get(OrchestrationModel, orch_id)
    if not orch:
        return jsonify({"error": "Orchestration not found"}), 404

    entities = (
        OrchestrationEntityModel.query.filter_by(orchestration_id=orch_id)
        .order_by(OrchestrationEntityModel.position)
        .all()
    )

    return jsonify(
        {
            "id": str(orch.id),
            "name": orch.name,
            "description": orch.description,
            "strategy": orch.strategy,
            "orchestrator_config": orch.orchestrator_config,
            "settings": orch.settings,
            "entities": [
                {
                    "id": str(e.id),
                    "entity_type": e.entity_type,
                    "entity_ref_id": str(e.entity_ref_id),
                    "role_description": e.role_description,
                    "config": e.config,
                    "position": e.position,
                }
                for e in entities
            ],
        }
    )


@orchestrations_bp.route("/<orch_id>", methods=["PUT"])
@require_service_role
def update_orchestration(orch_id):
    orch = db.session.get(OrchestrationModel, orch_id)
    if not orch:
        return jsonify({"error": "Orchestration not found"}), 404

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        # `get_json()` returns None for a JSON `null` body and a non-dict for
        # `[]` / `5` / `"s"`. Every dereference below assumes a mapping, so
        # without this the request 500s instead of reporting a client error.
        return jsonify({"error": "request body must be a JSON object"}), 400

    # Hooks are supported only on supervisor-strategy orchestrations (enforced at
    # hook-create time). Guard the back door: changing strategy away from
    # supervisor while ENABLED hooks exist would silently render them inert (a
    # policy-enforcement hole for blocking hooks). Disabled hooks enforce
    # nothing, so they do not block the change.
    if (
        "strategy" in data
        and data.get("strategy") != "supervisor"
        and Hook.query.filter_by(orchestration_id=orch_id, enabled=True).first() is not None
    ):
        return (
            jsonify(
                {
                    "error": "cannot change strategy away from supervisor while enabled hooks are "
                    "configured; remove or disable them first"
                }
            ),
            400,
        )
    if (
        "strategy" in data
        and orch.strategy == "supervisor"
        and data.get("strategy") != orch.strategy
        and OrchestrationEntityModel.query.filter_by(
            orchestration_id=orch_id, entity_type="tool"
        ).first()
        is not None
    ):
        # Only the supervisor calls tool entities; another strategy would
        # silently drop them. Only a change away from supervisor is refused:
        # an orchestration of another strategy can hold tool entities stored
        # before they were checked, and a PUT resending its unchanged
        # strategy changes nothing. An entity whose tool was deleted counts
        # too, though a run skips it; the message says to remove those as well.
        return (
            jsonify(
                {
                    "error": "cannot change strategy away from supervisor while tool entities "
                    "are configured; remove them first (DELETE "
                    "/api/orchestrations/<id>/entities/<entity_id>), including any whose "
                    "tool no longer exists"
                }
            ),
            400,
        )
    for field in ["name", "description", "strategy", "orchestrator_config", "settings"]:
        if field in data:
            setattr(orch, field, data[field])
    db.session.commit()

    return jsonify(
        {
            "id": str(orch.id),
            "name": orch.name,
            "description": orch.description,
            "strategy": orch.strategy,
            "orchestrator_config": orch.orchestrator_config,
            "settings": orch.settings,
            "created_at": orch.created_at.isoformat() if orch.created_at else None,
            "updated_at": orch.updated_at.isoformat() if orch.updated_at else None,
        }
    )


@orchestrations_bp.route("/<orch_id>", methods=["DELETE"])
@require_service_role
def delete_orchestration(orch_id):
    orch = db.session.get(OrchestrationModel, orch_id)
    if not orch:
        return jsonify({"error": "Orchestration not found"}), 404
    db.session.delete(orch)
    db.session.commit()
    return jsonify({"deleted": True})


# ---------------------------------------------------------------------------
# Entity management
# ---------------------------------------------------------------------------


@orchestrations_bp.route("/<orch_id>/entities", methods=["POST"])
@require_service_role
def add_entity(orch_id):
    """Add an entity to an orchestration.

    Body: ``{entity_type, entity_ref_id, role_description?, config?,
    position?}``. ``entity_type`` ``"agent"`` names an agent the
    orchestration runs or delegates to; ``"tool"`` names a tool (``ai.tools``)
    the supervisor calls itself, on a supervisor-strategy orchestration only.

    For a tool entity, ``role_description`` says when the supervisor should
    use the tool: it is added, after a blank line, to the tool's own
    description in what the supervisor's model reads. ``config`` is stored
    but has no effect. The tool's name must not start with ``delegate_to_``
    or equal the name of a tool this orchestration already has (400); a tool
    renamed into either case later is left out of runs, with a warning in the
    log, until it is renamed back.
    """
    orch = db.session.get(OrchestrationModel, orch_id)
    if not orch:
        return jsonify({"error": "Orchestration not found"}), 404

    data = request.get_json()
    entity_type = data.get("entity_type")
    entity_ref_id = data.get("entity_ref_id")
    if not entity_type or not entity_ref_id:
        return jsonify({"error": "entity_type and entity_ref_id are required"}), 400
    if entity_type == "tool":
        tool_error = _tool_entity_error(orch, entity_ref_id)
        if tool_error:
            return jsonify({"error": tool_error}), 400

    entity = OrchestrationEntityModel(
        orchestration_id=orch_id,
        entity_type=entity_type,
        entity_ref_id=entity_ref_id,
        role_description=data.get("role_description"),
        config=data.get("config", {}),
        position=data.get("position", 0),
    )
    db.session.add(entity)
    db.session.commit()

    return (
        jsonify(
            {
                "id": str(entity.id),
                "entity_type": entity_type,
                "entity_ref_id": str(entity.entity_ref_id),
                "role_description": entity.role_description,
            }
        ),
        201,
    )


@orchestrations_bp.route("/<orch_id>/entities", methods=["GET"])
@require_service_role
def list_entities(orch_id):
    orch = db.session.get(OrchestrationModel, orch_id)
    if not orch:
        return jsonify({"error": "Orchestration not found"}), 404

    entities = (
        OrchestrationEntityModel.query.filter_by(orchestration_id=orch_id)
        .order_by(OrchestrationEntityModel.position)
        .all()
    )

    return jsonify(
        {
            "entities": [
                {
                    "id": str(e.id),
                    "entity_type": e.entity_type,
                    "entity_ref_id": str(e.entity_ref_id),
                    "role_description": e.role_description,
                    "config": e.config,
                    "position": e.position,
                }
                for e in entities
            ]
        }
    )


@orchestrations_bp.route("/<orch_id>/entities/<entity_id>", methods=["PUT"])
@require_service_role
def update_entity(orch_id, entity_id):
    entity = db.session.get(OrchestrationEntityModel, entity_id)
    if not entity or str(entity.orchestration_id) != orch_id:
        return jsonify({"error": "Entity not found"}), 404

    data = request.get_json()
    for field in ["role_description", "config", "position"]:
        if field in data:
            setattr(entity, field, data[field])
    db.session.commit()

    return jsonify({"id": str(entity.id), "entity_type": entity.entity_type})


@orchestrations_bp.route("/<orch_id>/entities/<entity_id>", methods=["DELETE"])
@require_service_role
def remove_entity(orch_id, entity_id):
    entity = db.session.get(OrchestrationEntityModel, entity_id)
    if not entity or str(entity.orchestration_id) != orch_id:
        return jsonify({"error": "Entity not found"}), 404
    db.session.delete(entity)
    db.session.commit()
    return jsonify({"deleted": True})


# ---------------------------------------------------------------------------
# Hook management
# ---------------------------------------------------------------------------


@orchestrations_bp.route("/<orch_id>/hooks", methods=["POST"])
@require_service_role
def add_orchestration_hook(orch_id):
    """Add a hook to an orchestration."""
    orch = db.session.get(OrchestrationModel, orch_id)
    if not orch:
        return jsonify({"error": "Orchestration not found"}), 404

    if orch.strategy != "supervisor":
        return (
            jsonify({"error": "hooks are only supported for supervisor-strategy orchestrations"}),
            400,
        )

    data = request.get_json()
    event = data.get("event")
    hook_type = data.get("type")
    config = data.get("config")
    if not event or not hook_type or config is None:
        return jsonify({"error": "event, type, and config are required"}), 400
    if not isinstance(config, dict):
        return jsonify({"error": "config must be an object"}), 400
    if event not in HOOK_EVENTS:
        return (
            jsonify(
                {"error": f"unknown hook event {event!r}; expected one of {sorted(HOOK_EVENTS)}"}
            ),
            400,
        )
    if hook_type not in HOOK_TYPES:
        return (
            jsonify(
                {"error": f"unknown hook type {hook_type!r}; expected one of {sorted(HOOK_TYPES)}"}
            ),
            400,
        )
    if hook_type == "http":
        url_error = internal_url_error(config.get("url"), "config.url")
        if url_error:
            return jsonify({"error": url_error}), 400
    if hook_type == "approval":
        # Orchestrations have no run registry / approve endpoint, so an approval
        # hook would emit approval_requested, block on the decision wait, time
        # out, and hard-block every delegation. Not serviceable here.
        return (
            jsonify(
                {
                    "error": "approval hooks are not supported for orchestrations (no approve endpoint)"
                }
            ),
            400,
        )
    if hook_type in BLOCKING_ONLY_HOOK_TYPES and event in NON_BLOCKING_HOOK_EVENTS:
        # A rule/approval hook's only effect is blocking, and these events cannot
        # block per the documented contract — the executor discards it.
        return (
            jsonify(
                {
                    "error": f"{hook_type!r} hooks cannot be used with {event!r}: that event cannot block "
                    f"(non-blocking events: {sorted(NON_BLOCKING_HOOK_EVENTS)})"
                }
            ),
            400,
        )

    if hook_type == "rule" and "condition" not in config and not config.get("rules"):
        # A rule hook with no evaluable rules allows everything while looking
        # like an active gate. Don't persist a config that can never deny.
        return (
            jsonify(
                {
                    "error": "rule hooks require a 'condition' key or a non-empty 'rules' list; "
                    f"got config keys {sorted(config)}"
                }
            ),
            400,
        )
    if data.get("matcher") and event not in TOOL_SCOPED_HOOK_EVENTS:
        # `matcher` filters by tool name; non-tool events dispatch with
        # tool_name="", so the hook would never match and never even produce an
        # audit record.
        return (
            jsonify(
                {
                    "error": f"matcher is not supported for {event!r}: that event carries no tool name "
                    f"(tool-scoped events: {sorted(TOOL_SCOPED_HOOK_EVENTS)})"
                }
            ),
            400,
        )

    if hook_type == "rule":
        # Validate each condition against the evaluator's own parser. An
        # unparseable condition evaluates to "no match" = allow, so a typo'd
        # operator yields a gate that denies nothing while reporting a clean
        # pass. Config time is the last point where that is still visible.
        rule_list = [config] if "condition" in config else config.get("rules", [])
        if not isinstance(rule_list, list):
            return jsonify({"error": "rule config 'rules' must be a list"}), 400
        for i, rule in enumerate(rule_list):
            if not isinstance(rule, dict):
                return (
                    jsonify({"error": f"rule at index {i} must be a JSON object"}),
                    400,
                )
            err = validate_condition(rule.get("condition"))
            if err:
                return jsonify({"error": f"rule at index {i}: {err}"}), 400

    hook = Hook(
        orchestration_id=orch_id,
        event=event,
        type=hook_type,
        matcher=data.get("matcher"),
        config=config,
        enabled=data.get("enabled", True),
        position=data.get("position", 0),
    )
    db.session.add(hook)
    db.session.commit()

    return jsonify(
        {
            "id": str(hook.id),
            "orchestration_id": orch_id,
            "event": hook.event,
            "matcher": hook.matcher,
            "type": hook.type,
            "config": hook.config,
            "enabled": hook.enabled,
            "position": hook.position,
            "created_at": hook.created_at.isoformat() if hook.created_at else None,
        }
    ), 201


@orchestrations_bp.route("/<orch_id>/hooks", methods=["GET"])
@require_service_role
def list_orchestration_hooks(orch_id):
    """List hooks configured for an orchestration."""
    orch = db.session.get(OrchestrationModel, orch_id)
    if not orch:
        return jsonify({"error": "Orchestration not found"}), 404

    hooks = (
        Hook.query.filter_by(orchestration_id=orch_id)
        .order_by(Hook.position, Hook.created_at)
        .all()
    )
    return jsonify(
        {
            "hooks": [
                {
                    "id": str(h.id),
                    "event": h.event,
                    "matcher": h.matcher,
                    "type": h.type,
                    "config": h.config,
                    "enabled": h.enabled,
                    "position": h.position,
                    "created_at": h.created_at.isoformat() if h.created_at else None,
                }
                for h in hooks
            ]
        }
    )


@orchestrations_bp.route("/<orch_id>/hooks/<hook_id>", methods=["DELETE"])
@require_service_role
def delete_orchestration_hook(orch_id, hook_id):
    """Remove a hook from an orchestration."""
    err = _require_uuid(orch_id, "orchestration id") or _require_uuid(hook_id, "hook id")
    if err:
        return err
    hook = db.session.get(Hook, hook_id)
    if not hook or str(hook.orchestration_id) != orch_id:
        return jsonify({"error": "Hook not found"}), 404
    db.session.delete(hook)
    db.session.commit()
    return jsonify({"deleted": True})


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------


@orchestrations_bp.route("/<orch_id>/sessions", methods=["POST"])
@require_service_role
def create_orchestration_session(orch_id: str):
    """Create an orchestration session. Service role only.

    Body (optional): ``{user_id?, metadata?}``. ``user_id`` (a uuid) owns the
    session to that end user, who can then list and continue it; without it
    the session is ownerless and only the service role can use it.
    ``metadata`` (a JSON object, at most 16 KiB serialised) is stored on the
    session and returned by the session list. Answers 201 ``{session_id}``.
    """
    from ..services.orchestration import get_or_create_orchestration_session

    # A non-uuid segment would raise 22P02 in the lookup; answer the 404 an
    # unknown orchestration gets.
    try:
        orch_id = str(_uuid.UUID(orch_id))
    except ValueError:
        return jsonify({"error": "Orchestration not found"}), 404
    data = request.get_json(silent=True)
    if data is None:
        if request.get_data().strip():
            return jsonify({"error": "Request body must be valid JSON"}), 400
        data = {}
    if not isinstance(data, dict):
        return jsonify({"error": "Request body must be a JSON object"}), 400
    metadata, metadata_error = parse_session_metadata(data)
    if metadata_error:
        return jsonify({"error": metadata_error}), 400
    user_id = None
    if data.get("user_id") is not None:
        try:
            user_id = str(_uuid.UUID(str(data["user_id"])))
        except ValueError:
            return jsonify({"error": "user_id must be a uuid"}), 400
    if db.session.get(OrchestrationModel, orch_id) is None:
        return jsonify({"error": "Orchestration not found"}), 404
    # The check above is not a lock: the orchestration can be deleted before
    # the insert, and its foreign key (not deferred) then rejects it at the
    # service's flush, or at the commit.
    try:
        _, session_id, _ = get_or_create_orchestration_session(
            orch_id, user_id=user_id, metadata=metadata
        )
        db.session.commit()
    except IntegrityError:
        db.session.rollback()
        return jsonify({"error": "Orchestration not found"}), 404
    return jsonify({"session_id": session_id}), 201


@orchestrations_bp.route("/<orch_id>/sessions", methods=["GET"])
@require_user_auth
def list_orchestration_sessions(orch_id: str):
    """List sessions for an orchestration with run counts.

    Scoped to the authenticated user unless the caller is service-role
    (which sees all sessions). Mirrors the agent path's pattern at
    routes/agents.py:list_sessions.
    """
    query = OrchestrationSessionModel.query.filter_by(orchestration_id=orch_id)
    if not is_service_role_request():
        user_id = get_current_user_id()
        if user_id is None:
            # filter_by(user_id=None) would select the ownerless sessions.
            return jsonify({"sessions": [], "total": 0})
        query = query.filter_by(user_id=user_id)
    sessions = query.order_by(OrchestrationSessionModel.created_at.desc()).limit(100).all()

    result = []
    for s in sessions:
        runs = OrchestrationRunModel.query.filter_by(session_id=s.id).all()
        last_run = (
            max(runs, key=lambda r: r.created_at or r.started_at, default=None) if runs else None
        )
        first_input = None
        for r in runs:
            if r.input_messages and isinstance(r.input_messages, list):
                for msg in r.input_messages:
                    if isinstance(msg, dict) and msg.get("content"):
                        first_input = msg["content"]
                        break
            if first_input:
                break

        result.append(
            {
                "session_id": s.session_id,
                "run_count": len(runs),
                "first_message": first_input,
                "last_activity_at": (
                    last_run.completed_at or last_run.started_at or last_run.created_at
                ).isoformat()
                if last_run
                else None,
                "created_at": s.created_at.isoformat() if s.created_at else None,
                "metadata": s.metadata_ or {},
            }
        )

    return jsonify({"sessions": result, "total": len(result)})


_SESSION_NOT_FOUND = {"error": "Session not found"}


def _caller_session_of(orch_id: str, session_id: str):
    """``(session, None)`` for the caller's session ``session_id`` of
    orchestration ``orch_id``, else ``(None, error response)``.

    "Not found", "another user's" and "another orchestration's" all answer 404
    with the same body, so the routes using this cannot enumerate sessions. The
    service role may use any session of the orchestration; an end user only
    their own (an ownerless session belongs to no end user).

    Deleting an orchestration keeps its sessions and clears their
    ``orchestration_id`` (ON DELETE SET NULL), so such a session belongs to no
    ``orch_id`` any more. The service role may still use it, under any
    ``orch_id`` that is a uuid: it could otherwise never be read or deleted.
    An end user gets the 404.
    """
    shape_error = session_id_error(session_id)
    if shape_error:
        return None, (jsonify({"error": shape_error}), 400)
    try:
        orch_uuid = _uuid.UUID(orch_id)
    except ValueError:
        return None, (jsonify(_SESSION_NOT_FOUND), 404)
    session = OrchestrationSessionModel.query.filter_by(session_id=session_id).first()
    if session is None:
        return None, (jsonify(_SESSION_NOT_FOUND), 404)
    if session.orchestration_id is None:
        if not is_service_role_request():
            return None, (jsonify(_SESSION_NOT_FOUND), 404)
        return session, None
    if _uuid.UUID(str(session.orchestration_id)) != orch_uuid:
        return None, (jsonify(_SESSION_NOT_FOUND), 404)
    if not is_service_role_request():
        caller = get_current_user_id()
        if session.user_id is None or caller is None or str(session.user_id) != caller:
            return None, (jsonify(_SESSION_NOT_FOUND), 404)
    return session, None


@orchestrations_bp.route("/<orch_id>/sessions/<session_id>", methods=["GET"])
@require_user_auth
def get_orchestration_session(orch_id: str, session_id: str):
    """One session of an orchestration.

    Answers ``{session_id, orchestration_id, user_id, metadata, run_count,
    last_activity_at, created_at, updated_at}``. ``session_id``, ``metadata``,
    ``run_count``, ``last_activity_at`` and ``created_at`` are the session
    list's fields with the list's values: ``last_activity_at`` is taken, as
    there, from the run created last (its ``completed_at``, else
    ``started_at``, else ``created_at``). The list's ``first_message`` is not
    returned; ``orchestration_id``, ``user_id`` and ``updated_at`` are only
    returned here. ``orchestration_id`` is null for a session whose
    orchestration was deleted, which only the service role can read.
    """
    session, denial = _caller_session_of(orch_id, session_id)
    if denial is not None:
        return denial
    stats = db.session.execute(
        text(
            f"""
            SELECT
                (SELECT count(*) FROM "{AI_SCHEMA}".orchestration_runs
                 WHERE session_id = :id),
                (SELECT coalesce(completed_at, started_at, created_at)
                 FROM "{AI_SCHEMA}".orchestration_runs WHERE session_id = :id
                 ORDER BY coalesce(created_at, started_at) DESC NULLS LAST LIMIT 1)
            """
        ),
        {"id": str(session.id)},
    ).fetchone()
    return jsonify(
        {
            "session_id": session.session_id,
            "orchestration_id": (
                str(session.orchestration_id) if session.orchestration_id else None
            ),
            "user_id": str(session.user_id) if session.user_id else None,
            "metadata": session.metadata_ or {},
            "run_count": int(stats[0]),
            "last_activity_at": stats[1].isoformat() if stats[1] else None,
            "created_at": session.created_at.isoformat() if session.created_at else None,
            "updated_at": session.updated_at.isoformat() if session.updated_at else None,
        }
    )


@orchestrations_bp.route("/<orch_id>/sessions/<session_id>", methods=["DELETE"])
@require_user_auth
def delete_orchestration_session(orch_id: str, session_id: str):
    """Delete a session of an orchestration, its runs, and its runs' delegated
    agent runs. Answers 204.

    The runs go with the session (``orchestration_runs.session_id`` is ON
    DELETE CASCADE). Delegated agent runs reference their orchestration run
    with ON DELETE SET NULL, so they are deleted here first; they would
    otherwise outlive the conversation they were part of.

    The session and its runs are locked first. Storing a delegated agent run
    takes a key-share lock on its orchestration run (the foreign-key check of
    the insert), and starting a run takes one on the session. So an insert
    already in flight makes these locks wait until it commits, and the
    deletes below see its row; an insert that starts later waits for the
    delete and then fails its check, the row it points at being gone.
    Without the locks, a delegated run committed between the two deletes
    would be left with its link set to NULL, where no route finds it.

    Runs in flight are not checked: a run still streaming when its session is
    deleted fails to store its result.

    The service role may also delete a session whose orchestration was
    deleted (see ``_caller_session_of``).
    """
    session, denial = _caller_session_of(orch_id, session_id)
    if denial is not None:
        return denial
    params = {"id": str(session.id)}
    db.session.execute(
        text(f'SELECT id FROM "{AI_SCHEMA}".orchestration_sessions WHERE id = :id FOR UPDATE'),
        params,
    )
    db.session.execute(
        text(
            f'SELECT id FROM "{AI_SCHEMA}".orchestration_runs WHERE session_id = :id FOR UPDATE'
        ),
        params,
    )
    db.session.execute(
        text(
            f"""
            DELETE FROM "{AI_SCHEMA}".agent_runs
            WHERE parent_orchestration_run_id IN (
                SELECT id FROM "{AI_SCHEMA}".orchestration_runs WHERE session_id = :id
            )
            """
        ),
        params,
    )
    db.session.execute(
        text(f'DELETE FROM "{AI_SCHEMA}".orchestration_sessions WHERE id = :id'), params
    )
    db.session.commit()
    return "", 204


def _summary_from_events(events: list[dict]) -> str | None:
    """Reconstruct a reasoning summary from persisted terminal `reasoning`
    events (the route filters out reasoning_delta but keeps terminal
    `reasoning` per agent.py:577). Returns None when no reasoning text is
    present so the FE pill renders 'done-empty' rather than 'done-full' with
    blank content."""
    parts: list[str] = []
    for e in events or []:
        if not isinstance(e, dict):
            continue
        if e.get("type") == "reasoning":
            content = e.get("content")
            if isinstance(content, str) and content:
                parts.append(content)
    if not parts:
        return None
    return "\n\n".join(parts)


@orchestrations_bp.route("/<orch_id>/sessions/<session_id>/messages", methods=["GET"])
@require_user_auth
def get_orchestration_session_messages(orch_id: str, session_id: str):
    """Get assembled messages for an orchestration session.

    Each assistant message carries per-run reasoning replay metadata so the
    FE ReasoningPill renders correctly after page refresh:
      - ``reasoning_requested`` (bool) — gates whether the pill renders
      - ``reasoning_duration_ms`` (int | None) — drives "Thought for X.Xs"
      - ``reasoning`` ({summary_text, thinking_blocks}) — drives done-empty
        vs done-full classification
      - ``events`` (list) — raw events for buildReasoningSteps replay
    The legacy top-level ``events`` field is preserved for back-compat with
    older FE builds; new FE code reads per-message events instead.

    An assistant message whose run cited units carries them as ``citations``
    (the units its markers name, in the shape of ``complete.citations``), as
    an agent session's messages do; the key is absent when the run cited
    nothing.
    """
    denial = _verify_orchestration_session_access(session_id)
    if denial is not None:
        return denial

    session = OrchestrationSessionModel.query.filter_by(session_id=session_id).first()
    if not session:
        return jsonify({"error": "Session not found"}), 404

    runs = (
        OrchestrationRunModel.query.filter_by(session_id=session.id)
        .order_by(OrchestrationRunModel.created_at.asc())
        .all()
    )

    # Hydrate tool_calls for delegated child agent_runs of this session's
    # orchestration runs. tool_call_events.agent_run_id references
    # ai.agent_runs, never ai.orchestration_runs — so we resolve the
    # parent_orchestration_run_id → agent_run_id mapping first, then load
    # tool calls keyed by agent_run UUID. We build this BEFORE the message
    # loop so each assistant_msg can carry its own run's tool_calls — the
    # FE's per-message buildTraceTree(typed, msg.tool_calls) needs them
    # attached on the message, not flattened at the top level.
    orch_run_uuids = [str(r.id) for r in runs]
    child_agent_runs = (
        AgentRun.query.filter(AgentRun.parent_orchestration_run_id.in_(orch_run_uuids))
        .order_by(AgentRun.parent_orchestration_run_id, AgentRun.created_at.asc())
        .all()
        if orch_run_uuids
        else []
    )
    agent_run_uuids = [str(ar.id) for ar in child_agent_runs]
    tool_calls_by_agent_run = _load_tool_calls_for_runs(db.session, agent_run_uuids)

    child_runs_by_orch: dict[str, list[str]] = {}
    for ar in child_agent_runs:
        child_runs_by_orch.setdefault(str(ar.parent_orchestration_run_id), []).append(str(ar.id))

    # The units each run's answer cites, so a reloaded session can resolve its
    # markers without one request per run. One query for the whole session;
    # the messages are still returned if it fails.
    try:
        citations_by_run = fetch_citations_for_runs(
            db.session, orch_run_uuids, owner_column="orchestration_run_id"
        )
    except Exception:
        logger.warning("Could not load citations for session %s", session_id, exc_info=True)
        db.session.rollback()
        citations_by_run = {}

    messages = []
    all_events = []
    all_tool_calls: list[dict] = []
    for run in runs:
        if run.input_messages:
            for msg in (
                run.input_messages if isinstance(run.input_messages, list) else [run.input_messages]
            ):
                if isinstance(msg, dict):
                    messages.append(
                        {"role": msg.get("role", "user"), "content": msg.get("content", "")}
                    )

        run_events = run.events if isinstance(run.events, list) else []

        # Tool calls for this orchestration run, in (agent_run.created_at,
        # tool_call_events.step) order — matches event ordering inside
        # nested delegation envelopes so `buildTraceTree`'s tool_name +
        # order-of-appearance enrichment lines up.
        run_tool_calls: list[dict] = []
        for ar_uuid in child_runs_by_orch.get(str(run.id), []):
            run_tool_calls.extend(tool_calls_by_agent_run.get(ar_uuid, []))
        # Resolve image_ref blocks to inline base64 data URLs so the
        # browser can render them without a separate signed-URL fetch.
        run_tool_calls = resolve_tool_call_image_refs(run_tool_calls)

        assistant_msg: dict | None = None
        if run.content:
            assistant_msg = {
                "role": "assistant",
                "content": run.content,
                "run_id": run.run_id,
            }
        elif run.error:
            assistant_msg = {
                "role": "assistant",
                "content": f"Error: {run.error}",
                "run_id": run.run_id,
            }

        if assistant_msg is not None:
            if run.reasoning_requested:
                assistant_msg["reasoning_requested"] = True
                if run.started_at is not None and run.completed_at is not None:
                    assistant_msg["reasoning_duration_ms"] = int(
                        (run.completed_at - run.started_at).total_seconds() * 1000
                    )
                summary = _summary_from_events(run_events)
                # Keep thinking_blocks empty — we filter reasoning_delta from
                # persistence so we can't reconstruct structured blocks. The
                # FE only uses thinking_blocks to detect redacted_thinking
                # (Anthropic safety policy, rare). summary_text drives the
                # done-empty/done-full classification.
                assistant_msg["reasoning"] = {
                    "summary_text": summary,
                    "thinking_blocks": [],
                }
            if run_events:
                assistant_msg["events"] = run_events
            if run_tool_calls:
                assistant_msg["tool_calls"] = run_tool_calls
            run_citations = citations_by_run.get(str(run.id))
            if run_citations:
                assistant_msg["citations"] = run_citations
            messages.append(assistant_msg)

        if run_events:
            all_events.extend(run_events)
        if run_tool_calls:
            all_tool_calls.extend(run_tool_calls)

    return jsonify(
        {
            "session_id": session_id,
            "messages": messages,
            "events": all_events,
            "tool_calls": all_tool_calls,
        }
    )


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


def _wants_agent_scoped_kbs(data) -> bool:
    raw = data.get("runtime_knowledge_bases")
    return isinstance(raw, list) and any(isinstance(e, dict) and "agent_ids" in e for e in raw)


def _orchestration_agent_ids(orch_id: str) -> set[str]:
    """Canonical ids of the orchestration's agent entities."""
    try:
        orch_id = str(_uuid.UUID(str(orch_id)))
    except ValueError:
        return set()
    rows = OrchestrationEntityModel.query.filter_by(
        orchestration_id=orch_id, entity_type="agent"
    ).all()
    return {str(r.entity_ref_id) for r in rows}


@orchestrations_bp.route("/<orch_id>/run/stream", methods=["POST"])
@require_user_auth
@admit_run
@accepts_run_provider_keys
def run_orchestration_stream(orch_id: str):
    """Run an orchestration with SSE streaming.

    `runtime_knowledge_bases` (optional): a list of up to 10 objects,
    ``{id, top_k?, retrieval_method?, similarity_threshold?, filter_metadata?,
    source_ids?, max_context_tokens?, context_mode?, citation_granularity?, agent_ids?}``.
    Each entry joins the run's
    ``knowledge_search`` tool for THIS request only — nothing is persisted,
    so follow-up messages must re-send it. An entry naming a knowledge base
    that is also attached to a sub-agent overrides that attachment's config
    for the run. Every entry is validated up front — id existence, AND each
    config knob's type/range (`top_k` an int 1-100, `retrieval_method` one
    of the known enum values, `similarity_threshold` a number 0-1,
    `filter_metadata` an object, `source_ids` each indexed into THAT entry's
    knowledge base, `max_context_tokens` an int within the same bounds as
    the `KB_DEFAULT_MAX_CONTEXT_TOKENS` setting, `context_mode` `"text"`,
    `"image"` or `"auto"` — delivers that knowledge base's hits as extracted
    text, as page images, or as page images only for pages classified as
    needing them (unclassified pages are images) for this run, overriding
    its stored `retrieval_config`,
    `citation_granularity` `"item"` or `"page"`, as on agent runs; it takes
    effect when the run collects citations, see `citations_enabled`) — and the
    request 400s
    before the stream opens if any id is malformed/unknown, any knob is out
    of range or the wrong type, any entry carries an unknown key (typos like
    `top_K` are rejected, not ignored), or the list exceeds 10 entries. An
    entry may carry `agent_ids` (the agent ids, i.e. `agents.id`, of agents in
    this orchestration; any other id 400s): it then reaches only those
    sub-agents. Entries without
    it reach every sub-agent. The same knowledge base may appear in several
    entries only when every one of them carries `agent_ids` and no agent is
    named twice, e.g. to give each agent its own `source_ids` filter on one
    knowledge base; any other repeat 400s. The 10-entry cap counts every
    entry, so it also bounds how many differently filtered entries one
    knowledge base can have in a run (fewer when the list names other
    knowledge bases too). Runtime entries add or override, they never
    restrict: a sub-agent that no entry names still searches every knowledge
    base attached to it unfiltered, including one that entries filter for
    other agents. Combinable
    with the context fields; combined with the preload `knowledge_bases`
    field, BOTH retrievals run (no dedup) and the run's `context_handler_id`
    still points at the preload one. `max_context_tokens` is honored only
    for a sub-agent whose `knowledge_search` tool resolves to exactly one
    knowledge base (its attached KBs + runtime entries combined) — within one
    request, a sub-agent with no attached KBs honors it while a sibling with
    several falls back to the project default.

    Security: only the service role key may set this field. An end user's
    JWT gets 403, so an end user's run can only read the knowledge bases
    configured on the orchestration's agents. An end user may continue only
    their own session of this orchestration; any other existing `session_id`
    answers 404.

    The run's answer (`complete.content`, the terminal `chunk`, the stored run
    and the history later turns replay) is the orchestration's output: for the
    supervisor strategy, the supervisor's final answer. `content_delta` events
    stream every agent's text as it is written, sub-agents' included.

    Every event from the engine names who produced it: `execution_id` and
    `depth`. `depth` 0 with `execution_id` equal to the `start` event's
    `run_id` is the orchestration's own agent (the supervisor). A sub-agent's
    events have `depth` 1 or more, `agent_name`, `agent_id` (its `agents.id`)
    and the `execution_id` its `delegation_started` event names as
    `child_execution_id`. The supervisor's own events carry no `agent_id` or
    `agent_name`. When present, `agent_id` names the agent that emitted the
    event, never the one it delegates to: on `delegation_started` and
    `delegation_completed` the agent delegated to is `child_agent_id`.
    `content_delta` events carry their `step`, so a client can tell the
    supervisor's final step from prose in a step that ended in a delegation.

    A run that ends without an answer keeps the last partial answer instead
    of "". Under the supervisor strategy that is the supervisor's own last
    text, for a failed run and for a completed one whose final step wrote
    nothing; a sub-agent's text is never used. Under the other strategies it
    is the partial text of the agent whose stream broke, for a failed run
    only. A failed run still reports `status: "failed"` and its `error`, and
    is not replayed as history. An answer a PreResponse hook edited or
    blocked, or one withheld for holding tool-call markup, stays as the
    engine returned it.

    A sub-agent runs with its own guardrails, as it does alone: the input
    rules of its tools and its hooks. Their `hook_result` events carry the
    sub-agent's `agent_id` and `agent_name`. A sub-agent's PreResponse hook
    edits the answer the supervisor reads from it, not the run's answer.
    `approval` hooks are the exception: an orchestration run has no approve
    endpoint, so a sub-agent's approval hooks are not applied and the tool
    call runs.

    `citations_enabled` (optional boolean, default false; any caller): the run
    collects citations as an agent run with citations does. Each sub-agent is
    told to cite what it uses. Every unit a sub-agent's tools show gets one
    run-wide key (`citation_registered` events); the answer's markers flag the
    units it cites, markers naming no unit are removed (from the terminal
    `chunk` too), and `complete` carries the cited units as `citations`. All
    units are stored with the run; GET /runs/<run_id> returns them as
    `citation_units` and the session's messages carry each answer's cited
    units as `citations`, in the agent run's shape plus `agent_id`,
    `agent_name` and `execution_id`: the sub-agent whose tool call showed the
    unit and that agent's execution (the `child_execution_id` of its
    `delegation_started` event and the `run_id` of its entry in
    `child_runs`). `call_id` is unique only within one execution. A page unit
    (page citation granularity) shown by several sub-agents names the first.

    How markers reach the answer depends on the strategy. Supervisor: the
    supervisor is told to keep the markers of the answers it uses, exactly as
    written. Sequential: the answer is the last agent's own. Parallel with two
    or more agents: the answer is written by the engine's merging agent, whose
    prompt is fixed and carries no such instruction, so it may drop markers.
    Under every strategy a marker counts only if a sub-agent's answer carried
    it: one the supervisor or the merging agent invents or renumbers to a key
    no sub-agent used is removed. A marker renumbered to a key another
    sub-agent did use cannot be told from a kept one. Later turns replay
    earlier answers without their markers, since every run numbers its units
    from 1.
    """
    data = request.get_json()
    message = data.get("message")
    if not message:
        return jsonify({"error": "message is required"}), 400
    citations_enabled = data.get("citations_enabled", False)
    if not isinstance(citations_enabled, bool):
        return jsonify({"error": "citations_enabled must be a boolean"}), 400

    session_id = data.get("session_id")
    shape_error = session_id_error(session_id)
    if shape_error:
        return jsonify({"error": shape_error}), 400
    user_id = get_current_user_id()
    is_service_role = is_service_role_request()

    if not is_service_role:
        body_error = end_user_run_body_error(data)
        if body_error:
            return jsonify({"error": body_error}), 403
        if session_id and not _end_user_may_run_in_session(session_id, orch_id, user_id):
            return jsonify({"error": "Session not found"}), 404

    allowed_agent_ids = (
        _orchestration_agent_ids(orch_id) if _wants_agent_scoped_kbs(data) else set()
    )
    runtime_kb_configs, runtime_kb_error = validate_runtime_knowledge_bases(
        data, db.session, allowed_agent_ids=allowed_agent_ids
    )
    if runtime_kb_error:
        return jsonify({"error": runtime_kb_error}), 400

    # Pre-op balance check (free-tier hard cap) via the billing port. Done
    # outside the generator so 402/503 propagate as a normal HTTP error
    # response BEFORE the SSE stream begins. The no-op adapter makes this
    # inert in OSS/unit-test/local-dev builds.
    billing.check_balance(estimated_cost=_ORCHESTRATION_RUN_ESTIMATED_COST)

    # Fail fast when the orchestrator model has neither a project BYOK key nor
    # a platform env key. Done outside the SSE generator so 400 propagates as
    # a normal HTTP error response (not as a stream event). Mirrors the
    # generator's own model lookup precedence (orchestrator_config.model >
    # settings.model > default).
    orch_row = db.session.get(OrchestrationModel, orch_id)
    if orch_row is not None:
        raw_settings = orch_row.settings or {}
        orch_config = raw_settings.get("orchestrator_config") or orch_row.orchestrator_config or {}
        orchestrator_model_to_check = (
            orch_config.get("model") or raw_settings.get("model") or "gpt-5.4"
        )
        check_model_available(orchestrator_model_to_check)

        # Also validate every sub-agent's model. Sub-agents are invoked
        # internally (not via HTTP), so they bypass run_agent's own gate —
        # without this loop, a BYOK-only sub-agent surfaces its missing key
        # mid-delegation rather than at run entry.
        for sub_agent_model in _load_sub_agent_models(orch_id):
            check_model_available(sub_agent_model)

    # The run's gate slot and liveness record last until the orchestration
    # worker ends, which after a client disconnect is later than the response.
    run_life = RunLifetime(current_slot())

    def generate_sse():
        run_id = None
        abort_event = threading.Event()
        event_queue = queue.Queue()

        # Streaming flag + content buffer + delta counter — initialized once at
        # request entry. The buffer accumulates every ``content_delta`` of the
        # run, the supervisor's and its sub-agents', for the completion log
        # line only: the run's answer is the orchestration's output content
        # (see below). ``events_for_db`` is declared here too so the outer
        # failure handler can pass it to ``update_orchestration_run``.
        streaming_enabled = os.getenv("AGENT_LLM_STREAMING_ENABLED", "true").lower() == "true"
        content_buffer = ""
        delta_count = 0
        events_for_db: list[dict] = []
        partial_answer = _PartialAnswer()
        started_at_monotonic = time.monotonic()

        try:
            from agentic.execution.context import ExecutionContext

            from ..services.hook_loader import load_hooks_for_orchestration
            from ..services.orchestration import (
                build_orchestration,
                create_orchestration_run,
                get_or_create_orchestration_session,
                update_orchestration_run,
            )

            orch_row, orchestration = build_orchestration(
                orch_id,
                runtime_kb_configs=runtime_kb_configs or None,
                caller=ToolCaller.from_request(),
                citations_enabled=citations_enabled,
            )

            hooks = load_hooks_for_orchestration(orch_id)

            # An end user's bind re-checks the session's owner itself: the
            # view's check is not a lock, and another user can create this
            # session_id while the orchestration is being built.
            db_session_uuid, actual_session_id, is_new = get_or_create_orchestration_session(
                orchestration_id=orch_id,
                session_id=session_id,
                user_id=user_id,
                end_user_id=None if is_service_role else user_id,
            )

            # Load chat history from prior completed runs in this session
            history: list[dict] = []
            if not is_new:
                prior_runs = (
                    OrchestrationRunModel.query.filter_by(session_id=db_session_uuid)
                    .filter(OrchestrationRunModel.status == "completed")
                    .order_by(OrchestrationRunModel.created_at.asc())
                    .all()
                )
                for prior_run in prior_runs:
                    if prior_run.input_messages:
                        msgs = (
                            prior_run.input_messages
                            if isinstance(prior_run.input_messages, list)
                            else [prior_run.input_messages]
                        )
                        for msg in msgs:
                            if isinstance(msg, dict):
                                history.append(
                                    {
                                        "role": msg.get("role", "user"),
                                        "content": msg.get("content", ""),
                                    }
                                )
                    if prior_run.content:
                        # Without its citation markers, as the agent route
                        # replays history: every run numbers its units from 1,
                        # so a marker of an earlier turn would name a
                        # different unit of this one, and the supervisor is
                        # told to keep markers as written.
                        history.append(
                            {
                                "role": "assistant",
                                "content": strip_citation_markers(prior_run.content),
                            }
                        )

            # Compute reasoning_requested for the orchestrator agent so the FE
            # ReasoningPill renders. Mirrors the agents-route precheck pattern
            # (effort set + model supports reasoning); the agents route can
            # reuse the constructed Agent's _resolved_effort_for, but here the
            # orchestrator Agent isn't built until inside the worker thread, so
            # we run the same litellm.supports_reasoning probe inline. We
            # compute this BEFORE create_orchestration_run so the row is
            # persisted with the flag — the messages endpoint reads it back on
            # replay (post-refresh) to render the pill on historical runs.
            orchestrator_effort = (orchestration.orchestrator_config or {}).get("reasoning_effort")
            orchestrator_model = (
                (orchestration.orchestrator_config or {}).get("model")
                or (orchestration.settings or {}).get("model")
                or "gpt-5.4"
            )
            reasoning_requested_flag = False
            if orchestrator_effort:
                try:
                    reasoning_requested_flag = bool(
                        litellm.supports_reasoning(model=orchestrator_model)
                    )
                except Exception:
                    reasoning_requested_flag = False

            db_run_uuid, run_id = create_orchestration_run(
                session_uuid=db_session_uuid,
                orchestration_id=orch_id,
                message=message,
                reasoning_requested=reasoning_requested_flag,
            )
            db.session.commit()
            # Alive while this record exists: the stale-run cleanup skips it.
            run_life.mark_live(run_id)
            start_event = {
                "event": "start",
                "run_id": run_id,
                "session_id": actual_session_id,
                "reasoning_requested": reasoning_requested_flag,
            }
            yield f"data: {json.dumps(start_event)}\n\n"

            # One citation registry per run, shared by every sub-agent, so
            # each unit's key is unique in the run and a marker the
            # supervisor keeps from a sub-agent's answer names one unit.
            citation_registry = (
                CitationRegistry(on_register=event_queue.put) if citations_enabled else None
            )

            def on_event(e):
                # Tool handlers read the call id they run under to key their
                # citation units, as on the agent route.
                track_tool_call_id(e)
                event_queue.put(e)

            context = ExecutionContext(
                execution_id=run_id,
                session_id=actual_session_id,
                user_id=user_id,
                orchestration_run_id=db_run_uuid,
                on_event=on_event,
                abort_signal=abort_event,
            )

            # Capture app object before entering threads (current_app proxy is not safe across threads)
            app_for_threads = current_app._get_current_object()

            # Build persistence callback for delegated agent runs.
            # Called by DelegateTool / SequentialEngine / ParallelEngine after each sub-agent run.
            _status_map = {
                ExecutionStatus.COMPLETED: AgentRunStatus.COMPLETED,
                ExecutionStatus.FAILED: AgentRunStatus.FAILED,
                ExecutionStatus.CANCELLED: AgentRunStatus.FAILED,
            }

            # Every sub-agent's answer, as the supervisor (or the next agent,
            # or the merging agent) read it: the citation markers the run's
            # answer may pass on are the ones these carry.
            sub_agent_answers: list[str] = []

            def _persist_delegate_run(payload: dict) -> None:
                from flask import has_app_context

                if isinstance(payload.get("content"), str):
                    sub_agent_answers.append(payload["content"])

                from .agents import extract_reasoning_steps

                def _do_persist() -> None:
                    mapped_status = _status_map.get(payload.get("status"), AgentRunStatus.FAILED)
                    messages = payload.get("messages") or []
                    reasoning = extract_reasoning_steps(messages) if messages else None
                    # Fall back to the known orch run uuid if the engine/tool hook
                    # didn't propagate context.orchestration_run_id. Prevents child
                    # agent_runs from being orphaned (parent FK NULL) when a future
                    # code path forgets to thread the context through.
                    parent_orch_id = payload.get("orchestration_run_id") or db_run_uuid
                    try:
                        persist_agent_run(
                            db_session=db.session,
                            run_id=payload.get("child_execution_id")
                            or f"delegate_{_uuid.uuid4().hex[:12]}",
                            status=mapped_status,
                            input_messages=[{"role": "user", "content": payload.get("task") or ""}],
                            output_messages=[
                                Message(
                                    role="assistant",
                                    content=payload.get("content") or "",
                                ).model_dump(exclude_none=True)
                            ],
                            content=payload.get("content"),
                            usage=payload.get("usage"),
                            error=payload.get("error"),
                            started_at=payload.get("started_at"),
                            completed_at=payload.get("completed_at"),
                            steps=payload.get("steps"),
                            events=payload.get("events"),
                            tool_calls=payload.get("tool_calls"),
                            reasoning_steps=reasoning,
                            parent_orchestration_run_id=parent_orch_id,
                            # agent_id is threaded from services/orchestration.py
                            # → OrchestrationEntity → DelegateTool →
                            # on_run_complete payload. Without this, the
                            # delegate path passes db_session_uuid=None and
                            # _resolve_agent_identity early-returns, persisting
                            # agent_id NULL on every child agent_run.
                            agent_id=payload.get("agent_id"),
                            model=payload.get("model"),
                        )
                        db.session.commit()
                    except Exception:
                        db.session.rollback()
                        logger.exception(
                            "Failed to persist delegate agent_run for orch %s; continuing",
                            parent_orch_id,
                        )

                if has_app_context():
                    _do_persist()
                else:
                    with app_for_threads.app_context():
                        _do_persist()

            # Run orchestration in background thread so we can yield events in real-time
            result_holder: list = []
            error_holder: list = []

            def run_orchestration():
                # ContextVar values don't propagate across raw threading.Thread
                # boundaries. Bind orchestration run_id here so wrapped tool
                # handlers fired in sub-agent ReAct loops derive deterministic
                # idempotency keys instead of falling back to uuid4. Spec
                # line 132: retry must collide on UNIQUE(org_id, idem_key).
                _orch_run_id_token = set_run_id(run_id)
                _citation_registry_token = citation_registry_var.set(citation_registry)
                try:
                    with billing.llm_call_scope():
                        output = orchestration.run(
                            input=message,
                            context=context,
                            history=history if history else None,
                            on_delegate_complete=_persist_delegate_run,
                            hooks=hooks if hooks else None,
                        )
                    result_holder.append(output)
                except Exception as e:
                    error_holder.append(e)
                finally:
                    citation_registry_var.reset(_citation_registry_token)
                    reset_run_id(_orch_run_id_token)
                    event_queue.put(None)  # sentinel to signal completion
                    worker_let_go()

            # Propagate Flask before_request contextvars (current_byok_providers,
            # byok_lookup_degraded, run_id_var, etc.) into the worker
            # thread. Raw threading.Thread does NOT inherit context — the
            # default frozenset() leaks through and BillingLogger's BYOK skip
            # at billing_litellm.py:137 reads as empty, charging every call
            # against AI-on-us even when the project has a valid BYOK key
            # registered. Caught during local v1.5 smoke test 2026-05-27:
            # 11 llm_call rows landed with non-zero unit_credits despite a
            # valid is_valid=true row in ai.ai_provider_keys for anthropic.
            # Same pattern as agentic.agent.agent + agentic.orchestration.
            # strategies which already use copy_context().run.
            _captured_ctx = contextvars.copy_context()
            # After a disconnect the worker runs on until it sees the abort
            # signal; it holds the gate slot and the liveness record until then.
            worker_let_go = run_life.carry_on()
            # Re-entered in the thread: the run-key scope (if any) outlives
            # the stream when the client disconnects.
            _run_orchestration_scoped = in_run_key_scope(run_orchestration)
            worker = threading.Thread(
                target=lambda: _captured_ctx.run(_run_orchestration_scoped), daemon=True
            )
            start_carried_on(worker, worker_let_go)

            # Yield events as they arrive (keeps the SSE stream alive).
            # Buffer-aware drain (β): content_delta accumulates into
            # content_buffer and is NOT persisted; reasoning_delta is forwarded
            # but NOT persisted; terminal events are persisted + forwarded.
            while True:
                try:
                    event = event_queue.get(timeout=30)
                except queue.Empty:
                    # Send SSE comment as keepalive to prevent proxy timeout
                    yield ": keepalive\n\n"
                    continue
                if event is None:  # sentinel — orchestration finished
                    break

                event_type = event.get("type")
                partial_answer.feed(event)

                # β: capture content_delta into the buffer
                if event_type == "content_delta":
                    content_buffer += event.get("delta", "")
                    delta_count += 1
                    yield f"data: {json.dumps({'event': event_type, **event})}\n\n"
                    continue

                # reasoning_delta: forwarded only, NOT persisted
                if event_type == "reasoning_delta":
                    delta_count += 1
                    yield f"data: {json.dumps({'event': event_type, **event})}\n\n"
                    continue

                # citation_registered: forwarded only; every unit is stored at
                # the end of the run. As on the agent route, concurrent tool
                # calls interleave these, and they carry no seq/ts.
                if event_type == "citation_registered":
                    yield f"data: {json.dumps({'event': event_type, **event})}\n\n"
                    continue

                # Terminal events: persist + forward
                events_for_db.append(event)
                yield f"data: {json.dumps({'event': event.get('type', 'event'), **event})}\n\n"

            worker.join(timeout=5)

            # Handle errors from the worker thread
            if error_holder:
                raise error_holder[0]

            if not result_holder:
                raise RuntimeError("Orchestration thread finished without producing a result")

            output = result_holder[0]

            # The run's answer is the orchestration's output content: for the
            # supervisor strategy, the supervisor's final answer (its last
            # step), already cleaned by agentic's final-answer rule and edited
            # by any PreResponse hook. The stream also carried every
            # sub-agent's deltas and the supervisor's prose of steps that
            # ended in a delegation; none of that is the answer. The terminal
            # chunk corrects a client that joined every delta, and the stored
            # run, which later turns replay as history, holds the answer alone.
            final_content = output.content
            if streaming_enabled:
                answer_edited = _preresponse_edited(
                    events_for_db, supervised=orch_row.strategy == "supervisor"
                )
                if output.content is not None and answer_edited:
                    logger.warning(
                        "PreResponse hook edited a STREAMED orchestration answer "
                        "(run=%s); live clients saw pre-hook content before the "
                        "correction.",
                        run_id,
                    )
                if _final_answer_withheld(events_for_db):
                    logger.warning(
                        "agentic withheld a STREAMED answer in orchestration run %s; "
                        "live clients saw it before the correction.",
                        run_id,
                    )
                if not final_content:
                    # No answer: the run failed, or its final step wrote
                    # nothing. The terminal chunk and the stored run carry the
                    # last partial answer rather than "", which would wipe
                    # text the user was reading; see _PartialAnswer. Never
                    # when a PreResponse hook edited or blocked the answer or
                    # agentic withheld it: then no answer is the answer.
                    answer_removed = answer_edited or _final_answer_withheld(events_for_db)
                    final_content = (
                        ""
                        if answer_removed
                        else partial_answer.text(failed=not output.status.is_success())
                    )

            # M7 observability log — one line per terminal-of-run
            duration_ms = int((time.monotonic() - started_at_monotonic) * 1000)
            logger.info(
                "agent_stream_run completed run=%s status=%s deltas=%d streamed_bytes=%d duration_ms=%d",
                run_id,
                output.status.name,
                delta_count,
                len(content_buffer),
                duration_ms,
            )

            # Citations: every unit the run's sub-agents registered is stored;
            # the answer's markers decide which are flagged cited, and markers
            # naming no unit are removed from the answer. Done before the
            # terminal chunk, so the chunk, `complete` and the stored run
            # carry the same answer.
            citations_for_run: list[dict] = []
            citation_rows: list[dict] = []
            if citation_registry is not None and len(citation_registry):
                citation_map = citation_registry.citation_map()
                # Only sub-agents see units. The supervisor, and the parallel
                # strategy's merging agent, can only pass on a marker that a
                # sub-agent's answer carried; one that none carried was
                # invented or renumbered, and is removed like a marker naming
                # no unit instead of being attributed to whatever unit has
                # that key.
                passed_on: set[str] = set()
                for answer in sub_agent_answers:
                    _, carried = parse_citations_from_response(answer, citation_map)
                    passed_on.update(c["key"] for c in carried)
                citable = {key: unit for key, unit in citation_map.items() if key in passed_on}
                if final_content is not None:
                    final_content, used = parse_citations_from_response(final_content, citable)
                else:
                    used = []
                cited_keys = {c["key"] for c in used}
                citation_rows = [
                    {**_NO_EMITTER, **unit, "cited": unit["key"] in cited_keys}
                    for unit in citation_map.values()
                ]
                citations_for_run = [row for row in citation_rows if row["cited"]]

            # Terminal chunk
            # `is not None`, not truthiness: a PreResponse hook may redact the
            # answer to "" (withhold it entirely). Truthiness would skip the
            # correction chunk, leaving a streaming consumer with the raw
            # answer while the DB row and audit record say it was redacted.
            if final_content is not None:
                yield f"data: {json.dumps({'event': 'chunk', 'content': final_content})}\n\n"

            # Persist result (B1: content=final_content, M2 v3: events=events_for_db).
            # The supervisor's model lives on the OrchestrationOutput.coordination_metadata
            # dict (set by the SupervisorEngine); other strategies leave it empty, in
            # which case we fall back to the orchestration's configured model.
            run_status = "completed" if output.status.is_success() else "failed"
            supervisor_model = (
                (output.coordination_metadata or {}).get("model")
                or (orchestration.settings or {}).get("model")
                or (orch_row.settings or {}).get("model")
            )
            update_orchestration_run(
                run_id=run_id,
                status=run_status,
                content=final_content,
                events=events_for_db,
                usage=output.usage,
                error=output.error,
                model=supervisor_model,
            )
            db.session.commit()

            if citation_rows:
                # Citation storage must never fail a run that has completed.
                try:
                    persist_orchestration_citations(db.session, run_id, citation_rows)
                    db.session.commit()
                except Exception:
                    logger.exception("Could not store citations for orchestration run %s", run_id)
                    db.session.rollback()

            # Billing: post the orchestration_run dispatch fee only on
            # success — failed runs aren't charged. Delegated agent runs are
            # tracked via parent_orchestration_run_id but the dispatch fee for
            # those inner agents is intentionally NOT posted here. Their
            # internal atomic ops (tool calls, retrievals) are already billed
            # by Task 15 inside tool_registry / knowledge_search.
            if run_status == "completed":
                billing.charge(
                    action="orchestration_run",
                    quantity=1,
                    ref_type="orchestration_run",
                    ref_id=run_id,
                    idempotency_parts=(run_id,),
                    metadata={
                        "orchestration_id": str(orch_id),
                        "model": supervisor_model,
                    },
                )

            # Complete event — content from final_content (B1)
            complete_event = {
                "event": "complete",
                "run_id": run_id,
                "session_id": actual_session_id,
                "content": final_content,
                "status": run_status,
                "steps": output.steps,
                "usage": output.usage,
                # Surface the agent/orchestration's error message in the
                # complete envelope so clients that only read `complete`
                # still see what went wrong (the dedicated `event=error`
                # only fires on outer exceptions, not on handled-and-stored
                # failures from a downstream LLM rejection).
                "error": output.error if run_status == "failed" else None,
            }
            if citations_for_run:
                complete_event["citations"] = citations_for_run
            yield f"data: {json.dumps(complete_event)}\n\n"

        except GeneratorExit:
            abort_event.set()
            logger.info(
                "Client disconnected during orchestration run %s",
                run_id or "?",
            )
            return

        except (ProviderKeyDecryptDropped, ProviderKeyMissing) as e:
            # Same actionable error contract as routes/agents.py 400 response
            # (issue #246). Run isn't persisted because the typed exception is
            # raised by build_orchestration BEFORE create_orchestration_run,
            # so run_id is still None. ProviderKeyMissing: a Berget/Lyceum
            # model with no key at all (the entry checks normally catch it
            # first).
            logger.warning("Orchestration aborted: %s (%s)", e.code, e.provider)
            err_payload = {
                "event": "error",
                "error": str(e),
                "code": e.code,
                "provider": e.provider,
            }
            yield f"data: {json.dumps(err_payload)}\n\n"
            return

        except SessionNotAccessible:
            # Another user's session, created after the view's check passed.
            # The run was never created, and nothing is saved into it.
            db.session.rollback()
            yield f"data: {json.dumps({'event': 'error', 'error': 'Session not found'})}\n\n"
            return

        except Exception as e:
            logger.exception("Orchestration run failed")
            error_msg = str(e)
            try:
                if run_id is not None:
                    from ..services.orchestration import update_orchestration_run

                    # M2 v3: persist events_for_db on failure too — synthetic
                    # terminal chunk/reasoning events emitted before the error
                    # must reach the events JSONB column.
                    update_orchestration_run(
                        run_id=run_id,
                        status="failed",
                        error=error_msg,
                        events=events_for_db,
                    )
                    db.session.commit()
            except Exception:
                logger.exception("Failed to persist orchestration error")
            yield f"data: {json.dumps({'event': 'error', 'error': error_msg})}\n\n"
        finally:
            run_life.end()

    return Response(stream_with_context(generate_sse()), mimetype="text/event-stream")


@orchestrations_bp.route("/runs/<run_id>", methods=["GET"])
@require_user_auth
def get_orchestration_run(run_id: str):
    """Get orchestration run status, events, and child runs.

    An end user sees a run only when it belongs to an orchestration session
    they own; service-role bypasses the check.
    """
    run = OrchestrationRunModel.query.filter_by(run_id=run_id).first()
    if not run:
        return jsonify({"error": "Run not found"}), 404

    if not is_service_role_request():
        session = (
            OrchestrationSessionModel.query.filter_by(id=run.session_id).first()
            if run.session_id
            else None
        )
        if (
            session is None
            or session.user_id is None
            or str(session.user_id) != get_current_user_id()
        ):
            # Same shape as not-found, so existence does not leak.
            return jsonify({"error": "Run not found"}), 404

    # Get child agent runs
    child_runs = AgentRun.query.filter_by(parent_orchestration_run_id=str(run.id)).all()

    # Hydrate tool_calls (with full multimodal results) for each delegated
    # agent_run. tool_call_events.agent_run_id references ai.agent_runs only,
    # so we look up by the child runs' UUIDs. The orchestration_run row
    # itself never has rows in tool_call_events. Without this the UI falls
    # back to the truncated `result_preview` in the streamed events, which
    # renders multimodal payloads as the literal "[multimodal content]".
    child_run_uuids = [str(cr.id) for cr in child_runs]
    tool_calls_by_run = _load_tool_calls_for_runs(db.session, child_run_uuids)

    # Every citation unit the run registered, cited or not, in the shape of an
    # agent run's citation_units. null (not []) when they could not be loaded.
    try:
        citation_units = fetch_citations_for_runs(
            db.session, [str(run.id)], include_uncited=True, owner_column="orchestration_run_id"
        ).get(str(run.id), [])
    except Exception:
        logger.warning("Could not load citation units for run %s", run_id, exc_info=True)
        db.session.rollback()
        citation_units = None

    return jsonify(
        {
            "run_id": run.run_id,
            "orchestration_id": (str(run.orchestration_id) if run.orchestration_id else None),
            "status": run.status,
            "content": run.content,
            "events": run.events,
            "usage": run.usage,
            "model": run.model,
            "error": run.error,
            "started_at": (run.started_at.isoformat() if run.started_at else None),
            "completed_at": (run.completed_at.isoformat() if run.completed_at else None),
            "citation_units": citation_units,
            # Which providers this run used its caller's own key for; never a key.
            "caller_key_providers": run.caller_key_providers,
            "child_runs": [
                {
                    "run_id": cr.run_id,
                    "status": cr.status,
                    "steps": cr.steps,
                    "content": cr.content,
                    "events": cr.events,
                    # Resolve image_ref blocks to inline base64 data URLs so
                    # the browser can render them without a separate signed-URL
                    # fetch — same treatment as sessions.get_runs.
                    "tool_calls": resolve_tool_call_image_refs(
                        tool_calls_by_run.get(str(cr.id), [])
                    ),
                    "usage": cr.usage,
                    "model": cr.model,
                }
                for cr in child_runs
            ],
        }
    )
