"""Run-wide citation registry for agent runs.

Every unit a run can cite gets the next integer key, starting at 1. A unit is
a knowledge-base chunk, an item inside a tool's JSON result, or a whole tool
result. Keys are not deduplicated, so a key the model writes names exactly one
unit the run can cite. The one exception is a page unit (``register_page``):
one PDF page of one source has one key per run, however often it is shown.

A run that continues a session also starts from the units the session's
earlier answers cited (``carried``), under the keys those answers cite them
by, so a run that revises such an answer keeps its markers. Its own units
are numbered after every key the session has used (``base``), and a carried
page keeps its key. A unit shown again is a new unit with a new key, like any
unit shown twice; a carried page is the exception.

The registry is bound to the run through ``citation_registry_var``, and tool
handlers read it when they are called. The agent loop runs concurrency-safe
tools on a thread pool, submitting each through
``contextvars.copy_context().run``. That copy is shallow, so every worker sees
the same registry object, and keys are assigned under the registry's lock.

An orchestration run shares one registry between its sub-agents. Each
sub-agent's tools run under ``citation_emitter_var`` (see ``emitting_as``),
and a unit registered there records which agent and which execution showed
it; in an agent run nothing sets the variable and units carry no emitter.
"""

from __future__ import annotations

import contextvars
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from agentic.knowledge.models import RetrievedItem

from .citations import TEXT_EXCERPT_MAX_LEN

KIND_KB_CHUNK = "kb_chunk"
KIND_TOOL_ITEM = "tool_item"
KIND_TOOL_CALL = "tool_call"
_KINDS = frozenset({KIND_KB_CHUNK, KIND_TOOL_ITEM, KIND_TOOL_CALL})


@dataclass(frozen=True)
class CitationUnit:
    kind: str
    tool_name: str | None = None
    call_id: str | None = None
    title: str | None = None
    url: str | None = None
    item_id: str | None = None
    source_id: str | None = None
    source_name: str = ""
    knowledge_base_id: str | None = None
    text_excerpt: str = ""
    meta: dict[str, Any] = field(default_factory=dict)
    # Who showed the unit, in an orchestration run: filled in by the registry
    # from ``citation_emitter_var`` when the unit is registered.
    emitter: CitationEmitter | None = None

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ValueError(f"unknown citation kind: {self.kind!r}")


@dataclass(frozen=True)
class CitationEmitter:
    """The sub-agent whose tool call registered a unit.

    ``execution_id`` is the id of that sub-agent's execution: the
    ``child_execution_id`` of its ``delegation_started`` event and the
    ``run_id`` of its stored agent run. ``call_id`` values are only unique
    within one execution, so the pair places a unit in the run's trace.
    """

    agent_id: str | None
    agent_name: str | None
    execution_id: str | None

    def as_fields(self) -> dict[str, str | None]:
        return {
            "agent_id": self.agent_id,
            "agent_name": self.agent_name,
            "execution_id": self.execution_id,
        }


class CitationRegistry:
    """Assigns run-wide citation keys. Thread-safe."""

    def __init__(
        self,
        on_register: Callable[[dict[str, Any]], None] | None = None,
        carried: Mapping[int, CitationUnit] | None = None,
        base: int = 0,
    ) -> None:
        self._lock = threading.Lock()
        # Units an earlier run of the session cited, by their keys. They are
        # not announced: this run did not show them.
        self._carried: dict[int, CitationUnit] = dict(sorted((carried or {}).items()))
        # The run's own keys follow every key the session has used.
        self._base = max(base, max(self._carried, default=0))
        self._units: list[CitationUnit] = []
        self._page_keys: dict[tuple[str | None, int], int] = {
            (unit.source_id, unit.meta["page"]): key
            for key, unit in self._carried.items()
            if _is_page_unit(unit)
        }
        self._on_register = on_register

    @property
    def carried_keys(self) -> frozenset[int]:
        """The keys of the units carried over from the session's earlier runs."""
        return frozenset(self._carried)

    def register(self, unit: CitationUnit) -> int:
        return self.register_many([unit])[0]

    def register_page(self, unit: CitationUnit) -> int:
        """Key of one PDF page of one source (``unit.meta["page"]``).

        The first unit registered for a (``source_id``, page) pair gets the
        next key; any later one for the same pair returns that key and is not
        stored, so a page shown again in the run (by another hit or another
        search) keeps the key the model already saw. In an orchestration run
        the page's unit therefore names the first sub-agent that showed it.
        """
        page = (unit.meta or {}).get("page")
        if not isinstance(page, int) or isinstance(page, bool):
            raise TypeError("a page unit needs an integer meta['page']")
        pair = (unit.source_id, page)
        unit = _with_emitter(unit)
        with self._lock:
            existing = self._page_keys.get(pair)
            if existing is not None:
                return existing
            self._units.append(unit)
            key = self._base + len(self._units)
            self._page_keys[pair] = key
        self._announce([(key, unit)])
        return key

    def register_many(self, units: Iterable[CitationUnit]) -> list[int]:
        """Register units in order; their keys are contiguous.

        ``on_register`` runs after the lock is released, once per unit in this
        batch's key order. Batches from concurrent tool calls interleave, so
        ``citation_registered`` events are not guaranteed to arrive in key
        order across calls, and they carry no ``seq``/``ts``. Consumers must
        index units by ``key``.
        """
        batch = [_with_emitter(unit) for unit in units]
        with self._lock:
            first = self._base + len(self._units) + 1
            self._units.extend(batch)
        keys = list(range(first, first + len(batch)))
        self._announce(zip(keys, batch))
        return keys

    def _announce(self, registered: Iterable[tuple[int, CitationUnit]]) -> None:
        if self._on_register is None:
            return
        for key, unit in registered:
            event = {
                "type": "citation_registered",
                "key": key,
                "kind": unit.kind,
                "tool_name": unit.tool_name,
                "title": unit.title,
                "url": unit.url,
            }
            if (unit.meta or {}).get("citation_granularity") == "page":
                # Every page of a document has the same title.
                event["page"] = unit.meta.get("page")
            if unit.emitter is not None:
                event.update(unit.emitter.as_fields())
            self._on_register(event)

    def __len__(self) -> int:
        with self._lock:
            return len(self._carried) + len(self._units)

    def citation_map(self) -> dict[str, dict[str, Any]]:
        """Every unit the run can cite, carried ones first, keyed "1", "2", ...
        like ``build_citation_map``.

        A unit registered by an orchestration's sub-agent also carries
        ``agent_id``, ``agent_name`` and ``execution_id``; an agent run's
        units do not have these keys.
        """
        with self._lock:
            numbered = list(self._carried.items()) + [
                (self._base + i, unit) for i, unit in enumerate(self._units, start=1)
            ]
        return {
            str(key): {
                "key": str(key),
                "kind": unit.kind,
                "tool_name": unit.tool_name,
                "call_id": unit.call_id,
                "title": unit.title,
                "url": unit.url,
                "item_id": unit.item_id,
                "source_id": unit.source_id,
                "source_name": unit.source_name,
                "knowledge_base_id": unit.knowledge_base_id,
                "text_excerpt": unit.text_excerpt,
                "meta": unit.meta,
                **(unit.emitter.as_fields() if unit.emitter is not None else {}),
            }
            for key, unit in numbered
        }


citation_registry_var: contextvars.ContextVar[CitationRegistry | None] = contextvars.ContextVar(
    "citation_registry", default=None
)
current_tool_call_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "current_tool_call_id", default=None
)
citation_emitter_var: contextvars.ContextVar[CitationEmitter | None] = contextvars.ContextVar(
    "citation_emitter", default=None
)


def _is_page_unit(unit: CitationUnit) -> bool:
    """A unit ``register_page`` made: one PDF page of one source."""
    meta = unit.meta or {}
    page = meta.get("page")
    return (
        unit.kind == KIND_KB_CHUNK
        and unit.source_id is not None
        and meta.get("citation_granularity") == "page"
        and isinstance(page, int)
        and not isinstance(page, bool)
    )


def _with_emitter(unit: CitationUnit) -> CitationUnit:
    """``unit`` naming the sub-agent whose tool call is registering it."""
    emitter = citation_emitter_var.get()
    if emitter is None or unit.emitter is not None:
        return unit
    return replace(unit, emitter=emitter)


def emitting_as(tools: dict[str, Any], *, agent_id: str | None, agent_name: str | None) -> None:
    """Make every unit these tools register name the agent they belong to.

    ``tools`` are one sub-agent's own tool objects (built per agent, never
    shared). Each ``execute`` is wrapped to bind ``citation_emitter_var`` for
    the call, in the context the tool runs in: the agent loop's own, or the
    per-call copy for a concurrent call. The execution id is read from the
    context the engine passes the tool, which is the sub-agent's own.
    """
    for tool in tools.values():
        _bind_emitter(tool, agent_id, agent_name)


def _bind_emitter(tool: Any, agent_id: str | None, agent_name: str | None) -> None:
    inner_execute = tool.execute

    def emitting_execute(arguments, context):
        token = citation_emitter_var.set(
            CitationEmitter(
                agent_id=agent_id,
                agent_name=agent_name,
                execution_id=getattr(context, "execution_id", None),
            )
        )
        try:
            return inner_execute(arguments, context)
        finally:
            citation_emitter_var.reset(token)

    tool.execute = emitting_execute


def get_citation_registry() -> CitationRegistry | None:
    return citation_registry_var.get()


def get_current_tool_call_id() -> str | None:
    return current_tool_call_id_var.get()


def track_tool_call_id(event: dict[str, Any]) -> None:
    """Record the id of the tool call the agent loop is about to execute.

    The loop emits a ``tool_call`` event and then runs the tool, synchronously,
    in the same context: the per-call context copy for a concurrent call, or
    the loop's own context for an exclusive one. Setting the variable from the
    event callback therefore makes the id visible to that tool's handler, and
    to no other call's.
    """
    if event.get("type") == "tool_call":
        current_tool_call_id_var.set(event.get("call_id"))


def kb_chunk_unit_from_item(
    item: RetrievedItem, *, tool_name: str | None, call_id: str | None
) -> CitationUnit:
    meta = dict(item.meta or {})
    source_name = meta.get("source_name") or ""
    return CitationUnit(
        kind=KIND_KB_CHUNK,
        tool_name=tool_name,
        call_id=call_id,
        title=source_name or meta.get("doc_name") or None,
        item_id=item.item_id or None,
        source_id=item.source_id,
        source_name=source_name,
        knowledge_base_id=item.knowledge_base_id,
        text_excerpt=(item.text or "")[:TEXT_EXCERPT_MAX_LEN],
        meta=meta,
    )


def kb_page_unit_from_item(
    item: RetrievedItem,
    page: int,
    page_text: str | None,
    *,
    tool_name: str | None,
    call_id: str | None,
) -> CitationUnit:
    """A unit for one PDF page of a retrieved item (page citation granularity).

    Like ``kb_chunk_unit_from_item``, with ``meta`` narrowed to the one page
    and marked ``citation_granularity: "page"``. The excerpt is the start of
    that page's own text when it is known, else of the item's text.
    """
    base = kb_chunk_unit_from_item(item, tool_name=tool_name, call_id=call_id)
    meta = {
        **base.meta,
        "page": page,
        "pages": [page],
        "start_page": page,
        "end_page": page,
        "citation_granularity": "page",
    }
    excerpt = page_text[:TEXT_EXCERPT_MAX_LEN] if page_text else base.text_excerpt
    return replace(base, meta=meta, text_excerpt=excerpt)


def kb_chunk_unit_from_context(entry: dict[str, Any]) -> CitationUnit:
    """A unit for one pre-fetched retrieved_context entry (not a tool call)."""
    meta = entry.get("meta") or {}
    source_name = entry.get("source_name") or meta.get("source_name") or ""
    return CitationUnit(
        kind=KIND_KB_CHUNK,
        title=source_name or None,
        item_id=entry.get("id"),
        source_id=entry.get("source_id"),
        source_name=source_name,
        knowledge_base_id=entry.get("knowledge_base_id"),
        text_excerpt=(entry.get("text") or "")[:TEXT_EXCERPT_MAX_LEN],
        meta=meta,
    )


def seed_registry_from_retrieved_context(
    registry: CitationRegistry, retrieved_context: list[dict[str, Any]] | None
) -> list[int]:
    """Register pre-fetched context first, in list order.

    Pre-fetched context is formatted with labels [1]..[k] in this order, so
    the labels become valid run-wide keys and tool results continue from k+1.
    """
    entries = [
        entry
        for entry in retrieved_context or []
        if isinstance(entry, dict) and entry.get("_type") != "retrieval_diagnostics"
    ]
    return registry.register_many(kb_chunk_unit_from_context(entry) for entry in entries)
