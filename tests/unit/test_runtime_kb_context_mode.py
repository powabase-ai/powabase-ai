"""A runtime knowledge base entry can pick text or image delivery for one run.

``execute_retrieval`` decides per knowledge base whether hits reach the model
as text or as page images, from the KB's stored ``retrieval_config``. A
runtime entry's ``context_mode`` overrides that stored value, for that run
only, whether the search covers one KB or several.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from agentic.knowledge.models import RetrievedItem

from agentic_project_service.services import context_handler as ch

KB_IMG = "3f2504e0-4f89-11d3-9a0c-0305e82c3301"
KB_TXT = "3f2504e0-4f89-11d3-9a0c-0305e82c3302"
SRC = {KB_IMG: "src-img", KB_TXT: "src-txt"}


@pytest.fixture
def run(monkeypatch):
    """Run execute_retrieval over stored-mode KBs; return the formatted context."""
    settings = {
        "KB_DEFAULT_TOP_K": 5,
        "KB_DEFAULT_MAX_CONTEXT_TOKENS": 4000,
        "DEFAULT_IMAGE_DELIVERY": "base64",
    }
    monkeypatch.setattr(ch, "get_setting", lambda key: settings.get(key, 5))
    monkeypatch.setattr(
        ch,
        "search_knowledge_base",
        lambda **kw: [
            RetrievedItem(
                item_id=f"c-{kw['knowledge_base_id']}",
                text=f"text of {kw['knowledge_base_id']}",
                score=0.9,
                source_id=SRC[kw["knowledge_base_id"]],
                knowledge_base_id=kw["knowledge_base_id"],
                meta={"pages": [1]},
            )
        ],
    )
    monkeypatch.setattr(
        ch,
        "_resolve_page_images",
        lambda db, items, delivery_mode: {
            i.source_id: [{"page": 1, "content": "b64", "format": "png"}] for i in items
        },
    )

    def go(configs, stored):
        session = MagicMock()
        session.execute.return_value.fetchall.return_value = [
            (kb, kb, {}, {"context_mode": mode}) for kb, mode in stored.items()
        ]
        session.execute.return_value.fetchone.return_value = None
        out = ch.execute_retrieval(db_session=session, query="q", knowledge_base_configs=configs)
        return out["formatted_context"]

    return go


def _images(context):
    if isinstance(context, str):
        return []
    return [b for b in context if b.get("type") == "image_url"]


def _runtime(kb, mode=None):
    """A config as the runtime-KB tool build emits it."""
    cfg = {"id": kb, "runtime": True}
    if mode is not None:
        cfg[ch.RUNTIME_CONTEXT_MODE_KEY] = mode
    return cfg


def test_image_kb_with_runtime_text_yields_text_only(run):
    ctx = run([_runtime(KB_IMG, "text")], {KB_IMG: "image"})
    assert isinstance(ctx, str) and "text of " + KB_IMG in ctx


def test_image_kb_at_runtime_without_the_key_still_yields_images(run):
    ctx = run([_runtime(KB_IMG)], {KB_IMG: "image"})
    assert len(_images(ctx)) == 1


def test_text_kb_with_runtime_image_yields_images(run):
    ctx = run([_runtime(KB_TXT, "image")], {KB_TXT: "text"})
    assert len(_images(ctx)) == 1


def test_override_holds_when_the_tool_covers_several_kbs(run):
    stored = {KB_IMG: "image", KB_TXT: "image"}
    ctx = run([_runtime(KB_IMG, "text"), _runtime(KB_TXT)], stored)
    images = _images(ctx)
    assert len(images) == 1  # only the KB that was not overridden
    assert "text of " + KB_IMG in str(ctx)


def test_override_leaves_attached_kbs_alone(run):
    stored = {KB_IMG: "image", KB_TXT: "image"}
    attached = {"id": KB_TXT}  # no "runtime" marker
    ctx = run([_runtime(KB_IMG, "text"), attached], stored)
    assert len(_images(ctx)) == 1


def test_a_context_mode_on_a_non_runtime_config_is_ignored(run):
    ctx = run([{"id": KB_IMG, "context_mode": "text"}], {KB_IMG: "image"})
    assert len(_images(ctx)) == 1


def test_a_caller_supplied_runtime_marker_does_not_override(run):
    """A preload entry cannot set the override: only the validator's key counts."""
    forged = {"id": KB_IMG, "runtime": True, "context_mode": "text"}
    ctx = run([forged], {KB_IMG: "image"})
    assert len(_images(ctx)) == 1


def test_strip_removes_the_reserved_key_from_caller_input():
    entries = [{"id": KB_IMG, ch.RUNTIME_CONTEXT_MODE_KEY: "text", "top_k": 3}]
    assert ch.strip_reserved_kb_keys(entries) == [{"id": KB_IMG, "top_k": 3}]
    assert ch.RUNTIME_CONTEXT_MODE_KEY in entries[0]  # input is not mutated


def test_strip_tolerates_non_dict_entries():
    assert ch.strip_reserved_kb_keys(["x", {"id": "a"}]) == ["x", {"id": "a"}]
