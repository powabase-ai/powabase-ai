"""``context_mode: "auto"`` from the config to the formatted context.

A knowledge base's stored ``retrieval_config.context_mode`` (or a runtime
entry's ``context_mode``) may be ``"auto"``: its hits' pages are shown as
images only when the page's image record is flagged as carrying information
the extracted text misses (``visual`` is not ``False``: flagged, or not yet
classified), and as text otherwise. ``_resolve_page_images`` fetches only
the flagged pages of an auto hit, so the other pages are never downloaded.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from agentic.knowledge.models import RetrievedItem

from agentic_project_service.routes._runtime_kb import validate_runtime_knowledge_bases
from agentic_project_service.routes.knowledge_bases import _config_shape_error
from agentic_project_service.services import context_handler as ch
from agentic_project_service.services.citation_registry import (
    CitationRegistry,
    kb_chunk_unit_from_item,
    kb_page_unit_from_item,
)

from .test_page_resolution import _FakeDbSession

KB = "3f2504e0-4f89-11d3-9a0c-0305e82c3301"
KB2 = "3f2504e0-4f89-11d3-9a0c-0305e82c3302"
SRC = "6f2504e0-4f89-11d3-9a0c-0305e82c3301"


def _item(item_id="c1", pages=(3, 4), *, kb=KB, source_id=SRC, score=0.9):
    return RetrievedItem(
        item_id=item_id,
        text="chunk text",
        score=score,
        source_id=source_id,
        knowledge_base_id=kb,
        meta={"pages": list(pages), "source_name": "contract.pdf", "title": "Terms"},
    )


# ------------------------------------------------------ _resolve_page_images


@pytest.fixture
def fake_storage(monkeypatch):
    """A storage that records which page images were downloaded."""

    class _Storage:
        def __init__(self):
            self.fetched: list[str] = []

        def download_from_path(self, path):
            self.fetched.append(path)
            return b"png:" + path.encode()

    storage = _Storage()
    monkeypatch.setattr(ch, "get_storage", lambda: storage)
    return storage


def _record(page, **extra):
    return {"page": page, "format": "png", "storage_path": f"b/{SRC}/p{page}.png", **extra}


class TestResolvePageImages:
    def _derivs(self):
        return {
            "image": [
                _record(1, visual=True),
                _record(2, visual=False),
                _record(3),  # not classified yet: shown as an image (safe side)
            ]
        }

    def test_an_auto_hit_fetches_only_pages_not_flagged_as_text(self, fake_storage):
        db = _FakeDbSession([(SRC, self._derivs())])

        result = ch._resolve_page_images(
            db, [_item(pages=(1, 2, 3))], visual_only_kbs=frozenset({KB})
        )

        assert sorted(r["page"] for r in result[SRC]) == [1, 3]
        assert len(fake_storage.fetched) == 2

    def test_an_auto_hit_without_pages_fetches_no_image(self, fake_storage):
        """A page-less auto hit (a whole document) is shown as text."""
        db = _FakeDbSession([(SRC, self._derivs())])
        item = RetrievedItem(
            item_id="x", text="t", score=1.0, source_id=SRC, knowledge_base_id=KB, meta={}
        )

        result = ch._resolve_page_images(db, [item], visual_only_kbs=frozenset({KB}))

        assert result == {}
        assert fake_storage.fetched == []

    def test_a_flagged_page_whose_download_fails_is_listed_without_content(
        self, fake_storage, monkeypatch
    ):
        db = _FakeDbSession([(SRC, self._derivs())])

        def download(path):
            if path.endswith("p3.png"):
                raise RuntimeError("storage down")
            fake_storage.fetched.append(path)
            return b"png"

        monkeypatch.setattr(fake_storage, "download_from_path", download)

        result = ch._resolve_page_images(db, [_item(pages=(1, 3))], visual_only_kbs=frozenset({KB}))

        assert [(r["page"], bool(r["content"])) for r in result[SRC]] == [(1, True), (3, False)]

    def test_an_image_mode_page_whose_download_fails_is_left_out_as_before(
        self, fake_storage, monkeypatch
    ):
        db = _FakeDbSession([(SRC, self._derivs())])

        def download(path):
            if path.endswith("p3.png"):
                raise RuntimeError("storage down")
            return b"png"

        monkeypatch.setattr(fake_storage, "download_from_path", download)

        result = ch._resolve_page_images(db, [_item(pages=(1, 3))])

        assert [r["page"] for r in result[SRC]] == [1]

    def test_an_image_mode_hit_on_the_same_source_still_gets_every_page(self, fake_storage):
        db = _FakeDbSession([(SRC, self._derivs())])
        items = [_item(pages=(1, 2)), _item("c2", pages=(2,), kb=KB2)]

        result = ch._resolve_page_images(db, items, visual_only_kbs=frozenset({KB}))

        assert sorted(r["page"] for r in result[SRC]) == [1, 2]

    def test_without_auto_kbs_the_flag_is_ignored(self, fake_storage):
        db = _FakeDbSession([(SRC, self._derivs())])

        result = ch._resolve_page_images(db, [_item(pages=(1, 2, 3))])

        assert sorted(r["page"] for r in result[SRC]) == [1, 2, 3]


# --------------------------------------------------------- execute_retrieval


@pytest.fixture
def retrieval(monkeypatch):
    state: dict = {"items": [_item()], "resolve_calls": [], "prefetch": [], "lazy": []}
    settings = {
        "KB_DEFAULT_TOP_K": 5,
        "KB_DEFAULT_MAX_CONTEXT_TOKENS": 64000,
        "DEFAULT_IMAGE_DELIVERY": "base64",
    }
    monkeypatch.setattr(ch, "get_setting", lambda key: settings.get(key, 16000))
    monkeypatch.setattr(
        ch,
        "search_knowledge_base",
        lambda **kw: [i for i in state["items"] if i.knowledge_base_id == kw["knowledge_base_id"]],
    )

    def resolve(db, items, delivery_mode, visual_only_kbs=frozenset()):
        state["resolve_calls"].append(
            {"items": [i.item_id for i in items], "visual_only_kbs": set(visual_only_kbs)}
        )
        # Page 3 is flagged; page 4 is a text page, so it has no image here.
        pages = (3,) if visual_only_kbs else (3, 4)
        return {SRC: [{"page": p, "content": f"b64-{p}", "format": "png"} for p in pages]}

    monkeypatch.setattr(ch, "_resolve_page_images", resolve)
    texts = {3: "page three", 4: "page four"}

    class FakeLoader:
        def __init__(self, db_session):
            pass

        def prefetch(self, items, skip_pages=None):
            state["prefetch"].append(
                ([i.item_id for i in items], {k: sorted(v) for k, v in (skip_pages or {}).items()})
            )
            skip = (skip_pages or {}).get(SRC, set())
            return {SRC: {p: t for p, t in texts.items() if p not in skip}}

        def load(self, source_id, pages):
            state["lazy"].append(list(pages))
            return {p: texts[p] for p in pages if p in texts}

    monkeypatch.setattr(ch, "PageTextLoader", FakeLoader)
    monkeypatch.setattr(ch, "tool_results_keep_images_in_place", lambda: state.get("pairs", True))

    def run(stored: dict[str, dict], configs=None):
        session = MagicMock()
        session.execute.return_value.fetchall.return_value = [
            (kb, kb, {}, cfg) for kb, cfg in stored.items()
        ]
        session.execute.return_value.fetchone.return_value = None
        registry = CitationRegistry()

        def register_items(items):
            return registry.register_many(
                kb_chunk_unit_from_item(i, tool_name=None, call_id=None) for i in items
            )

        def register_page(item, page, page_text):
            return registry.register_page(
                kb_page_unit_from_item(item, page, page_text, tool_name=None, call_id=None)
            )

        out = ch.execute_retrieval(
            db_session=session,
            query="q",
            knowledge_base_configs=configs or [{"id": kb} for kb in stored],
            register_items=register_items,
            register_page=register_page,
        )
        return out, registry

    state["run"] = run
    return state


def _blocks(out):
    context = out["formatted_context"]
    assert isinstance(context, list)
    return [(b["type"], b.get("text")) for b in context]


class TestExecuteRetrieval:
    def test_a_stored_auto_kb_shows_flagged_pages_as_images_and_the_rest_as_text(self, retrieval):
        out, registry = retrieval["run"](
            {KB: {"citation_granularity": "page", "context_mode": "auto"}}
        )

        assert _blocks(out)[1:4] == [
            ("text", "[1] contract.pdf, PDF page 3"),
            ("image_url", None),
            ("text", "[2] contract.pdf, PDF page 4\npage four"),
        ]
        assert retrieval["resolve_calls"] == [{"items": ["c1"], "visual_only_kbs": {KB}}]
        # Only the text page's text is loaded, up front.
        assert retrieval["prefetch"] == [(["c1"], {SRC: [3]})]
        assert retrieval["lazy"] == []
        units = registry.citation_map()
        assert [u["meta"]["page"] for u in units.values()] == [3, 4]
        assert units["2"]["text_excerpt"] == "page four"

    def test_a_runtime_entry_can_switch_a_kb_to_auto(self, retrieval):
        configs = [{"id": KB, "runtime": True, ch.RUNTIME_CONTEXT_MODE_KEY: "auto"}]
        out, _ = retrieval["run"](
            {KB: {"citation_granularity": "page", "context_mode": "image"}}, configs
        )

        assert retrieval["resolve_calls"][0]["visual_only_kbs"] == {KB}
        assert ("text", "[2] contract.pdf, PDF page 4\npage four") in _blocks(out)

    def test_image_mode_is_unchanged(self, retrieval):
        out, _ = retrieval["run"]({KB: {"citation_granularity": "page", "context_mode": "image"}})

        assert retrieval["resolve_calls"][0]["visual_only_kbs"] == set()
        assert [t for t, _ in _blocks(out)].count("image_url") == 2

    def test_text_mode_resolves_no_image(self, retrieval):
        out, _ = retrieval["run"]({KB: {"citation_granularity": "page", "context_mode": "text"}})

        assert retrieval["resolve_calls"] == []
        assert isinstance(out["formatted_context"], str)

    def test_auto_and_image_kbs_in_one_search(self, retrieval):
        retrieval["items"] = [_item(), _item("c2", (3, 4), kb=KB2, score=0.5)]
        retrieval["run"]({KB: {"context_mode": "auto"}, KB2: {"context_mode": "image"}})

        call = retrieval["resolve_calls"][0]
        assert sorted(call["items"]) == ["c1", "c2"]
        assert call["visual_only_kbs"] == {KB}

    def test_without_image_pairing_an_auto_kb_cites_by_item(self, retrieval):
        retrieval["pairs"] = False
        out, registry = retrieval["run"](
            {KB: {"citation_granularity": "page", "context_mode": "auto"}}
        )

        assert not any("PDF page" in (t or "") for _, t in _blocks(out))
        assert all(
            u["meta"].get("citation_granularity") != "page"
            for u in registry.citation_map().values()
        )


# -------------------------------------------------------------- validation


def test_a_runtime_entry_accepts_auto():
    db = MagicMock()
    db.execute.return_value = [(KB,)]
    configs, err = validate_runtime_knowledge_bases(
        {"runtime_knowledge_bases": [{"id": KB, "context_mode": "auto"}]}, db
    )
    assert err is None
    assert configs[0]["context_mode"] == "auto"


@pytest.mark.parametrize("mode", ["text", "image", "auto", None])
def test_a_stored_context_mode_may_be_any_mode(mode):
    assert _config_shape_error({"retrieval_config": {"context_mode": mode}}) is None


@pytest.mark.parametrize("mode", ["pdf", "AUTO", "", 1, ["auto"]])
def test_a_stored_context_mode_must_be_a_mode(mode):
    assert _config_shape_error({"retrieval_config": {"context_mode": mode}}) == (
        'retrieval_config.context_mode must be "text", "image" or "auto"'
    )


def test_the_debug_images_leave_out_a_failed_flagged_page(retrieval, monkeypatch):
    """A flagged page whose image failed is listed without content for the
    formatter; the per-item debug images carry only real images."""

    def resolve(db, items, delivery_mode, visual_only_kbs=frozenset()):
        return {
            SRC: [
                {"page": 3, "content": "b64-3", "format": "png"},
                {"page": 4, "content": None, "format": "png"},
            ]
        }

    monkeypatch.setattr(ch, "_resolve_page_images", resolve)
    out, _ = retrieval["run"]({KB: {"citation_granularity": "page", "context_mode": "auto"}})

    [entry] = [i for i in out["retrieved_context"] if i.get("_type") != "retrieval_diagnostics"]
    assert [img["page"] for img in entry["images"]] == [3]
