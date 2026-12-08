"""Page-granularity citations from the config to the run's registry.

``citation_granularity: "page"`` in a knowledge base's ``retrieval_config``
(or a runtime entry) turns on one citation unit per PDF page shown for that
knowledge base's hits. It needs the run's registry: ``execute_retrieval``
turns it on only when it is given both ``register_items`` and
``register_page``, which the knowledge_search tool passes when the run
collects citations. Absent, ``"item"``, or without a registry, nothing
changes.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from agentic.knowledge.models import RetrievedItem

from agentic_project_service.routes._runtime_kb import validate_runtime_knowledge_bases
from agentic_project_service.routes.knowledge_bases import _config_shape_error
from agentic_project_service.services import context_handler as ch
from agentic_project_service.services import tool_registry
from agentic_project_service.services.citation_registry import (
    CitationRegistry,
    citation_registry_var,
    current_tool_call_id_var,
    kb_chunk_unit_from_item,
    kb_page_unit_from_item,
)
from agentic_project_service.services.citations import TEXT_EXCERPT_MAX_LEN
from agentic_project_service.services.knowledge_search import PAGE_CITATION_NOTE

KB = "3f2504e0-4f89-11d3-9a0c-0305e82c3301"
KB2 = "3f2504e0-4f89-11d3-9a0c-0305e82c3302"
SRC = "6f2504e0-4f89-11d3-9a0c-0305e82c3301"


def _item(item_id="c1", pages=(3, 4), *, kb=KB, source_id=SRC, text="chunk text", score=0.9):
    return RetrievedItem(
        item_id=item_id,
        text=text,
        score=score,
        source_id=source_id,
        knowledge_base_id=kb,
        meta={"pages": list(pages), "source_name": "contract.pdf", "title": "Terms"},
    )


# ---------------------------------------------------------------- registry


class TestPageUnit:
    def test_meta_names_exactly_one_page(self):
        unit = kb_page_unit_from_item(_item(), 4, "page four", tool_name="ks", call_id="c")

        assert unit.kind == "kb_chunk"
        assert unit.item_id == "c1"
        assert unit.source_id == SRC
        assert unit.source_name == "contract.pdf"
        assert unit.knowledge_base_id == KB
        assert unit.tool_name == "ks" and unit.call_id == "c"
        assert unit.meta == {
            "pages": [4],
            "source_name": "contract.pdf",
            "title": "Terms",
            "page": 4,
            "start_page": 4,
            "end_page": 4,
            "citation_granularity": "page",
        }

    def test_the_excerpt_is_the_start_of_the_page_text(self):
        unit = kb_page_unit_from_item(_item(), 4, "p" * 1000, tool_name=None, call_id=None)

        assert unit.text_excerpt == "p" * TEXT_EXCERPT_MAX_LEN

    def test_without_page_text_the_excerpt_is_the_hit_text(self):
        unit = kb_page_unit_from_item(_item(), 4, None, tool_name=None, call_id=None)

        assert unit.text_excerpt == "chunk text"

    def test_the_item_meta_is_not_mutated(self):
        item = _item()
        kb_page_unit_from_item(item, 4, None, tool_name=None, call_id=None)

        assert item.meta["pages"] == [3, 4]
        assert "page" not in item.meta


class TestRegisterPage:
    def _unit(self, page, source_id=SRC, item_id="c1"):
        return kb_page_unit_from_item(
            _item(item_id, source_id=source_id), page, None, tool_name=None, call_id=None
        )

    def test_the_same_page_gets_the_same_key_and_one_event(self):
        events = []
        registry = CitationRegistry(on_register=events.append)

        first = registry.register_page(self._unit(4))
        again = registry.register_page(self._unit(4, item_id="c2"))

        assert first == again == 1
        assert len(registry) == 1
        assert [e["key"] for e in events] == [1]
        assert registry.citation_map()["1"]["item_id"] == "c1"

    def test_other_pages_and_sources_get_new_keys(self):
        registry = CitationRegistry()
        other = "6f2504e0-4f89-11d3-9a0c-0305e82c3399"

        keys = [
            registry.register_page(self._unit(4)),
            registry.register_page(self._unit(5)),
            registry.register_page(self._unit(4, source_id=other)),
        ]

        assert keys == [1, 2, 3]

    def test_the_registered_event_names_the_page(self):
        events = []
        registry = CitationRegistry(on_register=events.append)
        registry.register(kb_chunk_unit_from_item(_item(), tool_name=None, call_id=None))
        registry.register_page(self._unit(4))

        assert "page" not in events[0]
        assert events[1]["page"] == 4

    def test_page_keys_continue_the_run_numbering(self):
        registry = CitationRegistry()
        registry.register(kb_chunk_unit_from_item(_item(), tool_name=None, call_id=None))

        assert registry.register_page(self._unit(4)) == 2

    def test_a_unit_without_a_page_is_refused(self):
        registry = CitationRegistry()
        with pytest.raises(TypeError):
            registry.register_page(kb_chunk_unit_from_item(_item(), tool_name=None, call_id=None))


# ----------------------------------------------------------- validation


class TestKnowledgeBaseConfig:
    @pytest.mark.parametrize("value", ["item", "page"])
    def test_known_values_are_accepted(self, value):
        assert _config_shape_error({"retrieval_config": {"citation_granularity": value}}) is None

    def test_null_means_absent(self):
        assert _config_shape_error({"retrieval_config": {"citation_granularity": None}}) is None

    @pytest.mark.parametrize("value", ["pages", "PAGE", "", 1, True, ["page"]])
    def test_other_values_are_rejected(self, value):
        error = _config_shape_error({"retrieval_config": {"citation_granularity": value}})

        assert error == 'retrieval_config.citation_granularity must be "item" or "page"'


def _db_returning_ids(ids):
    db = MagicMock()
    db.execute.return_value = [(i,) for i in ids]
    return db


class TestRuntimeEntry:
    @pytest.mark.parametrize("value", ["item", "page"])
    def test_known_values_are_accepted_and_kept(self, value):
        configs, err = validate_runtime_knowledge_bases(
            {"runtime_knowledge_bases": [{"id": KB, "citation_granularity": value}]},
            _db_returning_ids([KB]),
        )

        assert err is None
        assert configs[0]["citation_granularity"] == value

    @pytest.mark.parametrize("value", ["pages", "PAGE", "", 1, True, ["page"], {}])
    def test_other_values_are_rejected(self, value):
        _, err = validate_runtime_knowledge_bases(
            {"runtime_knowledge_bases": [{"id": KB, "citation_granularity": value}]},
            _db_returning_ids([KB]),
        )

        assert err == f"invalid citation_granularity: {value!r}"

    def test_null_means_absent(self):
        configs, err = validate_runtime_knowledge_bases(
            {"runtime_knowledge_bases": [{"id": KB, "citation_granularity": None}]},
            _db_returning_ids([KB]),
        )

        assert err is None
        assert "citation_granularity" not in configs[0]

    def test_strip_removes_the_reserved_key_from_caller_input(self):
        configs = [{"id": KB, ch.RUNTIME_CITATION_GRANULARITY_KEY: "page", "top_k": 3}]

        assert ch.strip_reserved_kb_keys(configs) == [{"id": KB, "top_k": 3}]


# ------------------------------------------------------- execute_retrieval


@pytest.fixture
def retrieval(monkeypatch):
    """execute_retrieval over stubbed search, images and page texts."""
    state: dict = {"items": [_item()], "page_text_calls": []}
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
    monkeypatch.setattr(
        ch,
        "_resolve_page_images",
        lambda db, items, delivery_mode: {
            SRC: [{"page": p, "content": f"b64-{p}", "format": "png"} for p in (3, 4)]
        },
    )

    state["lazy_calls"] = []
    state["pairs_images"] = True
    texts = {3: "page three", 4: "page four"}

    class FakeLoader:
        def __init__(self, db_session):
            pass

        def prefetch(self, items):
            state["page_text_calls"].append([i.item_id for i in items])
            return {SRC: dict(texts)}

        def load(self, source_id, pages):
            state["lazy_calls"].append((source_id, list(pages)))
            return {p: texts[p] for p in pages if p in texts}

    monkeypatch.setattr(ch, "PageTextLoader", FakeLoader)
    monkeypatch.setattr(ch, "tool_results_keep_images_in_place", lambda: state["pairs_images"])

    def run(stored: dict[str, dict], configs=None, *, with_registry=True, register_page=True):
        session = MagicMock()
        session.execute.return_value.fetchall.return_value = [
            (kb, kb, {}, cfg) for kb, cfg in stored.items()
        ]
        session.execute.return_value.fetchone.return_value = None
        registry = CitationRegistry()
        item_batches: list[list[str]] = []

        def register_items(items):
            item_batches.append([i.item_id for i in items])
            return registry.register_many(
                kb_chunk_unit_from_item(i, tool_name=None, call_id=None) for i in items
            )

        def register_page_cb(item, page, page_text):
            return registry.register_page(
                kb_page_unit_from_item(item, page, page_text, tool_name=None, call_id=None)
            )

        out = ch.execute_retrieval(
            db_session=session,
            query="q",
            knowledge_base_configs=configs or [{"id": kb} for kb in stored],
            register_items=register_items if with_registry else None,
            register_page=register_page_cb if with_registry and register_page else None,
        )
        return out, registry, item_batches

    state["run"] = run
    return state


def _texts_of(out) -> list[str]:
    context = out["formatted_context"]
    if isinstance(context, str):
        return context.split("\n\n")
    return [b["text"] for b in context if b.get("type") == "text"]


def _entries(out):
    return [i for i in out["retrieved_context"] if i.get("_type") != "retrieval_diagnostics"]


class TestExecuteRetrieval:
    def test_page_granularity_registers_one_unit_per_shown_page(self, retrieval):
        out, registry, batches = retrieval["run"]({KB: {"citation_granularity": "page"}})

        assert out["formatted_context"] == (
            '--- Document: "contract.pdf" ---\n\n'
            "[1] contract.pdf, PDF page 3\npage three\n\n"
            "[2] contract.pdf, PDF page 4\npage four\n\n"
            f"{PAGE_CITATION_NOTE}"
        )
        assert batches == []
        assert [u["meta"]["page"] for u in registry.citation_map().values()] == [3, 4]
        assert retrieval["page_text_calls"] == [["c1"]]

    def test_page_granularity_in_image_mode(self, retrieval):
        out, registry, _ = retrieval["run"](
            {KB: {"citation_granularity": "page", "context_mode": "image"}}
        )

        texts = [b.get("text") for b in out["formatted_context"]]
        assert texts[1] == "[1] contract.pdf, PDF page 3"
        assert out["formatted_context"][2]["type"] == "image_url"
        # Image mode loads no page text up front; the excerpt is the hit's text.
        assert registry.citation_map()["1"]["text_excerpt"] == "chunk text"
        assert retrieval["page_text_calls"] == []
        assert retrieval["lazy_calls"] == []

    def test_image_mode_loads_page_text_only_for_a_text_fallback(self, retrieval):
        retrieval["items"] = [_item("c1", (5,)), _item("c2", (3,), score=0.5)]
        out, registry, _ = retrieval["run"](
            {KB: {"citation_granularity": "page", "context_mode": "image"}}
        )

        # c1 has no image for page 5, so its text is loaded; c2 shows its image.
        assert retrieval["lazy_calls"] == [(SRC, [5])]
        assert "  [1] [Section: Terms | Page: 5]\n  chunk text" in _texts_of(out)
        assert registry.citation_map()["1"]["meta"]["citation_granularity"] == "item_fallback"

    def test_without_image_pairing_image_mode_cites_by_item(self, retrieval):
        retrieval["pairs_images"] = False
        out, _, batches = retrieval["run"](
            {KB: {"citation_granularity": "page", "context_mode": "image"}}
        )

        assert batches == [["c1"]]
        assert "  [1] [Section: Terms | Pages: 3-4]" in _texts_of(out)
        assert not any("PDF page" in t for t in _texts_of(out))

    def test_without_image_pairing_text_mode_still_cites_by_page(self, retrieval):
        retrieval["pairs_images"] = False
        out, _, batches = retrieval["run"]({KB: {"citation_granularity": "page"}})

        assert batches == []
        assert "[1] contract.pdf, PDF page 3" in out["formatted_context"]

    def test_an_item_fallback_is_marked_in_its_meta(self, retrieval):
        retrieval["items"] = [_item("c1", (7,))]
        _, registry, _ = retrieval["run"]({KB: {"citation_granularity": "page"}})

        unit = registry.citation_map()["1"]
        assert unit["meta"]["citation_granularity"] == "item_fallback"
        assert unit["meta"]["pages"] == [7]
        assert retrieval["items"][0].meta.get("citation_granularity") is None

    def test_retrieved_context_records_the_page_keys(self, retrieval):
        out, _, _ = retrieval["run"]({KB: {"citation_granularity": "page"}})

        entry = _entries(out)[0]
        assert entry["page_citation_keys"] == [{"page": 3, "key": 1}, {"page": 4, "key": 2}]
        assert "citation_key" not in entry

    @pytest.mark.parametrize("stored", [{}, {"citation_granularity": "item"}])
    def test_item_granularity_registers_every_hit_up_front(self, retrieval, stored):
        retrieval["items"] = [_item("c1"), _item("c2", (9,), score=0.5)]
        out, _, batches = retrieval["run"]({KB: stored})

        assert batches == [["c1", "c2"]]
        assert "[1] [Section: Terms | Pages: 3-4]" in out["formatted_context"]
        assert [e["citation_key"] for e in _entries(out)] == [1, 2]
        assert retrieval["page_text_calls"] == []
        assert "page_citation_keys" not in _entries(out)[0]

    def test_without_a_registry_page_granularity_is_inert(self, retrieval):
        out, _, _ = retrieval["run"]({KB: {"citation_granularity": "page"}}, with_registry=False)

        assert "[1] [Section: Terms | Pages: 3-4]" in out["formatted_context"]
        assert "PDF page" not in out["formatted_context"]
        assert retrieval["page_text_calls"] == []

    def test_without_a_page_callback_page_granularity_is_inert(self, retrieval):
        out, _, batches = retrieval["run"](
            {KB: {"citation_granularity": "page"}}, register_page=False
        )

        assert batches == [["c1"]]
        assert "PDF page" not in out["formatted_context"]

    def test_only_item_granularity_hits_are_registered_up_front(self, retrieval):
        retrieval["items"] = [_item("c1"), _item("x1", (1,), kb=KB2, source_id=None, score=0.5)]
        out, registry, batches = retrieval["run"]({KB: {"citation_granularity": "page"}, KB2: {}})

        assert batches == [["x1"]]
        assert registry.citation_map()["1"]["item_id"] == "x1"
        assert "  [1] [Section: Terms | Page: 1]" in out["formatted_context"]
        assert "[2] contract.pdf, PDF page 3" in out["formatted_context"]
        assert [e.get("citation_key") for e in _entries(out)] == [None, 1]

    def test_a_runtime_override_turns_page_granularity_on(self, retrieval):
        out, _, batches = retrieval["run"](
            {KB: {}}, [{"id": KB, ch.RUNTIME_CITATION_GRANULARITY_KEY: "page"}]
        )

        assert batches == []
        assert "[1] contract.pdf, PDF page 3" in out["formatted_context"]

    def test_a_runtime_override_turns_page_granularity_off(self, retrieval):
        out, _, batches = retrieval["run"](
            {KB: {"citation_granularity": "page"}},
            [{"id": KB, ch.RUNTIME_CITATION_GRANULARITY_KEY: "item"}],
        )

        assert batches == [["c1"]]
        assert "PDF page" not in out["formatted_context"]

    def test_an_unknown_stored_value_means_item(self, retrieval):
        out, _, batches = retrieval["run"]({KB: {"citation_granularity": "chapter"}})

        assert batches == [["c1"]]
        assert "PDF page" not in out["formatted_context"]


# ------------------------------------------------------------ page texts


class _Storage:
    def __init__(self, fail: set[str] | None = None):
        self.fail = fail or set()
        self.downloads: list[str] = []

    def download_from_path(self, path):
        self.downloads.append(path)
        if path in self.fail:
            raise RuntimeError("gone")
        return f"text at {path}".encode()


class TestResolvePageTexts:
    def _session(self, derivatives):
        session = MagicMock()
        session.execute.return_value.fetchall.return_value = [(SRC, derivatives)]
        return session

    def _derivs(self, pages):
        return {"page_text": [{"page": p, "storage_path": f"b/p{p}.txt"} for p in pages]}

    def test_only_the_pages_of_the_hits_are_downloaded(self, monkeypatch):
        storage = _Storage()
        monkeypatch.setattr(ch, "get_storage", lambda: storage)

        texts = ch._resolve_page_texts(self._session(self._derivs([1, 2, 3, 4])), [_item()])

        assert texts == {SRC: {3: "text at b/p3.txt", 4: "text at b/p4.txt"}}
        assert sorted(storage.downloads) == ["b/p3.txt", "b/p4.txt"]

    def test_a_hit_spanning_too_many_pages_loads_no_page_text(self, monkeypatch):
        storage = _Storage()
        monkeypatch.setattr(ch, "get_storage", lambda: storage)
        limit = ch.PAGE_TEXT_MAX_PAGES_PER_HIT
        chapter = _item("chapter", range(1, limit + 2))
        section = _item("section", (2,))

        texts = ch._resolve_page_texts(
            self._session(self._derivs(range(1, limit + 2))), [chapter, section]
        )

        assert texts == {SRC: {2: "text at b/p2.txt"}}
        assert storage.downloads == ["b/p2.txt"]

    def test_a_failed_download_leaves_that_page_out(self, monkeypatch):
        monkeypatch.setattr(ch, "get_storage", lambda: _Storage(fail={"b/p4.txt"}))

        texts = ch._resolve_page_texts(self._session(self._derivs([3, 4])), [_item()])

        assert texts == {SRC: {3: "text at b/p3.txt"}}

    def test_a_source_without_page_texts_is_absent(self, monkeypatch):
        monkeypatch.setattr(ch, "get_storage", lambda: _Storage())

        assert ch._resolve_page_texts(self._session({"image": []}), [_item()]) == {}

    def test_no_items_no_query(self):
        session = MagicMock()

        assert ch._resolve_page_texts(session, []) == {}
        session.execute.assert_not_called()


class _BlankStorage(_Storage):
    def download_from_path(self, path):
        self.downloads.append(path)
        return b"" if path == "b/p2.txt" else b"text"


class TestPageTextLoader:
    def test_a_blank_page_keeps_its_empty_text(self, monkeypatch):
        monkeypatch.setattr(ch, "get_storage", lambda: _BlankStorage())
        loader = ch.PageTextLoader(self._session([1, 2, 3]))

        assert loader.prefetch([_item("c1", (1, 2, 3))]) == {SRC: {1: "text", 2: "", 3: "text"}}
        assert loader.load(SRC, [2]) == {2: ""}

    def test_the_cap_keeps_the_pages_of_the_better_ranked_hits(self, monkeypatch):
        storage = _Storage()
        monkeypatch.setattr(ch, "get_storage", lambda: storage)
        monkeypatch.setattr(ch, "PAGE_TEXT_MAX_PAGES_PER_SEARCH", 2)
        other = "6f2504e0-4f89-11d3-9a0c-0305e82c3399"
        session = MagicMock()
        derivs = {"page_text": [{"page": p, "storage_path": f"b/p{p}.txt"} for p in range(1, 10)]}
        session.execute.return_value.fetchall.return_value = [(SRC, derivs), (other, derivs)]
        loader = ch.PageTextLoader(session)

        # The best hit is on late pages; a worse hit of its source is on an early page.
        texts = loader.prefetch(
            [_item("top", (8, 9)), _item("low", (1,), source_id=other), _item("mid", (3,))]
        )

        assert texts == {SRC: {8: "text at b/p8.txt", 9: "text at b/p9.txt"}}

    def test_a_hit_over_the_page_limit_is_logged_once(self, monkeypatch, caplog):
        monkeypatch.setattr(ch, "get_storage", lambda: _Storage())
        limit = ch.PAGE_TEXT_MAX_PAGES_PER_HIT
        pages = list(range(1, limit + 2))
        loader = ch.PageTextLoader(self._session(pages))

        with caplog.at_level("INFO", logger=ch.logger.name):
            loader.prefetch([_item("big", pages)])
            loader.load(SRC, pages)

        assert sum("spans" in r.getMessage() for r in caplog.records) == 1

    def _session(self, pages):
        session = MagicMock()
        derivs = {"page_text": [{"page": p, "storage_path": f"b/p{p}.txt"} for p in pages]}
        session.execute.return_value.fetchall.return_value = [(SRC, derivs)]
        return session

    def test_a_lazy_load_downloads_only_the_pages_asked_and_caches_them(self, monkeypatch):
        storage = _Storage()
        monkeypatch.setattr(ch, "get_storage", lambda: storage)
        loader = ch.PageTextLoader(self._session(range(1, 10)))

        assert loader.load(SRC, [2, 3]) == {2: "text at b/p2.txt", 3: "text at b/p3.txt"}
        assert loader.load(SRC, [3]) == {3: "text at b/p3.txt"}
        assert sorted(storage.downloads) == ["b/p2.txt", "b/p3.txt"]

    def test_the_downloads_of_one_search_are_capped(self, monkeypatch, caplog):
        storage = _Storage()
        monkeypatch.setattr(ch, "get_storage", lambda: storage)
        cap = ch.PAGE_TEXT_MAX_PAGES_PER_SEARCH
        loader = ch.PageTextLoader(self._session(range(1, cap + 10)))

        for first in range(1, cap + 1, 5):
            loader.load(SRC, list(range(first, first + 5)))
        with caplog.at_level("INFO", logger=ch.logger.name):
            over = loader.load(SRC, [cap + 5])

        assert over == {}
        assert len(storage.downloads) == cap
        assert any("page text" in r.getMessage() for r in caplog.records)

    def test_a_hit_over_the_page_limit_is_logged(self, monkeypatch, caplog):
        monkeypatch.setattr(ch, "get_storage", lambda: _Storage())
        limit = ch.PAGE_TEXT_MAX_PAGES_PER_HIT
        loader = ch.PageTextLoader(self._session(range(1, limit + 2)))

        with caplog.at_level("INFO", logger=ch.logger.name):
            assert loader.load(SRC, list(range(1, limit + 2))) == {}

        assert any(str(limit) in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------- image pairing


def _image(n):
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{n}"}}


def _split_unmarked(tc_id, result, tool_name=None):
    """How a tool result is split when nothing marks the images' places."""
    text_parts = [p["text"] for p in result if p.get("type") == "text"]
    images = [p for p in result if p.get("type") == "image_url"]
    tool = {"role": "tool", "tool_call_id": tc_id, "content": "\n".join(text_parts)}
    user = {"role": "user", "content": [{"type": "text", "text": "Retrieved images:"}, *images]}
    return tool, user


def _split_marked(tc_id, result, tool_name=None):
    """How a tool result is split when each image leaves a numbered marker."""
    lines, blocks, n = [], [], 0
    for part in result:
        if part.get("type") == "text":
            lines.append(part["text"])
        elif part.get("type") == "image_url":
            n += 1
            lines.append(f"[image {n}]")
            blocks += [{"type": "text", "text": f"[image {n}]"}, part]
    tool = {"role": "tool", "tool_call_id": tc_id, "content": "\n".join(lines)}
    return tool, {"role": "user", "content": [{"type": "text", "text": "Images:"}, *blocks]}


def _split_moving_captions(tc_id, result, tool_name=None):
    """Captions moved next to the images: the tool text no longer names them."""
    lines, blocks = [], []
    for i, part in enumerate(result):
        nxt = result[i + 1] if i + 1 < len(result) else {}
        if part.get("type") == "text" and nxt.get("type") == "image_url":
            blocks.append(part)
        elif part.get("type") == "text":
            lines.append(part["text"])
        else:
            blocks.append(part)
    tool = {"role": "tool", "tool_call_id": tc_id, "content": "\n".join(lines)}
    return tool, {"role": "user", "content": blocks}


class TestImagePairingProbe:
    def test_marked_images_pair(self):
        assert ch.tool_results_keep_images_in_place(_split_marked) is True

    def test_unmarked_images_do_not_pair(self):
        assert ch.tool_results_keep_images_in_place(_split_unmarked) is False

    def test_moved_captions_do_not_count_as_pairing(self):
        assert ch.tool_results_keep_images_in_place(_split_moving_captions) is False

    def test_a_builder_that_fails_does_not_pair(self):
        def broken(*args, **kwargs):
            raise RuntimeError("changed signature")

        assert ch.tool_results_keep_images_in_place(broken) is False

    def test_the_default_probes_the_installed_library(self):
        from agentic.agent.agent import _build_tool_message

        assert ch.tool_results_keep_images_in_place() is ch.tool_results_keep_images_in_place(
            _build_tool_message
        )


# ------------------------------------------------------------- tool build


def _fake_kb(kb_id, retrieval_config=None):
    kb = MagicMock()
    kb.id = kb_id
    kb.name = "Contracts"
    kb.retrieval_config = retrieval_config or {}
    kb.description = None
    return kb


class _Query:
    def __init__(self, rows):
        self._rows = rows

    def filter_by(self, **_):
        return self

    def filter(self, *_):
        return self

    def all(self):
        return self._rows


@pytest.fixture
def tool_env(monkeypatch):
    class FakeAssignmentModel:
        query = _Query([])

    class FakeKBModel:
        query = _Query([_fake_kb("kb-r")])
        id = MagicMock()

    monkeypatch.setattr(tool_registry, "AgentKnowledgeBase", FakeAssignmentModel)
    monkeypatch.setattr(tool_registry, "KnowledgeBase", FakeKBModel)
    monkeypatch.setattr(tool_registry, "_make_search_handler", lambda db: lambda **kw: "ctx")
    monkeypatch.setattr(tool_registry, "get_setting", lambda key: 5)


class TestToolBuild:
    def test_a_runtime_granularity_reaches_the_tool_config(self, tool_env):
        tool = tool_registry.build_kb_tools_for_agent(
            "agent-1",
            MagicMock(),
            runtime_kb_configs=[{"id": "kb-r", "citation_granularity": "page"}],
        )["knowledge_search"]

        assert tool.knowledge_base_configs[0][ch.RUNTIME_CITATION_GRANULARITY_KEY] == "page"

    def test_without_one_the_key_is_absent(self, tool_env):
        tool = tool_registry.build_kb_tools_for_agent(
            "agent-1", MagicMock(), runtime_kb_configs=[{"id": "kb-r"}]
        )["knowledge_search"]

        assert ch.RUNTIME_CITATION_GRANULARITY_KEY not in tool.knowledge_base_configs[0]


class TestSearchHandler:
    def _run(self, fake_create):
        with (
            patch.object(tool_registry, "_get_flask_app", return_value=None),
            patch.object(tool_registry, "Session"),
            patch.object(tool_registry, "create_and_execute", side_effect=fake_create),
        ):
            handler = tool_registry._make_search_handler(MagicMock(name="db"))
            handler(query="q", kb_configs=[{"id": KB}], max_tokens=100, session_history=None)

    def test_the_page_callback_registers_page_units_for_this_call(self):
        registry = CitationRegistry()
        keys: list[int] = []

        def fake_create(**kwargs):
            register_page = kwargs["register_page"]
            keys.append(register_page(_item(), 3, "page three"))
            keys.append(register_page(_item("c2"), 3, "page three"))
            return "handler-1", {"formatted_context": "ctx", "errors": []}

        reg_token = citation_registry_var.set(registry)
        call_token = current_tool_call_id_var.set("call_7")
        try:
            self._run(fake_create)
        finally:
            current_tool_call_id_var.reset(call_token)
            citation_registry_var.reset(reg_token)

        assert keys == [1, 1]
        unit = registry.citation_map()["1"]
        assert unit["tool_name"] == "knowledge_search"
        assert unit["call_id"] == "call_7"
        assert unit["meta"]["page"] == 3
        assert unit["text_excerpt"] == "page three"

    def test_parallel_searches_sharing_a_page_share_its_key(self):
        import contextvars
        import threading
        from concurrent.futures import ThreadPoolExecutor

        registry = CitationRegistry()
        barrier = threading.Barrier(4, timeout=5)
        keys: list[int] = []
        lock = threading.Lock()

        def fake_create(**kwargs):
            barrier.wait()
            key = kwargs["register_page"](_item(f"hit-{kwargs['query']}"), 3, None)
            with lock:
                keys.append(key)
            return "handler", {"formatted_context": "ctx", "errors": []}

        reg_token = citation_registry_var.set(registry)
        try:
            with (
                patch.object(tool_registry, "_get_flask_app", return_value=None),
                patch.object(tool_registry, "Session"),
                patch.object(tool_registry, "create_and_execute", side_effect=fake_create),
            ):
                handler = tool_registry._make_search_handler(MagicMock(name="db"))
                with ThreadPoolExecutor(max_workers=4) as pool:
                    futures = [
                        pool.submit(
                            contextvars.copy_context().run,
                            handler,
                            query=str(n),
                            kb_configs=[{"id": KB}],
                            max_tokens=100,
                            session_history=None,
                        )
                        for n in range(4)
                    ]
                    for f in futures:
                        f.result()
        finally:
            citation_registry_var.reset(reg_token)

        assert keys == [1, 1, 1, 1]
        assert len(registry) == 1

    def test_without_a_registry_no_page_callback_is_passed(self):
        passed: list = []

        def fake_create(**kwargs):
            passed.append(kwargs["register_page"])
            return "handler-1", {"formatted_context": "ctx", "errors": []}

        self._run(fake_create)
        assert passed == [None]
