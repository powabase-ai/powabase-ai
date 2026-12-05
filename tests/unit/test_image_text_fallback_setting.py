"""The image-mode text fallback budget is an operator setting of its own.

It is spent on top of the knowledge-search budget rather than inside it, so
its description has to say that, and an operator has to be able to turn it
off. ``execute_retrieval`` passes it to the formatter.
"""

from __future__ import annotations

from unittest.mock import MagicMock

from agentic.knowledge.models import RetrievedItem

from agentic_project_service.services import context_handler as ch
from agentic_project_service.services.settings_registry import SETTINGS_REGISTRY

KEY = "KB_IMAGE_TEXT_FALLBACK_MAX_TOKENS"
KB = "3f2504e0-4f89-11d3-9a0c-0305e82c3301"


def test_the_setting_defaults_to_16000_and_can_be_zero():
    setting = SETTINGS_REGISTRY[KEY]

    assert setting.type == "int"
    assert setting.default == 16000
    assert setting.min == 0
    assert setting.min <= setting.default <= setting.max


def test_the_description_says_it_is_added_to_the_search_budget():
    description = SETTINGS_REGISTRY[KEY].description.lower()

    assert "on top of" in description
    assert "twice" in description
    assert "0 turns" in description


def test_execute_retrieval_passes_the_setting_to_the_formatter(monkeypatch):
    settings = {"KB_DEFAULT_TOP_K": 5, "KB_DEFAULT_MAX_CONTEXT_TOKENS": 4000, KEY: 1234}
    monkeypatch.setattr(ch, "get_setting", lambda key: settings.get(key, 5))
    item = RetrievedItem(
        item_id="c1", text="a hit", score=0.9, source_id=None, knowledge_base_id=KB, meta={}
    )
    monkeypatch.setattr(ch, "search_knowledge_base", lambda **kwargs: [item])
    seen: dict = {}

    def spy(items, **kwargs):
        seen.update(kwargs)
        return "", {"total_items": 1, "items_included": 1, "items_dropped": 0}

    monkeypatch.setattr(ch, "format_items_as_context", spy)
    session = MagicMock()
    session.execute.return_value.fetchall.return_value = [(KB, "a kb", {}, {})]
    session.execute.return_value.fetchone.return_value = None

    ch.execute_retrieval(db_session=session, query="q", knowledge_base_configs=[{"id": KB}])

    assert seen["overflow_text_max_tokens"] == 1234
