"""No setting defaults to, or offers, a model OpenAI has shut down.

OpenAI shut gpt-5, gpt-5-mini, gpt-5-nano, gpt-5-pro, o3 and o3-pro down on
2026-12-11, and o1, o1-pro, o3-mini, o4-mini and gpt-4.1-nano on 2026-10-23;
a call naming one fails with a 404. The settings that defaulted to gpt-5-mini
default to gpt-5.4-mini, and no model picker offers a shut-down model. (A
stored config that still names one runs as the gpt-5.4 model of its tier:
the agentic library maps the name.)
"""

from __future__ import annotations

import pytest

from agentic_project_service.services import settings_registry as sr
from agentic_project_service.services.copilot_config import COPILOT_MODEL_OPTIONS

RETIRED = "gpt-5-mini"
REPLACEMENT = "gpt-5.4-mini"

SHUT_DOWN = {
    "gpt-5",
    "gpt-5-mini",
    "gpt-5-nano",
    "gpt-5-pro",
    "o3",
    "o3-pro",
    "o1",
    "o1-pro",
    "o3-mini",
    "o4-mini",
    "gpt-4.1-nano",
}

FORMERLY_GPT_5_MINI = [
    "VISION_MODEL",
    "PAGEINDEX_INDEXING_MODEL",
    "PAGEINDEX_RETRIEVAL_MODEL",
    "GRAPHINDEX_INDEXING_MODEL",
    "GRAPHINDEX_ENRICHMENT_MODEL",
    "FULLDOC_SUMMARY_MODEL",
    "DOC2JSON_EXTRACTION_MODEL",
    "PAGE_VISUAL_MODEL",
    "QUERY_ENRICHMENT_DEFAULT_MODEL",
    "METADATA_ENRICHMENT_DEFAULT_MODEL",
]


@pytest.mark.parametrize("key", FORMERLY_GPT_5_MINI)
def test_the_setting_defaults_to_the_replacement(key):
    assert sr.SETTINGS_REGISTRY[key].default == REPLACEMENT


def test_no_setting_defaults_to_the_retired_model():
    assert [k for k, d in sr.SETTINGS_REGISTRY.items() if d.default == RETIRED] == []


def test_no_setting_offers_a_shut_down_model():
    offered = {
        (key, model)
        for key, d in sr.SETTINGS_REGISTRY.items()
        for model in (d.choices or [])
        if model in SHUT_DOWN
    }
    assert sorted(offered) == []


def test_no_setting_defaults_to_a_shut_down_model():
    assert [k for k, d in sr.SETTINGS_REGISTRY.items() if d.default in SHUT_DOWN] == []


def test_every_default_is_one_of_its_settings_choices():
    """Over every setting that has choices, so a future default change that
    leaves its own picker cannot land."""
    wrong = [
        key
        for key, d in sr.SETTINGS_REGISTRY.items()
        if d.choices and d.default is not None and d.default not in d.choices
    ]
    assert wrong == []


def test_the_copilot_offers_the_replacement_not_the_retired_model():
    models = [model for _, model in COPILOT_MODEL_OPTIONS]
    assert RETIRED not in models
    assert REPLACEMENT in models


def test_the_copilot_offers_no_shut_down_model():
    assert sorted(m for _, m in COPILOT_MODEL_OPTIONS if m in SHUT_DOWN) == []


# --- with powabase-agentic 0.12.1: the defaults that run, and stored names ---


def _model_names(value) -> list[str]:
    """Every string in a nested config."""
    if isinstance(value, dict):
        return [s for v in value.values() for s in _model_names(v)]
    if isinstance(value, (list, tuple)):
        return [s for v in value for s in _model_names(v)]
    return [value] if isinstance(value, str) else []


def test_no_strategy_default_names_a_shut_down_model():
    """STRATEGY_REGISTRY's default configs are written into every new KB."""
    from agentic_project_service.strategies.registry import STRATEGY_REGISTRY

    named = {
        (name, s)
        for name, entry in STRATEGY_REGISTRY.items()
        for s in _model_names([entry["default_indexing_config"], entry["default_retrieval_config"]])
        if s.rsplit("/", 1)[-1] in SHUT_DOWN
    }
    assert sorted(named) == []


def test_the_kb_defaults_the_studio_reads_name_no_shut_down_model():
    from agentic_project_service.routes import config as config_route

    assert config_route.QUERY_ENRICHMENT_DEFAULT_MODEL not in SHUT_DOWN
    assert config_route.METADATA_ENRICHMENT_DEFAULT_MODEL not in SHUT_DOWN


def test_the_service_installs_the_retired_model_alias():
    import litellm

    import agentic_project_service  # noqa: F401  -- the service imports agentic

    assert litellm.model_alias_map["gpt-5-mini"] == "gpt-5.4-mini"
    assert litellm.model_alias_map["o3"] == "gpt-5.4"


def test_a_stored_setting_naming_a_shut_down_model_reads_as_its_replacement():
    defn = sr.SETTINGS_REGISTRY["VISION_MODEL"]
    assert sr._resolve("VISION_MODEL", defn, {"VISION_MODEL": "gpt-5-mini"}) == REPLACEMENT


def test_the_settings_page_shows_a_stored_shut_down_model_as_its_replacement(monkeypatch):
    monkeypatch.setattr(sr, "_load_overrides", lambda: {"PAGE_VISUAL_MODEL": "gpt-5-mini"})
    shown = {
        s["key"]: s["value"]
        for c in sr.get_all_settings()["categories"].values()
        for s in c["settings"]
    }
    assert shown["PAGE_VISUAL_MODEL"] == REPLACEMENT


def test_a_kb_that_stores_a_shut_down_page_visuals_model_still_saves():
    """A retrieval_config write re-validates page_visuals; a KB saved before
    the shutdown with gpt-5-mini must not start failing with a 400."""
    from agentic_project_service.services.page_visuals import page_visuals_config_error

    assert page_visuals_config_error({"page_visuals": {"model": "gpt-5-mini"}}) is None
    assert page_visuals_config_error({"page_visuals": {"model": "not-a-model"}}) is not None
