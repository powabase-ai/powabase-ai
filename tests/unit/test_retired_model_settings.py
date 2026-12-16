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
