"""The workflow Copilot offers code blocks only when the operator enabled them."""

import hashlib
import json

import pytest

from agentic_project_service.services import copilot

ENV = "AGENTIC_CODE_BLOCKS_ENABLED"


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setenv(ENV, "true")


@pytest.fixture
def disabled(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)


def _mentions_code(types):
    return any(t in ("code", "function") for t in types)


def _modify_workflow_config_description(tools):
    schema = tools["modify_workflow"].input_schema
    return schema["properties"]["add_blocks"]["items"]["properties"]["config"]["description"]


# ---------------------------------------------------------------------------
# Block catalog (get_block_info)
# ---------------------------------------------------------------------------


def test_catalog_offers_code_when_enabled():
    catalog = copilot.get_block_catalog(True)
    assert "code" in catalog
    assert "code" in catalog["agent"]["connectionPatterns"]["upstream"]


def test_catalog_omits_code_when_disabled():
    catalog = copilot.get_block_catalog(False)
    assert "code" not in catalog
    for block in catalog.values():
        for types in (block.get("connectionPatterns") or {}).values():
            if isinstance(types, list):
                assert not _mentions_code(types), block["type"]
    # The other block types are all still there.
    assert set(catalog) == set(copilot.get_block_catalog(True)) - {"code"}


def test_disabled_catalog_does_not_change_the_cached_one():
    copilot.get_block_catalog(False)
    assert "code" in copilot.get_block_catalog(True)
    assert "code" in copilot.get_block_catalog(True)["starter"]["connectionPatterns"]["downstream"]


def test_get_block_info_code_when_enabled(enabled):
    info = json.loads(copilot.resolve_get_block_info("code"))
    assert info["type"] == "code"
    agent = json.loads(copilot.resolve_get_block_info("agent"))
    assert "code" in agent["connectionPatterns"]["downstream"]


def test_get_block_info_code_when_disabled(disabled):
    info = json.loads(copilot.resolve_get_block_info("code"))
    assert "not available on this deployment" in info["error"]
    agent = json.loads(copilot.resolve_get_block_info("agent"))
    assert not _mentions_code(agent["connectionPatterns"]["upstream"])
    assert not _mentions_code(agent["connectionPatterns"]["downstream"])


def test_get_block_info_function_alias_when_enabled(enabled):
    """The older name of "code" is "function": it answers with the code block."""
    assert json.loads(copilot.resolve_get_block_info("function")) == json.loads(
        copilot.resolve_get_block_info("code")
    )


def test_get_block_info_function_alias_when_disabled(disabled):
    info = json.loads(copilot.resolve_get_block_info("function"))
    assert "not available on this deployment" in info["error"]


def test_get_block_info_unknown_type(enabled):
    info = json.loads(copilot.resolve_get_block_info("nonsense"))
    assert info == {"error": "Unknown block type: nonsense"}


def test_get_block_info_reads_env_on_every_call(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    assert "error" not in json.loads(copilot.resolve_get_block_info("code"))
    monkeypatch.setenv(ENV, "0")
    assert "error" in json.loads(copilot.resolve_get_block_info("code"))


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------


# SHA-256 of the system prompt of release 0.24.0, before code blocks could be
# turned off. With code blocks enabled the prompt must not change at all.
_PROMPT_0_24_0_SHA256 = "11d14bd6072c9c6b966fc949bde74bece024e48a956acafd2b708f6924e08c17"


def test_prompt_with_code_blocks_is_the_existing_prompt():
    prompt = copilot.build_system_prompt(True)
    assert hashlib.sha256(prompt.encode()).hexdigest() == _PROMPT_0_24_0_SHA256
    assert prompt == copilot.SYSTEM_PROMPT
    assert "| Code | code |" in prompt
    assert "input_data" in prompt
    assert '"type": "code"' in prompt
    assert "unavailable on this deployment" not in prompt


def test_prompt_without_code_blocks():
    prompt = copilot.build_system_prompt(False)
    assert "| Code | code |" not in prompt
    assert "input_data" not in prompt
    assert '"type": "code"' not in prompt
    assert "- **code**:" not in prompt
    assert "Code blocks need code" not in prompt
    assert "MUST add a code block" not in prompt
    assert "Code blocks are unavailable on this deployment" in prompt
    # Only the one line says anything about code blocks.
    lines = [line for line in prompt.splitlines() if "code block" in line.lower()]
    assert len(lines) == 1
    # Everything else is still there.
    assert "| Agent | agent |" in prompt
    assert "## Example: Conditional Routing" in prompt
    assert "## Knowledge Base Strategies Reference" in prompt


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def test_tools_describe_code_config_when_enabled(enabled):
    tools = copilot.build_copilot_tools([None])
    assert "- code:" in _modify_workflow_config_description(tools)


def test_tools_omit_code_config_when_disabled(disabled):
    tools = copilot.build_copilot_tools([None])
    description = _modify_workflow_config_description(tools)
    assert "- code:" not in description
    assert "- response:" in description
    # The shared tool definitions are not changed.
    shared = {t["function"]["name"]: t["function"] for t in copilot.COPILOT_TOOLS}
    config = shared["modify_workflow"]["parameters"]["properties"]["add_blocks"]["items"]
    assert "- code:" in config["properties"]["config"]["description"]


_CODE_DIFF = {
    "add_blocks": [
        {
            "id": "code_1",
            "type": "code",
            "name": "Transform",
            "position": {"x": 0, "y": 0},
            "config": {"code": "output = 1"},
        }
    ]
}


@pytest.mark.parametrize("block_type", ["code", "function"])
def test_adding_code_block_is_refused_when_disabled(disabled, block_type):
    diff = {
        "add_blocks": [
            {**_CODE_DIFF["add_blocks"][0], "type": block_type},
            {
                "id": "agent_1",
                "type": "agent",
                "name": "Writer",
                "position": {"x": 0, "y": 200},
                "config": {"model": "gpt-5.4-mini", "system_prompt": "s", "input": "i"},
            },
        ]
    }
    acc = [None]
    tools = copilot.build_copilot_tools(acc)
    result = json.loads(tools["modify_workflow"].execute(diff, None))
    assert result["status"] == "error"
    assert result["diff_applied"] is False
    assert "not available on this deployment" in result["message"]
    assert '"Transform"' in result["message"]
    # Nothing from the call is kept: not the code block, not the agent block.
    assert acc[0] is None


def test_turning_a_block_into_a_code_block_is_refused_when_disabled(disabled):
    acc = [None]
    tools = copilot.build_copilot_tools(acc)
    diff = {"update_blocks": [{"id": "Writer", "type": "code", "config": {"code": "x = 1"}}]}
    result = json.loads(tools["modify_workflow"].execute(diff, None))
    assert result["diff_applied"] is False
    assert acc[0] is None


def test_a_refused_call_leaves_earlier_calls_alone(disabled):
    acc = [None]
    tools = copilot.build_copilot_tools(acc)
    first = {"remove_blocks": ["Old"]}
    assert json.loads(tools["modify_workflow"].execute(first, None))["diff_applied"] is True
    json.loads(tools["modify_workflow"].execute(_CODE_DIFF, None))
    assert acc[0] == {"remove_blocks": ["Old"]}


def test_updating_other_blocks_is_fine_when_disabled(disabled):
    acc = [None]
    tools = copilot.build_copilot_tools(acc)
    diff = {"update_blocks": [{"id": "Writer", "config": {"temperature": 0.2}}]}
    result = json.loads(tools["modify_workflow"].execute(diff, None))
    assert result == {"status": "ok", "diff_applied": True}


def test_adding_code_block_is_fine_when_enabled(enabled):
    tools = copilot.build_copilot_tools([None])
    result = json.loads(tools["modify_workflow"].execute(_CODE_DIFF, None))
    assert result == {"status": "ok", "diff_applied": True}


# ---------------------------------------------------------------------------
# run_copilot_chat picks the prompt from the environment
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "code_blocks"),
    [(None, False), ("false", False), ("true", True), ("1", True)],
)
def test_run_copilot_chat_uses_prompt_for_env(monkeypatch, value, code_blocks):
    from unittest.mock import MagicMock, patch

    if value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, value)

    settings = {
        "COPILOT_TEMPERATURE": 0.7,
        "COPILOT_MAX_STEPS": 25,
        "COPILOT_REASONING_EFFORT": None,
        "MAX_TOTAL_STATE_LEN": 50_000,
        "MAX_CONFIG_VALUE_LEN": 2_000,
        "MAX_CONFIG_DEPTH": 10,
        "MAX_BLOCK_NAME_LEN": 100,
    }
    output = MagicMock(content="ok")
    output.is_failed.return_value = False
    with (
        patch.object(copilot, "get_setting", side_effect=settings.get),
        patch.object(copilot, "resolve_api_key_or_raise_for_drop", return_value="sk-test"),
        patch.object(copilot, "get_copilot_model", return_value="gpt-4.1-mini"),
        patch.object(copilot, "Agent") as MockAgent,
    ):
        MockAgent.return_value.run.return_value = output
        copilot.run_copilot_chat(
            messages=[{"role": "user", "content": "hi"}],
            workflow_state={"nodes": [], "edges": []},
        )

    prompt = MockAgent.call_args.kwargs["system_prompt"]
    assert prompt == copilot.build_system_prompt(code_blocks)
    tools = MockAgent.return_value.run.call_args.kwargs["tools"]
    assert ("- code:" in _modify_workflow_config_description(tools)) is code_blocks
