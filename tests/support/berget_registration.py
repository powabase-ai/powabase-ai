"""Stand-in for powabase-agentic's Berget support, for agentic < 0.8.0.

powabase-agentic 0.8.0 (powabase-ai/agentic#52) adds Berget AI at import time
in ``agentic.llm.setup``: it registers the ``berget`` provider in litellm's
openai_like registry, registers the two models with litellm, and exports
``BERGET_PROVIDER``, ``BERGET_API_BASE_DEFAULT``, ``BERGET_MODELS``,
``BERGET_MODEL_IDS``, ``BERGET_REASONING_EFFORT_LEVELS``,
``OPENAI_LIKE_PROVIDERS`` and ``BERGET_PROVIDER_REGISTERED`` (the model
entries are registered only when the provider was).
``agentic.llm.routing.reasoning_call_kwargs`` adds
``allowed_openai_params=["reasoning_effort"]`` for reasoning models of those
providers, because litellm otherwise silently drops ``reasoning_effort`` for
a provider that is not in its built-in list.

The service relies on all of that and does not do any of it itself. Until
uv.lock moves to 0.8.0, the installed agentic predates it, so the suite does
the same here, before any service module is imported, so the picker,
key-resolution and call-site tests exercise the real litellm code paths.

Version-gated, not capability-gated: once agentic >= 0.8.0 is installed this
does nothing and the tests check agentic's own implementation; if a release
stopped providing it they would fail rather than be papered over. Delete this
module once pyproject.toml's floor and uv.lock are both >= 0.8.0.
"""

from __future__ import annotations

from importlib.metadata import version

from packaging.version import Version

AGENTIC_BERGET_RELEASE = Version("0.8.0")


def installed_agentic_has_berget() -> bool:
    return Version(version("powabase-agentic")) >= AGENTIC_BERGET_RELEASE


def _usd_per_token(eur_per_million_tokens: float) -> float:
    # Berget bills in EUR; converted at 1 EUR = 1.17 USD, as agentic does.
    return round(eur_per_million_tokens * 1.17 / 1_000_000, 15)


def ensure_berget_registered() -> None:
    if installed_agentic_has_berget():
        return

    import copy

    import litellm
    from agentic.llm import routing, setup

    if getattr(setup, "BERGET_PROVIDER_REGISTERED", False):
        return

    base = "https://api.berget.ai/v1"

    def register_provider() -> bool:
        try:
            from litellm.llms.openai_like.json_loader import (
                JSONProviderRegistry,
                SimpleProviderConfig,
            )

            JSONProviderRegistry.load()
            providers = JSONProviderRegistry._providers
            if "berget" not in providers:
                providers["berget"] = SimpleProviderConfig(
                    "berget",
                    {
                        "base_url": base,
                        "api_key_env": "BERGET_API_KEY",
                        "api_base_env": "BERGET_API_BASE",
                    },
                )
        except Exception:
            return False
        return True

    # Every value Berget's reasoning_effort accepts (anything else → 400).
    levels = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
    chat_model = {
        "litellm_provider": "berget",
        "mode": "chat",
        "max_output_tokens": 64_000,
        "max_tokens": 64_000,
        "supports_function_calling": True,
        "supports_tool_choice": True,
        "supports_vision": True,
        "supports_reasoning": True,
        "reasoning_effort_levels": levels,
    }
    models = {
        # GLM: 1048576 per Berget's context-overflow error (583k-token prompt
        # verified live). Kimi: 320000, a margin under Berget's 327680.
        "berget/zai-org/GLM-5.3-Flash": {
            **chat_model,
            "max_input_tokens": 1_048_576,
            "input_cost_per_token": _usd_per_token(0.25),
            "cache_read_input_token_cost": _usd_per_token(0.25),
            "output_cost_per_token": _usd_per_token(0.50),
        },
        "berget/moonshotai/Kimi-K3.1-Pro": {
            **chat_model,
            "max_input_tokens": 320_000,
            "input_cost_per_token": _usd_per_token(3.00),
            "cache_read_input_token_cost": _usd_per_token(0.90),
            "output_cost_per_token": _usd_per_token(10.00),
        },
    }
    registered = register_provider()
    if registered:
        # Deep-copied: litellm's model map never shares an object with
        # BERGET_MODELS or with another entry.
        missing = {
            model: copy.deepcopy(entry)
            for model, entry in models.items()
            if model not in litellm.model_cost
        }
        if missing:
            litellm.register_model(missing)

    setup.BERGET_PROVIDER = "berget"
    setup.BERGET_API_BASE_DEFAULT = base
    setup.OPENAI_LIKE_PROVIDERS = frozenset({"berget"})
    setup.BERGET_REASONING_EFFORT_LEVELS = levels
    setup.BERGET_MODELS = models
    setup.BERGET_MODEL_IDS = tuple(models)
    setup.BERGET_PROVIDER_REGISTERED = registered

    original = routing.reasoning_call_kwargs

    def is_openai_like_reasoning_model(model) -> bool:
        try:
            _, provider, _, _ = litellm.get_llm_provider(model)
            if provider not in setup.OPENAI_LIKE_PROVIDERS:
                return False
            return litellm.supports_reasoning(model=model) is True
        except Exception:
            return False

    def reasoning_call_kwargs(reasoning_effort, model):
        kwargs = original(reasoning_effort, model)
        if "reasoning_effort" in kwargs and is_openai_like_reasoning_model(model):
            kwargs = {**kwargs, "allowed_openai_params": ["reasoning_effort"]}
        return kwargs

    routing.reasoning_call_kwargs = reasoning_call_kwargs
