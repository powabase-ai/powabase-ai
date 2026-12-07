"""Stand-in for powabase-agentic's Lyceum support, for agentic < 0.10.0.

powabase-agentic 0.10.0 (powabase-ai/agentic#57) adds Lyceum at import time
in ``agentic.llm.setup``, the way 0.8.0 added Berget: it registers the
``lyceum`` provider in litellm's openai_like registry, registers the three
models with litellm, and exports ``LYCEUM_PROVIDER``,
``LYCEUM_API_BASE_DEFAULT``, ``LYCEUM_REASONING_EFFORT_LEVELS``,
``LYCEUM_KIMI_REASONING_EFFORT_LEVELS``, ``LYCEUM_MODELS``,
``LYCEUM_MODEL_IDS`` and ``LYCEUM_PROVIDER_REGISTERED`` (the model entries are
registered only when the provider was), and ``PROVIDER_MAX_REQUEST_BYTES``
(Lyceum: 15 MB, the request body limit its inline image guard keeps to). ``lyceum`` joins
``OPENAI_LIKE_PROVIDERS``, so ``agentic.llm.routing.reasoning_call_kwargs``
adds ``allowed_openai_params=["reasoning_effort"]`` for its reasoning models;
litellm otherwise silently drops ``reasoning_effort`` for a provider that is
not in its built-in list.

The same release adds ``Agent(parallel_tool_calls=...)`` and
``agentic.llm.routing.supports_parallel_tool_calls``, which the service uses
to refuse the setting for a model that does not take it. The function is
stood in for (as agentic#57 has it at d6fa78f); ``Agent``'s argument is not:
the service passes it only for an agent that sets it, and its tests check
the call with ``Agent`` replaced.

The service relies on all of that and does not do any of it itself. Until
uv.lock moves to 0.10.0, the installed agentic predates it, so the suite does
the same here, before any service module is imported, so the picker,
key-resolution and call-site tests exercise the real litellm code paths.

Version-gated, not capability-gated: once agentic >= 0.10.0 is installed this
does nothing and the tests check agentic's own implementation; if a release
stopped providing it they would fail rather than be papered over. Delete this
module, and its call in tests/conftest.py, once pyproject.toml's floor and
uv.lock are both at the release that ships Lyceum.
"""

from __future__ import annotations

from importlib.metadata import version

from packaging.version import Version

AGENTIC_LYCEUM_RELEASE = Version("0.10.0")


def installed_agentic_has_lyceum() -> bool:
    return Version(version("powabase-agentic")) >= AGENTIC_LYCEUM_RELEASE


def ensure_lyceum_registered() -> None:
    if installed_agentic_has_lyceum():
        return

    import copy
    from types import MappingProxyType

    import litellm
    from agentic.llm import routing, setup

    if getattr(setup, "LYCEUM_PROVIDER_REGISTERED", False):
        return

    base = "https://api.lyceum.technology/openai/v1"

    def register_provider() -> bool:
        try:
            from litellm.llms.openai_like.json_loader import (
                JSONProviderRegistry,
                SimpleProviderConfig,
            )

            JSONProviderRegistry.load()
            providers = JSONProviderRegistry._providers
            if "lyceum" not in providers:
                providers["lyceum"] = SimpleProviderConfig(
                    "lyceum",
                    {
                        "base_url": base,
                        "api_key_env": "LYCEUM_API_KEY",
                        "api_base_env": "LYCEUM_API_BASE",
                    },
                )
        except Exception:
            return False
        return True

    # The reasoning_effort values Lyceum accepts (anything else → 400). The
    # two GLM models take all seven; Kimi takes neither ``minimal`` nor
    # ``xhigh``.
    levels = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
    kimi_levels = ("none", "low", "medium", "high", "max")
    chat_model = {
        "litellm_provider": "lyceum",
        "mode": "chat",
        # Lyceum's model list says 1048576, but the API refuses a prompt over
        # 1000000 tokens, so that is the window agentic registers.
        "max_input_tokens": 1_000_000,
        "max_output_tokens": 65_536,
        "max_tokens": 65_536,
        "supports_function_calling": True,
        "supports_tool_choice": True,
        "supports_vision": True,
        "supports_reasoning": True,
        "reasoning_effort_levels": levels,
    }
    # Lyceum's list prices, USD per 1M tokens: input / cached input / output.
    models = {
        # Kimi K3.1 Pro: 2.00 / 0.20 / 10.00.
        "lyceum/moonshotai/kimi-k3.1-pro": {
            **chat_model,
            "reasoning_effort_levels": kimi_levels,
            "input_cost_per_token": 2.00e-6,
            "cache_read_input_token_cost": 0.20e-6,
            "output_cost_per_token": 10.00e-6,
        },
        # GLM-5.3: 1.40 / 0.26 / 4.40. Text only: an image part → 400.
        "lyceum/z-ai/glm-5.3": {
            **chat_model,
            "supports_vision": False,
            "input_cost_per_token": 1.40e-6,
            "cache_read_input_token_cost": 0.26e-6,
            "output_cost_per_token": 4.40e-6,
        },
        # GLM-5.3 Flash: 0.20 / 0.05 / 0.50.
        "lyceum/z-ai/glm-5.3-flash": {
            **chat_model,
            "input_cost_per_token": 0.20e-6,
            "cache_read_input_token_cost": 0.05e-6,
            "output_cost_per_token": 0.50e-6,
        },
    }
    registered = register_provider()
    if registered:
        # As agentic does (powabase-ai/agentic#57 at d6fa78f), in one
        # register_model call with a complete entry per model: the entry
        # above, overlaid with litellm's values where its map has the model,
        # overlaid with the three keys measured against the API, so GLM-5.3
        # never reports taking images whatever an entry of litellm's says.
        # Complete, so litellm's replay after a cost-map refresh restores a
        # full entry. Deep-copied: litellm's model map never shares an object
        # with LYCEUM_MODELS or with another entry.
        measured_keys = ("max_input_tokens", "reasoning_effort_levels", "supports_vision")
        payloads = {}
        for model, entry in models.items():
            litellm_entry = litellm.model_cost.get(model) or {}
            payloads[model] = copy.deepcopy(
                {
                    **entry,
                    **{k: v for k, v in litellm_entry.items() if v is not None},
                    **{key: entry[key] for key in measured_keys},
                }
            )
        litellm.register_model(payloads)

    setup.LYCEUM_PROVIDER = "lyceum"
    setup.LYCEUM_API_BASE_DEFAULT = base
    setup.LYCEUM_REASONING_EFFORT_LEVELS = levels
    setup.LYCEUM_KIMI_REASONING_EFFORT_LEVELS = kimi_levels
    setup.LYCEUM_MODELS = models
    setup.LYCEUM_MODEL_IDS = tuple(models)
    setup.LYCEUM_PROVIDER_REGISTERED = registered
    setup.PROVIDER_MAX_REQUEST_BYTES = MappingProxyType({"lyceum": 15_000_000})

    # routing binds OPENAI_LIKE_PROVIDERS by name at import and reads its own
    # global on every call, so both modules get the widened set.
    openai_like = frozenset({*setup.OPENAI_LIKE_PROVIDERS, "lyceum"})
    setup.OPENAI_LIKE_PROVIDERS = openai_like
    routing.OPENAI_LIKE_PROVIDERS = openai_like

    if not hasattr(routing, "supports_parallel_tool_calls"):

        def supports_parallel_tool_calls(model: str) -> bool:
            # As agentic#57 at d6fa78f: listed by litellm for the model, or
            # a provider agentic adds to the openai_like registry. litellm's
            # "Provider List" banner for an unknown model is silenced, as
            # agentic's _quiet_litellm does (a plain save and restore: the
            # tests never probe from two threads at once). A model that is
            # not a string is not one litellm can resolve.
            if not isinstance(model, str):
                return False
            provider = model.split("/", 1)[0] if "/" in model else None
            if provider in routing.OPENAI_LIKE_PROVIDERS:
                return True
            previous = litellm.suppress_debug_info
            litellm.suppress_debug_info = True
            try:
                supported = litellm.get_supported_openai_params(model=model)
            except Exception:
                return False
            finally:
                litellm.suppress_debug_info = previous
            return bool(supported) and "parallel_tool_calls" in supported

        routing.supports_parallel_tool_calls = supports_parallel_tool_calls
