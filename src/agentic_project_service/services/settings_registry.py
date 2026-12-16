"""Settings registry — single source of truth for all configurable settings.

Maps every tunable config variable to metadata (type, default, validation).
Provides `get_setting()` for runtime code to read DB overrides with fallback
to defaults, and `validate_setting()` for the API layer.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from agentic.llm.retired_models import resolve as resolve_retired_model
from agentic.llm.setup import BERGET_MODEL_IDS, LYCEUM_MODEL_IDS, LYCEUM_MODELS
from flask import g, has_app_context
from sqlalchemy import text

from ..db import AI_SCHEMA, db

logger = logging.getLogger(__name__)

# Placeholder returned in API responses for secret settings
SECRET_MASK = "••••••••"

# Model choices shared across multiple settings
_LLM_MODEL_CHOICES = [
    # OpenAI
    "gpt-6-astra",
    "gpt-6.1-sol",
    "gpt-6-luna",
    "gpt-5.6",
    "gpt-5.5",
    "gpt-5.4",
    "gpt-5.4-pro",
    "gpt-5.4-mini",
    "gpt-5.4-nano",
    "gpt-5.2",
    "gpt-5.2-pro",
    "gpt-4.1",
    "gpt-4.1-mini",
    # OpenAI shut gpt-5, gpt-5-nano, o3 and o3-pro down on 2026-12-11, and
    # o3-mini, o4-mini and gpt-4.1-nano on 2026-10-23. A stored setting still
    # naming one runs as the gpt-5.4 model of its tier (powabase-agentic's
    # retired_models).
    # Anthropic
    "claude-fable-5-1",
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-sonnet-4-6",
    "claude-opus-4-5",
    "claude-sonnet-4-5",
    "claude-haiku-4-5",
    # Anthropic (dated aliases — kept for backward compatibility)
    "claude-opus-4-20250514",
    "claude-sonnet-4-20250514",
    "claude-haiku-4-5-20251001",
    # Google
    "gemini/gemini-3.1-pro-preview",
    "gemini/gemini-3.8-flash",
    "gemini/gemini-3.5-flash",
    "gemini/gemini-3-flash-preview",
    "gemini/gemini-2.5-pro",
    "gemini/gemini-2.5-flash",
    "gemini/gemini-2.5-flash-lite",
    # OpenRouter (slugs must match LiteLLM's openrouter/ cost-map keys).
    # Every entry must support function calling — this list feeds the agent
    # and copilot model pickers (AGENT_DEFAULT_MODEL, copilot_model), and an
    # agent/copilot fails on its first tool call with a non-tool model. That
    # is why mistral-small-3.1-24b-instruct is excluded here even though it
    # resolves in LiteLLM: litellm.supports_function_calling(...) is False.
    # Enforced by tests/unit/test_llm_model_choices.py.
    "openrouter/moonshotai/kimi-k3",
    "openrouter/qwen/qwen3-235b-a22b-2507",
    "openrouter/mistralai/mistral-large-2512",
    # Berget AI — EU-hosted open-weight models (provider key BERGET_API_KEY or
    # a "berget" BYOK row): berget/zai-org/GLM-5.3-Flash and
    # berget/moonshotai/Kimi-K3.1-Pro. litellm has no berget provider or cost
    # entries of its own; powabase-agentic>=0.8.0 registers both and owns the
    # id list, which is what lets these pass the resolve/cost/function-calling
    # checks in tests/unit/test_llm_model_choices.py.
    *BERGET_MODEL_IDS,
    # Lyceum — open-weight models behind an OpenAI-compatible API (provider
    # key LYCEUM_API_KEY or a "lyceum" BYOK row):
    # lyceum/moonshotai/kimi-k3.1-pro, lyceum/z-ai/glm-5.3 and
    # lyceum/z-ai/glm-5.3-flash. As with Berget, powabase-agentic registers
    # the provider and the models with litellm and owns the id list.
    *LYCEUM_MODEL_IDS,
]

# The workflow-copilot setting deliberately does NOT offer the Berget or
# Lyceum models (yet): whether the copilot may run on them is an open product
# decision, and the boot cost guard in main.py only checks
# COPILOT_MODEL_OPTIONS. Pinned by tests/unit/test_berget_provider.py and
# tests/unit/test_lyceum_provider.py; drop the filter once it is decided.
_COPILOT_MODEL_CHOICES = [
    m for m in _LLM_MODEL_CHOICES if m not in BERGET_MODEL_IDS and m not in LYCEUM_MODEL_IDS
]

# VISION_MODEL is sent images, so it does not offer a Lyceum model that takes
# text only: lyceum/z-ai/glm-5.3 answers 400 to an image part. Which Lyceum
# models take images is read from powabase-agentic's own entries for them
# (LYCEUM_MODELS), not from litellm's model map, whose entry for a model can
# come from litellm itself. Only the Lyceum ids are filtered; every other
# model in the shared list is offered here as before.
_VISION_MODEL_CHOICES = [
    m for m in _LLM_MODEL_CHOICES if LYCEUM_MODELS.get(m, {}).get("supports_vision", True)
]

_EMBEDDING_MODEL_CHOICES = [
    # OpenAI
    "text-embedding-3-small",
    "text-embedding-3-large",
    "text-embedding-ada-002",
    # Cohere
    "embed-english-v3.0",
    "embed-english-light-v3.0",
    "embed-multilingual-v3.0",
    "embed-multilingual-light-v3.0",
    # Voyage AI
    "voyage/voyage-01",
    "voyage/voyage-lite-01",
    "voyage/voyage-lite-01-instruct",
    # Google Gemini
    "gemini/text-embedding-004",
    # Mistral
    "mistral/mistral-embed",
]

_IMAGE_DELIVERY_CHOICES = ["base64", "url"]

EXTRACTION_METHOD_CHOICES = [
    "auto",
    "mistral",
    "opendataloader",
    "paddleocr",
    "lighton",
    "llamaparse",
    "fitz",
    "pdfplumber",
]


@dataclass
class SettingDef:
    """Metadata for a single configurable setting."""

    key: str
    category: str
    label: str
    type: str  # "int", "float", "str", "bool"
    default: Any
    advanced: bool = False
    description: str = ""
    subcategory: str = ""
    secret: bool = False
    min: float | None = None
    max: float | None = None
    choices: list[str] = field(default_factory=list)


def _build_registry() -> dict[str, SettingDef]:
    """Build the full settings registry. Called once at import time."""
    defs: list[SettingDef] = []

    # =========================================================================
    # Copilot
    # =========================================================================
    cat = "copilot"

    defs += [
        SettingDef(
            key="copilot_model",
            category=cat,
            label="Copilot Model",
            type="str",
            default="claude-opus-4-6",
            choices=_COPILOT_MODEL_CHOICES,
            subcategory="llm_model",
            description="LLM model used by the workflow copilot agent.",
        ),
        SettingDef(
            key="COPILOT_TEMPERATURE",
            category=cat,
            label="Temperature",
            type="float",
            default=0.7,
            min=0,
            max=2,
            description="Sampling temperature for the copilot agent.",
        ),
        SettingDef(
            key="COPILOT_MAX_STEPS",
            category=cat,
            label="Max Steps",
            type="int",
            default=25,
            min=1,
            max=100,
            description="Maximum ReAct reasoning steps before forced answer.",
        ),
        SettingDef(
            key="COPILOT_REASONING_EFFORT",
            category=cat,
            label="Reasoning Effort",
            type="str",
            default="medium",
            choices=["low", "medium", "high"],
            description=(
                "Reasoning effort forwarded to reasoning-capable models. "
                "Silently dropped for models without reasoning support."
            ),
        ),
        SettingDef(
            key="MAX_BLOCK_NAME_LEN",
            category=cat,
            label="Max Block Name Length",
            type="int",
            default=100,
            min=10,
            max=500,
            advanced=True,
            description="Maximum length for block display names before truncation.",
        ),
        SettingDef(
            key="MAX_CONFIG_VALUE_LEN",
            category=cat,
            label="Max Config Value Length",
            type="int",
            default=2000,
            min=100,
            max=50000,
            advanced=True,
            description="Maximum length for any single config value before truncation.",
        ),
        SettingDef(
            key="MAX_TOTAL_STATE_LEN",
            category=cat,
            label="Max Workflow State Length",
            type="int",
            default=50000,
            min=1000,
            max=500000,
            advanced=True,
            description="Hard cap on total serialized workflow state.",
        ),
        SettingDef(
            key="MAX_CONFIG_DEPTH",
            category=cat,
            label="Max Config Nesting Depth",
            type="int",
            default=10,
            min=1,
            max=50,
            advanced=True,
            description="Maximum nesting depth when recursively truncating config dicts.",
        ),
        SettingDef(
            key="SYSTEM_PROMPT_TRUNCATE",
            category=cat,
            label="System Prompt Truncate Length",
            type="int",
            default=1000,
            min=100,
            max=50000,
            advanced=True,
            description="Truncation length for agent system prompts in copilot context.",
        ),
    ]

    # =========================================================================
    # Agents
    # =========================================================================
    cat = "agents"

    defs += [
        SettingDef(
            key="AGENT_DEFAULT_MODEL",
            category=cat,
            label="Default Agent Model",
            type="str",
            default="gpt-5.4-mini",
            choices=_LLM_MODEL_CHOICES,
            subcategory="llm_model",
            description="Default LLM model for agent execution.",
        ),
        SettingDef(
            key="DEFAULT_MAX_CONTEXT_TOKENS",
            category=cat,
            label="Agent Max Context Tokens",
            type="int",
            default=64000,
            min=1000,
            max=256000,
            description=(
                "Budget for the context an agent preloads before its first "
                "LLM call. Distinct from Max Context Tokens under Knowledge "
                "Bases, which bounds one knowledge_search tool result: the "
                "two are separate budgets that add up within a run, not one "
                "inside the other. It is resent on every step, and pruning "
                "never reclaims it — pruning only rewrites tool results. On "
                "the text path it goes in the system prompt and survives "
                "compaction too; when the context carries images it goes in "
                "a user message instead, which compaction does replace."
            ),
        ),
        SettingDef(
            key="DELEGATE_MAX_STEPS",
            category=cat,
            label="Delegate Max Steps",
            type="int",
            default=10,
            min=1,
            max=50,
            description="Maximum ReAct steps for a DelegateTool sub-agent.",
        ),
        SettingDef(
            key="MAX_CONCURRENT_RUNS",
            category=cat,
            label="Max Concurrent Runs",
            type="int",
            default=0,
            min=0,
            max=10000,
            advanced=True,
            description=(
                "Maximum agent, orchestration and workflow run requests in flight at "
                "once in this project, across every API process. Over the limit a run "
                "request is answered 429 with Retry-After. 0 turns the limit off. The "
                "limit is per project, but a run holds a request thread for its whole "
                "length and each API pod has 8 (2 workers x 4 threads), shared with "
                "every other request: keep it at or below pods x 8 minus headroom, or "
                "one pod can still run out of threads below the limit."
            ),
        ),
        SettingDef(
            key="RUN_STALE_AFTER_SECONDS",
            category=cat,
            label="Stale Run Cutoff (seconds)",
            type="int",
            default=1800,
            min=600,
            max=86400,
            advanced=True,
            description=(
                "An agent or orchestration run still 'running' this long after it "
                "started is marked failed when no API process is running it any more "
                "(its process restarted mid-run): its liveness record must be missing "
                "at two cleanup sweeps in a row. A run whose process is alive is never "
                "failed, however long it runs. Also the longest a run holds a "
                "MAX_CONCURRENT_RUNS slot. Workflow runs are not swept."
            ),
        ),
    ]

    # =========================================================================
    # Tools
    # =========================================================================
    cat = "tools"

    defs += [
        SettingDef(
            key="CUSTOM_TOOL_TIMEOUT",
            category=cat,
            label="Custom Tool HTTP Timeout (s)",
            type="int",
            default=30,
            min=5,
            max=300,
            description="Default HTTP timeout for custom tool endpoint calls.",
        ),
        SettingDef(
            key="MCP_TOOL_TIMEOUT",
            category=cat,
            label="MCP Tool Timeout (s)",
            type="int",
            default=30,
            min=5,
            max=300,
            description="Default timeout for MCP tool calls.",
        ),
        SettingDef(
            key="MAX_TOOL_OUTPUT_LENGTH",
            category=cat,
            label="Max Tool Output Length",
            type="int",
            default=10000,
            min=1000,
            max=200000,
            advanced=True,
            description="Max characters for custom tool HTTP response bodies.",
        ),
        SettingDef(
            key="DEFAULT_MAX_RESULT_CHARS",
            category=cat,
            label="Default Max Result Chars",
            type="int",
            default=50000,
            min=1000,
            max=500000,
            advanced=True,
            description="Default max_result_chars for ToolDefinition base class.",
        ),
        # EXA_API_KEY and FIRECRAWL_API_KEY are operator-provided platform
        # secrets injected via the environment. They are NOT tenant-managed —
        # web_search_handler / web_scrape_handler read them directly from
        # os.environ. So is the Firecrawl endpoint (FIRECRAWL_API_BASE, see
        # services/external_api.firecrawl_api_base): the platform key is sent
        # to it, so a tenant who could set it could collect the key.
        SettingDef(
            key="FIRECRAWL_RATE_LIMIT_PER_MINUTE",
            category=cat,
            label="Firecrawl Rate Limit (per minute)",
            type="int",
            default=30,
            min=1,
            max=5000,
            advanced=True,
            description=(
                "Max Firecrawl requests per minute for this project. "
                "Keeps concurrent scrapes within the shared account's plan limit."
            ),
        ),
        SettingDef(
            key="WORKFLOW_EXECUTIONS_PER_MINUTE",
            category=cat,
            label="Workflow Executions (per minute)",
            type="int",
            default=120,
            min=1,
            max=5000,
            advanced=True,
            description=(
                "Max workflow executions per minute for this project with the service "
                "role key, across every API process. End users are limited to 20 per "
                "minute each."
            ),
        ),
        SettingDef(
            key="EXA_RATE_LIMIT_PER_MINUTE",
            category=cat,
            label="Exa Rate Limit (per minute)",
            type="int",
            default=60,
            min=1,
            max=5000,
            advanced=True,
            description=(
                "Max Exa search requests per minute for this project. "
                "Keeps concurrent searches within the shared account's plan limit."
            ),
        ),
        SettingDef(
            key="VISION_MODEL",
            category=cat,
            label="Vision Analysis Model",
            type="str",
            default="gpt-5.4-mini",
            choices=_VISION_MODEL_CHOICES,
            subcategory="llm_model",
            description="LLM model used for image analysis in web_scrape (include_images).",
        ),
        SettingDef(
            key="WEB_SCRAPE_MAX_CHARS",
            category=cat,
            label="Web Scrape Max Output Chars",
            type="int",
            default=200000,
            min=10000,
            max=500000,
            description="Maximum characters returned by the web_scrape tool.",
        ),
        SettingDef(
            key="WEB_SCRAPE_MAX_IMAGES",
            category=cat,
            label="Web Scrape Max Images",
            type="int",
            default=10,
            min=1,
            max=50,
            description="Maximum number of images to analyze per web_scrape call when include_images is enabled.",
        ),
        SettingDef(
            key="VISION_TIMEOUT",
            category=cat,
            label="Vision Analysis Timeout (s)",
            type="int",
            default=30,
            min=10,
            max=120,
            description="Timeout in seconds for each image analysis call.",
        ),
        SettingDef(
            key="VISION_MAX_WORKERS",
            category=cat,
            label="Vision Concurrent Workers",
            type="int",
            default=3,
            min=1,
            max=10,
            advanced=True,
            description="Maximum concurrent vision LLM calls during image analysis.",
        ),
    ]

    # =========================================================================
    # Knowledge Indexing
    # =========================================================================
    cat = "knowledge-indexing"

    defs += [
        # --- Main settings ---
        SettingDef(
            key="CHUNK_EMBED_DEFAULT_CHUNK_SIZE",
            category=cat,
            label="Chunk Size (chars)",
            type="int",
            default=2000,
            min=100,
            max=50000,
            description="Default chunk size for the chunk-embed strategy.",
        ),
        SettingDef(
            key="CHUNK_EMBED_DEFAULT_OVERLAP",
            category=cat,
            label="Chunk Overlap (chars)",
            type="int",
            default=50,
            min=0,
            max=5000,
            description="Default overlap between chunks.",
        ),
        SettingDef(
            key="CHUNK_EMBED_EMBEDDING_MODEL",
            category=cat,
            label="Chunk Embed Model",
            type="str",
            default="text-embedding-3-small",
            choices=_EMBEDDING_MODEL_CHOICES,
            description="Embedding model for the chunk-embed strategy.",
        ),
        SettingDef(
            key="PAGEINDEX_INDEXING_MODEL",
            category=cat,
            label="PageIndex Indexing Model",
            type="str",
            default="gpt-5.4-mini",
            choices=_LLM_MODEL_CHOICES,
            description="LLM model for PageIndex tree building and summary generation.",
        ),
        SettingDef(
            key="GRAPHINDEX_INDEXING_MODEL",
            category=cat,
            label="GraphIndex Indexing Model",
            type="str",
            default="gpt-5.4-mini",
            choices=_LLM_MODEL_CHOICES,
            description="LLM model for GraphIndex ToC building.",
        ),
        SettingDef(
            key="GRAPHINDEX_ENRICHMENT_MODEL",
            category=cat,
            label="GraphIndex Enrichment Model",
            type="str",
            default="gpt-5.4-mini",
            choices=_LLM_MODEL_CHOICES,
            description="LLM model for GraphIndex referenced_nodes enrichment.",
        ),
        SettingDef(
            key="GRAPHINDEX_EMBEDDING_MODEL",
            category=cat,
            label="GraphIndex Embedding Model",
            type="str",
            default="text-embedding-3-small",
            choices=_EMBEDDING_MODEL_CHOICES,
            description="Embedding model for GraphIndex node summaries.",
        ),
        SettingDef(
            key="FULLDOC_SUMMARY_MODEL",
            category=cat,
            label="Full Doc Summary Model",
            type="str",
            default="gpt-5.4-mini",
            choices=_LLM_MODEL_CHOICES,
            description="LLM model for full-document summary generation.",
        ),
        SettingDef(
            key="FULLDOC_EMBEDDING_MODEL",
            category=cat,
            label="Full Doc Embedding Model",
            type="str",
            default="text-embedding-3-small",
            choices=_EMBEDDING_MODEL_CHOICES,
            description="Embedding model for full-document summaries.",
        ),
        SettingDef(
            key="DOC2JSON_EXTRACTION_MODEL",
            category=cat,
            label="Doc2JSON Extraction Model",
            type="str",
            default="gpt-5.4-mini",
            choices=_LLM_MODEL_CHOICES,
            description="LLM model for Doc2JSON sliding-window extraction.",
        ),
        SettingDef(
            key="DOC2JSON_EMBEDDING_MODEL",
            category=cat,
            label="Doc2JSON Embedding Model",
            type="str",
            default="text-embedding-3-small",
            choices=_EMBEDDING_MODEL_CHOICES,
            description="Embedding model for Doc2JSON summaries.",
        ),
        SettingDef(
            key="EXTRACTION_DEFAULT_METHOD",
            category=cat,
            label="PDF Extraction Method",
            type="str",
            default="auto",
            choices=EXTRACTION_METHOD_CHOICES,
            description="Default extraction method for PDFs.",
        ),
        # --- Advanced PageIndex ---
        SettingDef(
            key="PAGEINDEX_LLM_MAX_CONCURRENT",
            category=cat,
            label="PageIndex Max Concurrent LLM",
            type="int",
            default=7,
            min=1,
            max=50,
            advanced=True,
            description="Max concurrent LLM calls during PageIndex indexing.",
        ),
        SettingDef(
            key="PAGEINDEX_TOC_CHECK_PAGE_NUM",
            category=cat,
            label="ToC Scan Pages",
            type="int",
            default=15,
            min=1,
            max=100,
            advanced=True,
            description="Pages to scan from document start for table of contents.",
        ),
        SettingDef(
            key="PAGEINDEX_TOC_OFFSET_SCAN_PAGES",
            category=cat,
            label="Post-ToC Heading Scan Pages",
            type="int",
            default=50,
            min=1,
            max=200,
            advanced=True,
            description="Pages to scan after ToC for section heading calibration.",
        ),
        SettingDef(
            key="PAGEINDEX_TOC_GAP_TOLERANCE",
            category=cat,
            label="ToC Gap Tolerance",
            type="int",
            default=3,
            min=0,
            max=20,
            advanced=True,
            description="Consecutive non-ToC pages tolerated inside a ToC sequence.",
        ),
        SettingDef(
            key="PAGEINDEX_TOC_MAX_TOKENS_PER_CHUNK",
            category=cat,
            label="ToC Max Tokens/Chunk",
            type="int",
            default=32000,
            min=1000,
            max=128000,
            advanced=True,
            description="Maximum tokens per LLM call during ToC extraction.",
        ),
        SettingDef(
            key="PAGEINDEX_MAX_PAGE_NUM_EACH_NODE",
            category=cat,
            label="Max Pages/Node",
            type="int",
            default=16,
            min=1,
            max=100,
            advanced=True,
            description="Max pages per node before recursive splitting.",
        ),
        SettingDef(
            key="PAGEINDEX_MAX_TOKEN_NUM_EACH_NODE",
            category=cat,
            label="Max Tokens/Node",
            type="int",
            default=16000,
            min=1000,
            max=128000,
            advanced=True,
            description="Max tokens per node before recursive splitting.",
        ),
        SettingDef(
            key="PAGEINDEX_MAX_NODE_TOKENS",
            category=cat,
            label="Leaf Node Max Tokens",
            type="int",
            default=16000,
            min=1000,
            max=128000,
            advanced=True,
            description="Leaf nodes above this are sent to LLM for structure inference.",
        ),
        SettingDef(
            key="PAGEINDEX_MIN_SPLIT_TOKENS",
            category=cat,
            label="Min Split Tokens",
            type="int",
            default=16000,
            min=1000,
            max=128000,
            advanced=True,
            description="Token threshold for paragraph-count-based splitting.",
        ),
        SettingDef(
            key="PAGEINDEX_MIN_PARAGRAPH_COUNT",
            category=cat,
            label="Min Paragraphs for Split",
            type="int",
            default=4,
            min=1,
            max=50,
            advanced=True,
            description="Minimum blank-line-separated paragraphs for tier-2 splitting.",
        ),
        SettingDef(
            key="PAGEINDEX_MIN_TOKEN_THRESHOLD",
            category=cat,
            label="Tree Thinning Threshold",
            type="int",
            default=0,
            min=0,
            max=50000,
            advanced=True,
            description="Subtrees below this token count merge into parent. 0 = disabled.",
        ),
        SettingDef(
            key="PAGEINDEX_SUMMARY_TOKEN_THRESHOLD",
            category=cat,
            label="Summary Token Threshold",
            type="int",
            default=1500,
            min=100,
            max=50000,
            advanced=True,
            description="Nodes below this use raw text as summary instead of LLM.",
        ),
        SettingDef(
            key="PAGEINDEX_DOC_DESCRIPTION_MAX_TOKENS",
            category=cat,
            label="Doc Description Max Tokens",
            type="int",
            default=80000,
            min=1000,
            max=500000,
            advanced=True,
            description="Max input tokens for document description prompt.",
        ),
        # --- Advanced GraphIndex ---
        SettingDef(
            key="GRAPHINDEX_ENRICHMENT_MAX_CONCURRENT",
            category=cat,
            label="GraphIndex Max Concurrent",
            type="int",
            default=7,
            min=1,
            max=50,
            advanced=True,
            description="Max concurrent LLM calls during GraphIndex enrichment.",
        ),
        SettingDef(
            key="GRAPHINDEX_ENRICHMENT_MAX_TOKENS",
            category=cat,
            label="GraphIndex Enrichment Max Tokens",
            type="int",
            default=5000,
            min=500,
            max=50000,
            advanced=True,
            description="Max tokens for LLM response during enrichment.",
        ),
        SettingDef(
            key="GRAPHINDEX_ENRICHMENT_MAX_INPUT_CHARS",
            category=cat,
            label="GraphIndex Max Input Chars",
            type="int",
            default=0,
            min=0,
            max=500000,
            advanced=True,
            description="Max input characters for node text. 0 = no truncation.",
        ),
        SettingDef(
            key="GRAPHINDEX_ENRICHMENT_TOC_INCLUDE_SUMMARIES",
            category=cat,
            label="Include Summaries in Enrichment",
            type="bool",
            default=False,
            advanced=True,
            description="Include node summaries in ToC context for enrichment prompts.",
        ),
        SettingDef(
            key="GRAPHINDEX_ENRICHMENT_MAX_JSON_RETRIES",
            category=cat,
            label="GraphIndex JSON Retries",
            type="int",
            default=3,
            min=0,
            max=10,
            advanced=True,
            description="Retry attempts when LLM returns unparseable JSON.",
        ),
        # --- Advanced Doc2JSON ---
        SettingDef(
            key="DOC2JSON_DEFAULT_WINDOW_SIZE",
            category=cat,
            label="Doc2JSON Window Size (tokens)",
            type="int",
            default=4000,
            min=500,
            max=50000,
            advanced=True,
            description="Sliding window size in tokens for text-based extraction.",
        ),
        SettingDef(
            key="DOC2JSON_DEFAULT_WINDOW_OVERLAP",
            category=cat,
            label="Doc2JSON Window Overlap",
            type="int",
            default=200,
            min=0,
            max=5000,
            advanced=True,
            description="Overlap between sliding windows.",
        ),
        SettingDef(
            key="DOC2JSON_USE_IMAGES",
            category=cat,
            label="Doc2JSON Use Images",
            type="bool",
            default=False,
            advanced=True,
            description="Extract from page images instead of text (multimodal).",
        ),
        SettingDef(
            key="DOC2JSON_DEFAULT_PAGES_PER_WINDOW",
            category=cat,
            label="Doc2JSON Pages/Window",
            type="int",
            default=3,
            min=1,
            max=20,
            advanced=True,
            description="Pages per LLM call when using image-based extraction.",
        ),
        SettingDef(
            key="DOC2JSON_EXTRACTION_MAX_TOKENS",
            category=cat,
            label="Doc2JSON Extraction Max Tokens",
            type="int",
            default=4000,
            min=500,
            max=50000,
            advanced=True,
            description="LLM output token limit for extraction calls.",
        ),
        SettingDef(
            key="DOC2JSON_SUMMARY_MAX_TOKENS",
            category=cat,
            label="Doc2JSON Summary Max Tokens",
            type="int",
            default=2000,
            min=100,
            max=20000,
            advanced=True,
            description="LLM output token limit for summary calls.",
        ),
        SettingDef(
            key="DOC2JSON_MAX_RETRIES",
            category=cat,
            label="Doc2JSON JSON Retries",
            type="int",
            default=3,
            min=0,
            max=10,
            advanced=True,
            description="Retry attempts for JSON parsing failures.",
        ),
        SettingDef(
            key="EMBEDDING_MAX_TOKENS_PER_BATCH",
            category=cat,
            label="Embedding Max Tokens/Batch",
            type="int",
            default=200000,
            min=10000,
            max=500000,
            advanced=True,
            description="Max tokens per single embedding API request.",
        ),
        SettingDef(
            key="FULLDOC_SUMMARY_INPUT_CHARS",
            category=cat,
            label="Full Doc Summary Input Chars",
            type="int",
            default=128000,
            min=1000,
            max=1000000,
            advanced=True,
            description="Max input characters for full-document summary prompt.",
        ),
        SettingDef(
            key="FULLDOC_SUMMARY_MAX_TOKENS",
            category=cat,
            label="Full Doc Summary Max Tokens",
            type="int",
            default=8000,
            min=500,
            max=50000,
            advanced=True,
            description="LLM output token limit for full-document summaries.",
        ),
        SettingDef(
            key="BM25_AUTO_INDEXING",
            category=cat,
            label="Automatic BM25 indexing",
            type="bool",
            default=True,
            advanced=True,
            description=(
                "When enabled (default), the bm25s file index a knowledge base's "
                "keyword search reads is kept up to date automatically: updated "
                "per source during indexing, and rebuilt when the retrieval "
                "method changes to hybrid or full_text. Disable for very large "
                "knowledge bases where those updates dominate indexing time, and "
                "rebuild with POST /build-bm25 instead. It does not apply to a "
                "knowledge base served by its own pg_search index, which Postgres "
                "keeps current on every write; that index is built when the "
                "knowledge base is created, or by POST /build-bm25."
            ),
        ),
    ]

    # =========================================================================
    # Knowledge Retrieval
    # =========================================================================
    cat = "knowledge-retrieval"

    defs += [
        SettingDef(
            key="KB_DEFAULT_TOP_K",
            category=cat,
            label="Default Top K",
            type="int",
            default=10,
            min=1,
            max=100,
            description="Default number of top results per knowledge base.",
        ),
        SettingDef(
            key="KB_DEFAULT_MAX_CONTEXT_TOKENS",
            category=cat,
            label="Max Context Tokens",
            type="int",
            default=64000,
            min=1000,
            max=128000,
            description=(
                "Budget for one knowledge_search result, and for a "
                "context_handler retrieval that does not set its own. Items "
                "past it are dropped by position once results are grouped by "
                "document, not by score, so this is a backstop: the "
                "deliberate bounds are top_k and, for GraphIndex, the "
                "graph_expansion caps. Costs recur — a result stays in the "
                "run's history and is resent on every later step, until the "
                "run crosses its context threshold: old tool results are the "
                "first thing pruning replaces. In image mode, hits whose page "
                "images do not fit fall back to text under Image Mode Text "
                "Fallback Tokens, which is spent on top of this budget."
            ),
        ),
        SettingDef(
            key="KB_IMAGE_TEXT_FALLBACK_MAX_TOKENS",
            category=cat,
            label="Image Mode Text Fallback Tokens",
            type="int",
            default=16000,
            min=0,
            max=128000,
            description=(
                "Image-mode knowledge bases only. A search hit whose page "
                "images do not fit Max Context Tokens is included as its "
                "extracted text instead, against this separate budget, capped "
                "at Max Context Tokens. It is spent on top of Max Context "
                "Tokens, not inside it, so an image-mode result can use up to "
                "twice that budget. 0 turns the fallback off: such hits are "
                "then omitted, and the model is told how many."
            ),
        ),
        SettingDef(
            key="DEFAULT_IMAGE_DELIVERY",
            category=cat,
            label="Image Delivery Mode",
            type="str",
            default="base64",
            choices=_IMAGE_DELIVERY_CHOICES,
            description="How multimodal KB content images are delivered.",
        ),
        SettingDef(
            key="PAGE_VISUAL_MODEL",
            category=cat,
            label="Auto Mode Page Classifier Model",
            type="str",
            default="gpt-5.4-mini",
            choices=_VISION_MODEL_CHOICES,
            subcategory="llm_model",
            description=(
                "Knowledge bases in context mode 'auto' only. The vision model "
                "asked once per page, at indexing, whether the page image "
                "holds information its extracted text misses; such a page is "
                "shown as its image, every other page as its text. A knowledge "
                "base's retrieval_config.page_visuals.model overrides it."
            ),
        ),
        SettingDef(
            key="PAGE_VISUAL_REASONING_EFFORT",
            category=cat,
            label="Auto Mode Page Classifier Reasoning Effort",
            type="str",
            default="",
            choices=["", "none", "minimal", "low", "medium", "high"],
            advanced=True,
            description=(
                "Reasoning effort sent with each page classification; empty "
                "sends none (the model's default). A knowledge base's "
                "retrieval_config.page_visuals.reasoning_effort overrides it."
            ),
        ),
        SettingDef(
            key="PAGE_VISUAL_CONCURRENCY",
            category=cat,
            label="Auto Mode Page Classifier Concurrency",
            type="int",
            default=4,
            min=1,
            max=16,
            advanced=True,
            description="Pages of one source classified at the same time.",
        ),
        SettingDef(
            key="HYBRID_DEFAULT_VECTOR_WEIGHT",
            category=cat,
            label="Hybrid Vector Weight",
            type="float",
            default=0.5,
            min=0,
            max=1,
            description="Weight for vector similarity in hybrid RRF fusion.",
        ),
        SettingDef(
            key="PAGEINDEX_RETRIEVAL_MODEL",
            category=cat,
            label="PageIndex Retrieval Model",
            type="str",
            default="gpt-5.4-mini",
            choices=_LLM_MODEL_CHOICES,
            description="LLM model for PageIndex tree-based retrieval.",
        ),
        SettingDef(
            key="RERANKER_DEFAULT_MODEL",
            category=cat,
            label="Reranker Model",
            type="str",
            default="cohere/rerank-english-v3.0",
            description="Model used for reranking retrieved chunks.",
        ),
        SettingDef(
            key="RERANKER_CANDIDATE_COUNT",
            category=cat,
            label="Reranker Candidate Count",
            type="int",
            default=20,
            min=5,
            max=200,
            description="Candidates fetched in stage 1 before reranking.",
        ),
        SettingDef(
            key="QUERY_ENRICHMENT_DEFAULT_MODEL",
            category=cat,
            label="Query Enrichment Model",
            type="str",
            default="gpt-5.4-mini",
            choices=_LLM_MODEL_CHOICES,
            description="LLM model for query enrichment.",
        ),
        SettingDef(
            key="METADATA_ENRICHMENT_DEFAULT_MODEL",
            category=cat,
            label="Metadata Enrichment Model",
            type="str",
            default="gpt-5.4-mini",
            choices=_LLM_MODEL_CHOICES,
            description="LLM model for metadata field extraction.",
        ),
        # --- Advanced ---
        SettingDef(
            key="QUERY_ENRICHMENT_TEMPERATURE",
            category=cat,
            label="Query Enrichment Temperature",
            type="float",
            default=0,
            min=0,
            max=2,
            advanced=True,
            description="Sampling temperature for query enrichment.",
        ),
        SettingDef(
            key="METADATA_ENRICHMENT_DEFAULT_MAX_TOKENS",
            category=cat,
            label="Metadata Enrichment Max Tokens",
            type="int",
            default=2000,
            min=100,
            max=50000,
            advanced=True,
            description="LLM response token budget for metadata enrichment.",
        ),
        SettingDef(
            key="METADATA_ENRICHMENT_MAX_CONCURRENT",
            category=cat,
            label="Metadata Enrichment Concurrency",
            type="int",
            default=10,
            min=1,
            max=50,
            advanced=True,
            description="Max concurrent LLM calls during metadata enrichment.",
        ),
        SettingDef(
            key="METADATA_ENRICHMENT_BATCH_SIZE",
            category=cat,
            label="Metadata Enrichment Batch Size",
            type="int",
            default=50,
            min=1,
            max=500,
            advanced=True,
            description="Items per database commit batch during enrichment.",
        ),
        SettingDef(
            key="METADATA_ENRICHMENT_MAX_RETRIES",
            category=cat,
            label="Metadata Enrichment Retries",
            type="int",
            default=3,
            min=0,
            max=10,
            advanced=True,
            description="Retry attempts for unparseable JSON responses.",
        ),
        SettingDef(
            key="METADATA_ENRICHMENT_MAX_IMAGES",
            category=cat,
            label="Metadata Max Images",
            type="int",
            default=10,
            min=1,
            max=50,
            advanced=True,
            description="Max page images per multimodal enrichment call.",
        ),
        SettingDef(
            key="METADATA_ENRICHMENT_MAX_INPUT_CHARS",
            category=cat,
            label="Metadata Max Input Chars",
            type="int",
            default=0,
            min=0,
            max=500000,
            advanced=True,
            description="Max input characters for text-only enrichment. 0 = no limit.",
        ),
        SettingDef(
            key="METADATA_ENRICHMENT_MAX_INPUT_CHARS_MULTIMODAL",
            category=cat,
            label="Metadata Max Input Chars (Multimodal)",
            type="int",
            default=0,
            min=0,
            max=500000,
            advanced=True,
            description="Max input chars when images are also provided. 0 = no limit.",
        ),
        SettingDef(
            key="MAX_SEARCH_WORKERS",
            category=cat,
            label="Max Concurrent KB Searches",
            type="int",
            default=5,
            min=1,
            max=20,
            advanced=True,
            description="Max concurrent threads when searching multiple KBs.",
        ),
        SettingDef(
            key="DROPPED_ITEM_TEXT_LIMIT",
            category=cat,
            label="Dropped Item Preview Chars",
            type="int",
            default=500,
            min=50,
            max=5000,
            advanced=True,
            description="Max characters for dropped-item preview text in diagnostics.",
        ),
        SettingDef(
            key="BM25_FALLBACK_TIMEOUT_MS",
            category=cat,
            label="Keyword Search Fallback Timeout (ms)",
            type="int",
            default=10000,
            min=1000,
            max=30000,
            advanced=True,
            description=(
                "Upper bound for the SQL keyword search used while a knowledge "
                "base has no BM25 index. On a large knowledge base that query "
                "can run for minutes; past this limit it is cancelled. A hybrid "
                "search then returns its vector results alone; a full_text "
                "search returns 503. Keep this below the HTTP timeout of "
                "whatever is calling the search: above it the caller gives up "
                "while the query keeps running, which is the pile-up this "
                "bound exists to prevent. Note it bounds the keyword leg only, "
                "not the whole request."
            ),
        ),
        SettingDef(
            key="BM25_MOVE_LONG_HOLDER_SECONDS",
            category=cat,
            label="BM25 Move Long-Holder Timeout (s)",
            type="int",
            default=5,
            min=1,
            max=300,
            advanced=True,
            description=(
                "A transaction that has been open for longer than this and holds "
                "a lock a knowledge base's partition move needs (on the shared "
                "default partition, the item table, or a table its foreign keys "
                "reference) makes the move give up and retry later instead of "
                "blocking writes behind it."
            ),
        ),
        SettingDef(
            key="BM25_PG_SEARCH_CONCURRENT_BUILD_SAFE",
            category=cat,
            label="pg_search Concurrent Index Builds Are Safe",
            type="bool",
            default=False,
            advanced=True,
            description=(
                "Turn on only if this database's pg_search build contains the fix "
                "from paradedb/paradedb#6211. Without that fix, on Postgres 15 and "
                "16, building a knowledge base's BM25 index while its table takes "
                "writes fails or crashes the database server, so no BM25 index is "
                "built unless the server shows the fix: Postgres 17 or later, "
                "pg_search 0.26.0 or later, or powabase.pg_search_cic_safe = on in "
                "postgresql.conf. This setting is for a pg_search you built with "
                "the fix yourself, which the server cannot show. The marker is an "
                "ordinary setting: ALTER DATABASE or ALTER ROLE can set it too, and "
                "like this setting it is trusted, not verified."
            ),
        ),
        SettingDef(
            key="VECTOR_PER_KB_INDEX_MIN_ROWS",
            category=cat,
            label="Per-KB Vector Index Threshold (rows)",
            type="int",
            default=50000,
            min=1000,
            max=10000000,
            advanced=True,
            description=(
                "A knowledge base with at least this many embeddings gets a vector "
                "index of its own, built in the background without blocking writes, "
                "instead of sharing the project-wide one. Its searches then rank "
                "over only its own vectors: measured on a 73,290-embedding knowledge "
                "base, 182 ms to 1.4 ms warm and 824 ms to 225 ms cold, and a top-k "
                "drawn from the right population rather than from the whole project. "
                "A knowledge base BELOW this threshold keeps the project-wide index. "
                "Whether that is slower than before this feature existed depends on "
                "the table: one fixture measured 3.6 ms to 80 ms where a knowledge "
                "base was 21% of the embeddings table, while another measured the new "
                "shape 3.6x FASTER at the same recall, so treat that regression as "
                "fixture-dependent rather than a property of the change. What the "
                "scoped search does buy everywhere is a top-k drawn from the right "
                "population: searching the project-wide index and discarding other "
                "knowledge bases' hits returned only 0.65 to 0.70 of the right "
                "top-k on one measurement and 0.93 to 0.96 on real embeddings, "
                "against an exact scan's 1.00. An index of a knowledge base's own "
                "is itself approximate — recall 0.915 at 30% of the table and 0.933 "
                "at 21% on real embeddings, 0.973 at the ef_search this service sets "
                "— so crossing this threshold trades an exact answer for a much "
                "faster approximate one. "
                "THE SHAPE TO LOOK FOR is a knowledge base of roughly 10,000 to 25,000 "
                "embeddings that is a small fraction of a much larger table. On one "
                "150,000-embedding fixture at 1536 dimensions, such a knowledge base "
                "went 6.2 ms to 50.4 ms at 10,000 rows and 4.4 ms to 132.5 ms at "
                "20,000 — exact either way, where the old answers were recall 0.61 and "
                "0.58 — while the same 10,000-row knowledge base WITH an index of its "
                "own answered in 1.8 ms at recall 1.000, paying 27x for nothing. "
                "Treat that as a shape to look for rather than a range to trust: "
                "neither edge of it was measured (30,000 was unchanged, nothing below "
                "10,000 was tried), and whether the window exists at all depends on "
                "the table, because which plan wins is a cost race decided by table "
                "shape rather than by embedding width — one independently built fixture "
                "measured the new query shape FASTER at the same recall, with no window "
                "anywhere. So: if a project has a knowledge base in that size range and "
                "its searches feel slow, lowering this setting for that project is the "
                "fix, following the procedure below — and confirming afterwards that "
                "the new index is actually being scanned is what tells you the window "
                "was real for that project. "
                "The default is deliberately conservative, and the reason is not the "
                "disk. In some storage layouts the planner can prefer the "
                "project-wide index even for a knowledge base that has its own, which "
                "would mean an index built, maintained on every write, and never "
                "scanned. That has been measured in one layout and could not be "
                "reproduced in another, so it is an open question rather than a known "
                "defect — and this default keeps the exposure to it near zero while "
                "still covering the knowledge bases big enough to be the problem in "
                "the first place. To lower it, lower it on one project, then confirm "
                "with pg_stat_all_indexes that the new index is actually being "
                "scanned before lowering it anywhere else. "
                "The cost of each index is disk and write throughput: roughly 9.5 MB "
                "per 1,000 embeddings at 1536 dimensions (573 MB measured at 60,000, "
                "so about 475 MB at this threshold), multiplied by up to the 200 "
                "per-knowledge-base indexes a project may hold, and writes to an "
                "indexed knowledge base pay for one more index until the "
                "project-wide one is retired."
            ),
        ),
        SettingDef(
            key="VECTOR_PER_KB_INDEX_DROP_ROWS",
            category=cat,
            label="Per-KB Vector Index Drop Threshold (rows)",
            type="int",
            default=25000,
            min=1,
            max=10000000,
            advanced=True,
            description=(
                "A knowledge base that falls below this many embeddings — sources "
                "deleted, or reindexed with a different embedding model — has its own "
                "vector index dropped again. Deliberately well below the build "
                "threshold: with one threshold, a knowledge base sitting on it would "
                "have its index built and thrown away over and over, and each build "
                "is a full index build. A value at or above the build threshold is "
                "ignored in favour of half of it. It cannot be 0: a knowledge base "
                "goes back to the project-wide index once it is at or below this many "
                "embeddings, so 0 would hold its own index open until the very last "
                "embedding was gone — an index of nothing in particular, still "
                "evaluated on every write to the embeddings table."
            ),
        ),
        SettingDef(
            key="VECTOR_EXACT_SEARCH_MAX_ROWS",
            category=cat,
            label="Exact Vector Search Ceiling (rows)",
            type="int",
            default=5000,
            min=0,
            max=50000,
            advanced=True,
            description=(
                "A knowledge base with no vector index of its own and at most this "
                "many embeddings is searched exactly: its rows are read through the "
                "knowledge-base lookup and ranked, so the answer is the true top-k "
                "and the cost follows the knowledge base's size rather than the "
                "whole table's. Without this, such a knowledge base searches the "
                "project-wide index, which ranks every knowledge base's vectors and "
                "discards the others' afterwards: measured on a production project "
                "with an embeddings table of about 5 million rows, 300 to 600 ms "
                "cold, and 0 of 20 requested rows returned for a knowledge base of "
                "about 24,000 rows whose nearest vectors lay in other knowledge "
                "bases. That knowledge base is above this setting's default, so it "
                "is fixed by lowering the index threshold below, not by this alone. "
                "An exact search reads EVERY embedding the knowledge base holds, of "
                "every kind, not only the ones it ranks, so it stays exact only "
                "while the knowledge base holds at most four times this many "
                "embeddings in total; one past that keeps the project-wide index, "
                "whatever the size of the part being searched. Each ranked "
                "embedding costs a few page reads at 1536 dimensions, so exact "
                "search suits small knowledge bases: about 120 to 140 ms warm at "
                "about 24,000 embeddings and 360 to 450 ms at about 73,000 on that "
                "project (slower than the test-fixture figure quoted for the index "
                "threshold, which is measured on data that fits in memory), which "
                "is why this stops at 50,000 — above it a knowledge base should "
                "have an index of its own. Deciding costs a knowledge base without "
                "an index about ten extra database round trips per search, paid "
                "also by one over this limit before it goes to the project-wide "
                "index; one with its own index pays nothing extra. 0 turns exact "
                "search off, and so does a project whose settings cannot be read. "
                "HOW IT MEETS THE INDEX THRESHOLDS: a knowledge base gets its own "
                "index at VECTOR_PER_KB_INDEX_MIN_ROWS text chunks and keeps it "
                "until it is at or below VECTOR_PER_KB_INDEX_DROP_ROWS, so with this "
                "setting at or above VECTOR_PER_KB_INDEX_MIN_ROWS no size of "
                "text-chunk knowledge base is left on the project-wide index — for "
                "example 5,000 here with 5,000 and 2,500 there — apart from one "
                "whose index is still being built, has failed to build, or is over "
                "the 200-index limit, or one holding more than four times this many "
                "embeddings in total. With the shipped 50,000 build "
                "threshold, knowledge bases between this limit and 50,000 "
                "embeddings stay on the project-wide index, as before this setting "
                "existed. A knowledge base that has its own index keeps searching "
                "it, even at or below this limit. The index covers text chunks "
                "only, so document-level, graph and structured-document searches "
                "never have one and use exact search whenever they are under this "
                "limit. Searches restricted to named sources, items or metadata are "
                "exact already and are unaffected."
            ),
        ),
        SettingDef(
            key="VECTOR_INDEX_MAINTENANCE_WORK_MEM_MB",
            category=cat,
            label="Vector Index Build Memory (MB)",
            type="int",
            default=128,
            min=64,
            max=4096,
            advanced=True,
            description=(
                "maintenance_work_mem for a per-knowledge-base vector index build, "
                "set in the builder's own session only. A build that does not fit "
                "spills and gets much slower: measured 3.3x slower at 64 MB than at "
                "1 GB for a 73,290-vector, 1536-dimension index (50.6 s against "
                "15.3 s), which needs roughly 500 MB to stay in memory. The range "
                "here is a sanity limit, not a safety bound: nothing can see how "
                "much memory the database actually has, so raising this is your "
                "judgement against the database's own memory. It is taken on top of "
                "shared_buffers, and the smallest project databases have 512 MiB in "
                "total — for those the default is already about the limit."
            ),
        ),
    ]

    # =========================================================================
    # Compaction — no configurable knobs
    # =========================================================================
    # COMPACTION_BUFFER, CHARS_PER_TOKEN, and COMPACTION_MAX_OUTPUT_TOKENS were
    # all removed for the same reason: none of them is ever reached by a
    # get_setting() call, so moving the UI slider changes nothing.
    # COMPACTION_BUFFER's dead-dial argument was that the buffer is the larger
    # of a 13k floor and window * 8% (capped at window * 25%) — dominated by
    # the fraction for every window this setting was reached for. The other
    # two are dead for the more basic reason that nothing wires them up at
    # all: `compaction.py`'s own module constants (`CHARS_PER_TOKEN`,
    # `_MAX_OUTPUT_TOKENS`) are what's actually in effect.

    # =========================================================================
    # Sources
    # =========================================================================
    cat = "sources"

    defs += [
        SettingDef(
            key="URL_IMPORT_MAX_PAGES",
            category=cat,
            label="Max Pages per URL Import",
            type="int",
            default=50,
            min=1,
            max=200,
            description="Maximum number of pages to import per URL import request.",
        ),
        SettingDef(
            key="URL_IMPORT_MAX_IMAGES_PER_PAGE",
            category=cat,
            label="Max Images per Page",
            type="int",
            default=20,
            min=0,
            max=50,
            description="Maximum number of images to download per scraped page.",
        ),
        SettingDef(
            key="URL_IMPORT_CRAWL_MAX_DEPTH",
            category=cat,
            label="Max Crawl Depth",
            type="int",
            default=2,
            min=1,
            max=3,
            description="Maximum link-following depth when crawling from a URL.",
        ),
        SettingDef(
            key="URL_IMPORT_IMAGE_MAX_SIZE_MB",
            category=cat,
            label="Max Image Size (MB)",
            type="int",
            default=10,
            min=1,
            max=50,
            advanced=True,
            description="Maximum size in MB for a single image download.",
        ),
    ]

    return {d.key: d for d in defs}


SETTINGS_REGISTRY: dict[str, SettingDef] = _build_registry()

# Category display order and labels
CATEGORY_META: dict[str, str] = {
    "copilot": "Workflow Copilot",
    "agents": "Agents",
    "tools": "Tools",
    "knowledge-indexing": "Knowledge Indexing",
    "knowledge-retrieval": "Knowledge Retrieval",
    "sources": "Sources",
}


# ---------------------------------------------------------------------------
# Runtime helpers
# ---------------------------------------------------------------------------


def _coerce(value_str: str, setting_type: str) -> Any:
    """Coerce a string value from the DB to the setting's Python type."""
    if setting_type == "int":
        return int(value_str)
    if setting_type == "float":
        return float(value_str)
    if setting_type == "bool":
        return value_str.lower() in ("true", "1", "yes")
    return value_str  # str


def _has_g_context() -> bool:
    """Check if Flask app context is active (flask.g available).

    Returns False when called from a bare thread with no Flask context,
    preventing RuntimeError on flask.g access.
    """
    return has_app_context()


class SettingsUnreadable(RuntimeError):
    """``ai.project_settings`` could not be read, so an override may exist unseen."""


class _UnreadableOverrides(dict):
    """An empty override map that remembers the read behind it failed.

    Empty, so ``get_setting`` answers the registry default exactly as it always
    has; distinguishable, so ``get_setting_strict`` can refuse to. Cached like any
    other result, so one failed read answers the same way for the whole app
    context rather than being retried per setting.
    """


def _load_overrides() -> dict[str, str]:
    """Load all overrides from ai.project_settings into a dict.

    Cached in flask.g for the life of the app context -- a request, or a whole
    Celery task, since the task base class pushes one per task. Outside any app
    context (a bare thread) the query runs uncached -- still a single lightweight
    SELECT.

    The SELECT runs in a savepoint. It is on the vector search path, and on the
    single-session paths -- a route or task searching through ``db.session`` --
    it shares a transaction with the search: a read that failed outside a
    savepoint -- a cancelled statement, a table that does not exist yet -- would
    leave that transaction aborted, and the search that follows would raise
    ``InFailedSqlTransaction`` rather than run on the registry default. Rolling
    back to the savepoint keeps the caller's transaction usable. (The multi-KB
    and agent-tool paths search on a private ``Session`` while this reads
    ``db.session``; they are safe because the parent request fills the cache
    before fanning out.) A failed read returns an empty ``_UnreadableOverrides``.
    """
    use_cache = _has_g_context()

    if use_cache:
        cache = getattr(g, "_settings_cache", None)
        if cache is not None:
            return cache

    try:
        # A savepoint on the session's *connection*, not ``Session.begin_nested()``:
        # the ORM one flushes pending objects first, so an unrelated object whose
        # flush fails would surface here as an unreadable settings table -- the
        # defaults returned, "unreadable" cached for the app context, and the
        # caller's session left needing a rollback. This read flushes nothing.
        connection = db.session.connection()
        with connection.begin_nested():
            rows = connection.execute(
                text(f'SELECT key, value FROM "{AI_SCHEMA}".project_settings')
            ).fetchall()
        result: dict[str, str] = {row[0]: row[1] for row in rows if row[1] is not None}
    except Exception:
        logger.warning("Failed to load project_settings overrides", exc_info=True)
        result = _UnreadableOverrides()

    if use_cache:
        g._settings_cache = result
    return result


def get_setting(key: str) -> Any:
    """Read a setting value — DB override first, then registry default.

    Uses per-request caching (single SELECT on first call).
    """
    defn = SETTINGS_REGISTRY.get(key)
    if defn is None:
        raise KeyError(f"Unknown setting: {key}")
    return _resolve(key, defn, _load_overrides())


def get_setting_strict(key: str) -> Any:
    """``get_setting``, except that an unreadable ``ai.project_settings`` raises.

    For a setting whose registry default is the wrong answer when an override
    might exist unseen -- one an operator sets to turn something *off*.
    ``get_setting`` answers the default in that case, which turns it back on.

    Raises:
        SettingsUnreadable: the overrides could not be read this app context.
    """
    defn = SETTINGS_REGISTRY.get(key)
    if defn is None:
        raise KeyError(f"Unknown setting: {key}")
    overrides = _load_overrides()
    if isinstance(overrides, _UnreadableOverrides):
        raise SettingsUnreadable(f"ai.project_settings could not be read, so {key} is unknown")
    return _resolve(key, defn, overrides)


def _resolve(key: str, defn: SettingDef, overrides: dict[str, str]) -> Any:
    """The stored override, coerced, or the registry default."""
    raw = overrides.get(key)
    if raw is not None:
        try:
            return _current_model(_coerce(raw, defn.type))
        except (ValueError, TypeError):
            logger.warning("Bad stored value for %s=%r, using default", key, raw)

    return defn.default


def _current_model(value: Any) -> Any:
    """A stored model name OpenAI has shut down reads as the model it now runs
    as (``agentic.llm.retired_models``), so it matches a picker option and is
    what a caller is told; every other value is returned unchanged."""
    return resolve_retired_model(value) if isinstance(value, str) else value


def get_all_settings() -> dict:
    """Return the full registry merged with DB overrides, grouped by category.

    Returns:
        {
            "categories": {
                "copilot": {
                    "label": "Copilot",
                    "settings": [ { key, label, description, type, default, value, ... }, ... ]
                },
                ...
            }
        }
    """
    overrides = _load_overrides()
    categories: dict[str, dict] = {}

    for key, defn in SETTINGS_REGISTRY.items():
        cat = defn.category
        if cat not in categories:
            categories[cat] = {
                "label": CATEGORY_META.get(cat, cat),
                "settings": [],
            }

        raw = overrides.get(key)
        value = defn.default
        if raw is not None:
            try:
                value = _current_model(_coerce(raw, defn.type))
            except (ValueError, TypeError):
                pass

        # Mask secret values — only reveal whether one is configured
        if defn.secret:
            display_value = SECRET_MASK if value else ""
        else:
            display_value = value

        setting_dict: dict[str, Any] = {
            "key": defn.key,
            "label": defn.label,
            "description": defn.description,
            "type": defn.type,
            "default": "" if defn.secret else defn.default,
            "value": display_value,
            "advanced": defn.advanced,
            "secret": defn.secret,
        }
        if defn.min is not None:
            setting_dict["min"] = defn.min
        if defn.max is not None:
            setting_dict["max"] = defn.max
        if defn.choices:
            setting_dict["choices"] = defn.choices
        if defn.subcategory:
            setting_dict["subcategory"] = defn.subcategory

        categories[cat]["settings"].append(setting_dict)

    return {"categories": categories}


def validate_setting(key: str, value: Any) -> tuple[bool, str]:
    """Validate a value against the registry definition.

    Returns (ok, error_message).
    """
    defn = SETTINGS_REGISTRY.get(key)
    if defn is None:
        return False, f"Unknown setting: {key}"

    # Type coercion check
    try:
        coerced = _coerce(str(value), defn.type)
    except (ValueError, TypeError):
        return False, f"Invalid {defn.type} value: {value}"

    # Range check for numeric types
    if defn.type in ("int", "float"):
        if defn.min is not None and coerced < defn.min:
            return False, f"Value must be >= {defn.min}"
        if defn.max is not None and coerced > defn.max:
            return False, f"Value must be <= {defn.max}"

    # Choices check
    if defn.choices and str(value) not in defn.choices:
        return False, f"Value must be one of: {', '.join(defn.choices)}"

    return True, ""
