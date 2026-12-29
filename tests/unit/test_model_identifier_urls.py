"""A model name that is a URL never reaches litellm.

litellm calls some model names as the endpoint (``huggingface/http://...``,
``oobabooga/http://...``), so a knowledge base whose config names such a
model would make indexing and search POST the documents to that address. A
knowledge base save refuses it (tests/unit/test_outbound_url_safety.py);
these tests cover the checks right before each use, for rows written another
way (e.g. straight into ai.knowledge_bases with the project's Postgres URL).
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
from agentic.outbound import UnsafeModelIdentifierError
from flask import Flask

from agentic_project_service.routes import knowledge_bases as kb_routes
from agentic_project_service.routes.knowledge_bases import _config_shape_error
from agentic_project_service.services import knowledge_search
from agentic_project_service.services.llm_call import with_llm_key
from agentic_project_service.tasks import indexing

URL_MODEL = "huggingface/http://10.0.0.1:8080/embed"
_SERVICE_ROLE = {"sub": "user-1", "role": "service_role", "is_service_role": True}


def _send(method, path, body):
    app = Flask(__name__)
    app.register_blueprint(kb_routes.knowledge_bases_bp)
    with patch("agentic_project_service.auth.decode_jwt", return_value=_SERVICE_ROLE):
        return app.test_client().open(
            path, method=method, json=body, headers={"Authorization": "Bearer fake"}
        )


# ---------------------------------------------------------------------------
# Saving a knowledge base
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/api/knowledge-bases"),
        ("PATCH", "/api/knowledge-bases/22222222-2222-2222-2222-222222222222"),
    ],
)
@pytest.mark.parametrize(
    ("config", "where"),
    [
        (
            {"indexing_config": {"embedding_model": "huggingface/http://10.0.0.1/embed"}},
            "indexing_config.embedding_model",
        ),
        (
            {"indexing_config": {"strategy": "graph_index", "enrichment_model": "a://b"}},
            "indexing_config.enrichment_model",
        ),
        (
            {"retrieval_config": {"reranker": {"model": "HuggingFace/HTTP://internal/x"}}},
            "retrieval_config.reranker.model",
        ),
    ],
)
def test_kb_routes_refuse_a_model_name_that_is_a_url(method, path, config, where):
    with patch.object(kb_routes.db, "session") as session:
        response = _send(method, path, {"name": "kb", **config})

    assert response.status_code == 400, response.get_data(as_text=True)
    assert response.get_json() == {"error": f"{where} must be a model name, not a URL"}
    session.execute.assert_not_called()


def test_kb_model_names_are_accepted():
    assert (
        _config_shape_error(
            {
                "indexing_config": {"embedding_model": "text-embedding-3-small"},
                "retrieval_config": {"reranker": {"model": "cohere/rerank-v3.5"}},
            }
        )
        is None
    )


# ---------------------------------------------------------------------------
# Right before use
# ---------------------------------------------------------------------------


def test_query_embedding_refuses_a_url_model():
    with patch("litellm.embedding") as embedding, pytest.raises(UnsafeModelIdentifierError):
        knowledge_search._embed_query_for_floor("q", {"embedding_model": URL_MODEL})
    embedding.assert_not_called()


def test_query_embedding_key_kwargs_accepts_a_model_name():
    assert knowledge_search.query_embedding_key_kwargs("text-embedding-3-small") == {}


def test_with_llm_key_refuses_a_url_model():
    with pytest.raises(UnsafeModelIdentifierError), with_llm_key("oobabooga/http://internal:5000"):
        pytest.fail("the block must not run")


@pytest.mark.parametrize("model", [URL_MODEL, "HuggingFace/HTTPS://x"])
def test_indexing_refuses_a_url_model(model):
    with pytest.raises(UnsafeModelIdentifierError):
        indexing._check_model_names("text-embedding-3-small", model)


def test_indexing_accepts_model_names():
    indexing._check_model_names("text-embedding-3-small", "gpt-5.4-mini", None)


def test_chunk_embed_indexing_stops_before_the_embedder(monkeypatch):
    """The check runs before LiteLLMEmbedder is built."""
    import asyncio

    import agentic.knowledge.embedder as embedder_pkg

    built = []
    monkeypatch.setattr(embedder_pkg, "LiteLLMEmbedder", lambda **kw: built.append(kw))
    with pytest.raises(UnsafeModelIdentifierError):
        asyncio.run(
            indexing.run_indexing(
                kb_id="kb",
                indexed_source_id="is",
                source_id="s",
                content="text",
                indexing_config={"embedding_model": URL_MODEL},
            )
        )
    assert built == []
