"""Page classification for ``context_mode: "auto"`` (services/page_visuals.py).

Each page image record of a source gets a ``visual`` flag: does the page
carry information its extracted text misses? A page the OCR marked as a
picture, or with almost no text, is flagged by rule, without a model call.
Every other page is asked of a vision model, once. A page whose
classification fails keeps no flag (unknown), which auto mode shows as its
image; classification never raises into its caller.
"""

from __future__ import annotations

import base64
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agentic_project_service.services import page_visuals as pv

MISTRAL_PICTURE = (
    '![img-0.jpeg]\n**{"image_type": "image", "description": "A photograph of a hand."}**'
)
LONG_TEXT = "The parties agree on the following terms and conditions. " * 10


# ---------------------------------------------------------------- the rule


class TestRule:
    def test_a_picture_page_with_little_text_is_visual_by_rule(self):
        result = pv.classify_by_rule(f"Figure 3\n\n{MISTRAL_PICTURE}")

        assert result == pv.PageVisual(visual=True, category="picture", by="rule")

    def test_an_html_image_counts_as_a_picture(self):
        assert pv.classify_by_rule('<img src="x.png" alt="scan">').category == "picture"

    def test_a_markdown_image_link_counts_as_a_picture(self):
        assert pv.classify_by_rule("![chart](chart.png)\n\nQ3").category == "picture"

    @pytest.mark.parametrize("page_text", ["", "   \n ", "12", None])
    def test_a_page_with_almost_no_text_is_left_to_the_model(self, page_text):
        """A blank page and an unread scan look the same in the text: the
        model tells them apart, so a blank page is not sent as an image."""
        assert pv.classify_by_rule(page_text) is None

    def test_a_picture_with_no_text_at_all_is_visual_by_rule(self):
        assert pv.classify_by_rule(MISTRAL_PICTURE).category == "picture"

    def test_a_picture_among_much_text_is_left_to_the_model(self):
        # A logo on a letter: the model decides whether it matters.
        assert pv.classify_by_rule(f"{MISTRAL_PICTURE}\n\n{LONG_TEXT}") is None

    def test_a_text_page_is_left_to_the_model(self):
        assert pv.classify_by_rule(LONG_TEXT) is None

    def test_the_annotation_text_does_not_count_as_page_text(self):
        long_annotation = (
            '![img-0.jpeg]\n**{"image_type": "graph", "description": "' + "x" * 600 + '"}**'
        )
        assert pv.classify_by_rule(long_annotation).category == "picture"


# --------------------------------------------------------- the model reply


class TestParseReply:
    @pytest.mark.parametrize(
        "raw, expected",
        [
            ('{"needs_image": true, "category": "photo"}', (True, "photo")),
            ('{"needs_image": false, "category": "none"}', (False, "text")),
            ('```json\n{"needs_image": true, "category": "chart"}\n```', (True, "chart")),
            ('Sure. {"needs_image": "yes", "category": "handwriting"}', (True, "handwriting")),
            ('{"needs_image": true, "category": "a cat"}', (True, "other")),
            ('{"needs_image": false, "category": "photo"}', (False, "text")),
        ],
    )
    def test_a_reply_is_read(self, raw, expected):
        result = pv.parse_reply(raw)

        assert (result.visual, result.category, result.by) == (*expected, "model")

    @pytest.mark.parametrize("raw", ["", "yes", "{}", '{"category": "photo"}', "[1, 2]", None])
    def test_an_unreadable_reply_is_unknown(self, raw):
        assert pv.parse_reply(raw) is None


# ------------------------------------------------------------ the model call


def _completion(content: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=1200, completion_tokens=12),
    )


@pytest.fixture
def litellm_call(monkeypatch):
    calls = []
    state = {"reply": '{"needs_image": true, "category": "photo"}', "raise": None}

    def completion(**kwargs):
        calls.append(kwargs)
        if state["raise"]:
            raise state["raise"]
        return _completion(state["reply"])

    import litellm

    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setattr(litellm, "supports_response_schema", lambda model: False)
    monkeypatch.setattr(pv, "with_llm_key", _fake_key)
    state["calls"] = calls
    return state


class _fake_key:
    def __init__(self, model):
        self.model = model

    def __enter__(self):
        return "key-for-" + self.model

    def __exit__(self, *exc):
        return False


class TestModelCall:
    def test_the_page_image_and_its_text_are_sent(self, litellm_call):
        result = pv.classify_with_model(
            b"png-bytes", "png", "page text", model="vision-model", reasoning_effort=None
        )

        assert result == pv.PageVisual(visual=True, category="photo", by="model")
        call = litellm_call["calls"][0]
        assert call["model"] == "vision-model"
        assert call["api_key"] == "key-for-vision-model"
        user = call["messages"][-1]["content"]
        assert any("page text" in part.get("text", "") for part in user)
        image = next(part for part in user if part["type"] == "image_url")
        assert image["image_url"]["url"] == (
            "data:image/png;base64," + base64.b64encode(b"png-bytes").decode()
        )

    def test_a_long_text_is_cut(self, litellm_call):
        pv.classify_with_model(b"x", "png", "y" * 50_000, model="m", reasoning_effort=None)
        sent = json.dumps(litellm_call["calls"][0]["messages"])
        assert sent.count("y") <= pv.MAX_TEXT_CHARS + 50

    def test_a_jpeg_is_sent_as_jpeg(self, litellm_call):
        pv.classify_with_model(b"x", "jpg", "t", model="m", reasoning_effort=None)
        user = litellm_call["calls"][0]["messages"][-1]["content"]
        image = next(part for part in user if part["type"] == "image_url")
        assert image["image_url"]["url"].startswith("data:image/jpeg;base64,")

    def test_a_failing_call_is_unknown_and_does_not_raise(self, litellm_call):
        litellm_call["raise"] = RuntimeError("400 image parts not supported")

        assert pv.classify_with_model(b"x", "png", "t", model="m", reasoning_effort=None) is None

    def test_an_unreadable_reply_is_unknown(self, litellm_call):
        litellm_call["reply"] = "I cannot tell."

        assert pv.classify_with_model(b"x", "png", "t", model="m", reasoning_effort=None) is None

    def test_the_reasoning_effort_is_passed_on(self, litellm_call):
        pv.classify_with_model(
            b"x", "png", "t", model="lyceum/z-ai/glm-5.3-flash", reasoning_effort="none"
        )

        call = litellm_call["calls"][0]
        assert call.get("reasoning_effort") == "none"


# ------------------------------------------------------------- a whole source


def _records(n, **extra):
    return [
        {
            "page": p,
            "format": "png",
            "storage_path": f"bucket/s1/derivatives/image/image_page{p}.png",
            **extra,
        }
        for p in range(1, n + 1)
    ]


def _texts(n):
    return [
        {
            "page": p,
            "format": "plain",
            "storage_path": f"bucket/s1/derivatives/page_text/page_{p}.txt",
        }
        for p in range(1, n + 1)
    ]


class FakeStorage:
    def __init__(self, texts):
        self.texts = texts
        self.fetched: list[str] = []

    def download_from_path(self, path):
        self.fetched.append(path)
        if "/page_text/" in path:
            page = int(path.rsplit("_", 1)[1].split(".")[0])
            text = self.texts.get(page)
            if text is None:
                raise RuntimeError("missing")
            return text.encode()
        return b"image:" + path.encode()


class TestClassifyPages:
    def test_rule_pages_make_no_model_call_and_the_rest_are_asked(self):
        derivatives = {"image": _records(3), "page_text": _texts(3)}
        storage = FakeStorage({1: LONG_TEXT, 2: MISTRAL_PICTURE, 3: LONG_TEXT})
        asked = []

        def ask(image, fmt, text):
            asked.append(text[:10])
            return pv.PageVisual(visual=False, category="text", by="model")

        results, stats = pv.classify_pages(derivatives, storage, ask, concurrency=2)

        assert results == {
            "bucket/s1/derivatives/image/image_page1.png": pv.PageVisual(False, "text", "model"),
            "bucket/s1/derivatives/image/image_page2.png": pv.PageVisual(True, "picture", "rule"),
            "bucket/s1/derivatives/image/image_page3.png": pv.PageVisual(False, "text", "model"),
        }
        assert len(asked) == 2
        assert stats == {
            "pages": 3,
            "classified": 3,
            "by_rule": 1,
            "by_model": 2,
            "failed": 0,
            "visual": 1,
            "text": 2,
            "skipped": 0,
            "not_run": 0,
            "failed_in_a_row": 0,
            "aborted": False,
            "stopped": False,
        }
        # The image of a rule page is never downloaded.
        assert "bucket/s1/derivatives/image/image_page2.png" not in storage.fetched

    def test_pages_already_classified_are_skipped_unless_forced(self):
        records = _records(2)
        records[0].update(visual=True, visual_category="photo", visual_by="model")
        derivatives = {"image": records, "page_text": _texts(2)}
        storage = FakeStorage({1: LONG_TEXT, 2: LONG_TEXT})
        ask = MagicMock(return_value=pv.PageVisual(False, "text", "model"))

        results, stats = pv.classify_pages(derivatives, storage, ask)
        assert list(results) == ["bucket/s1/derivatives/image/image_page2.png"]
        assert stats["skipped"] == 1

        results, _ = pv.classify_pages(derivatives, storage, ask, force=True)
        assert len(results) == 2

    def test_a_failed_page_gets_no_result(self):
        derivatives = {"image": _records(2), "page_text": _texts(2)}
        storage = FakeStorage({1: LONG_TEXT, 2: LONG_TEXT})

        def ask(image, fmt, text):
            if image.endswith(b"image_page1.png"):
                return None
            return pv.PageVisual(True, "photo", "model")

        results, stats = pv.classify_pages(derivatives, storage, ask)

        assert list(results) == ["bucket/s1/derivatives/image/image_page2.png"]
        assert stats["failed"] == 1 and stats["classified"] == 1

    def test_an_image_that_cannot_be_downloaded_is_a_failed_page(self):
        derivatives = {"image": _records(1), "page_text": _texts(1)}

        class Broken(FakeStorage):
            def download_from_path(self, path):
                if "/image/" in path:
                    raise RuntimeError("storage down")
                return super().download_from_path(path)

        ask = MagicMock()
        results, stats = pv.classify_pages(derivatives, Broken({1: LONG_TEXT}), ask)

        assert results == {} and stats["failed"] == 1
        ask.assert_not_called()

    def test_a_page_without_a_text_record_is_asked_with_no_text(self):
        derivatives = {"image": _records(1)}
        ask = MagicMock(return_value=pv.PageVisual(False, "text", "model"))

        results, _ = pv.classify_pages(derivatives, FakeStorage({}), ask)

        assert list(results.values()) == [pv.PageVisual(False, "text", "model")]
        assert ask.call_args[0][2] == ""

    def test_each_page_sees_the_callers_context(self):
        """The model call needs the task's billing and key-cache context."""
        import contextvars

        var = contextvars.ContextVar("caller", default=None)
        token = var.set("task-context")
        seen = []
        try:
            derivatives = {"image": _records(3), "page_text": _texts(3)}

            def ask(image, fmt, text):
                seen.append(var.get())
                return pv.PageVisual(False, "text", "model")

            pv.classify_pages(
                derivatives,
                FakeStorage({1: LONG_TEXT, 2: LONG_TEXT, 3: LONG_TEXT}),
                ask,
                concurrency=3,
            )
        finally:
            var.reset(token)

        assert seen == ["task-context"] * 3

    def test_a_source_without_page_images_has_nothing_to_classify(self):
        results, stats = pv.classify_pages({"page_text": _texts(2)}, FakeStorage({}), MagicMock())

        assert results == {} and stats["pages"] == 0


class TestMerge:
    def test_flags_are_written_onto_the_matching_records(self):
        derivatives = {"image": _records(2), "page_text": _texts(2)}
        results = {
            "bucket/s1/derivatives/image/image_page2.png": pv.PageVisual(True, "chart", "model")
        }

        merged = pv.merge_page_visuals(derivatives, results)

        assert merged["image"][0] == derivatives["image"][0]
        assert merged["image"][1] == {
            **derivatives["image"][1],
            "visual": True,
            "visual_category": "chart",
            "visual_by": "model",
        }
        assert merged["page_text"] == derivatives["page_text"]
        assert "visual" not in derivatives["image"][1]  # the input is not changed

    def test_a_result_for_an_image_that_was_replaced_is_dropped(self):
        derivatives = {"image": _records(1)}
        results = {
            "bucket/old/derivatives/image/image_page1.png": pv.PageVisual(True, "photo", "model")
        }

        assert pv.merge_page_visuals(derivatives, results) == derivatives


class TestCounts:
    def test_counts_over_image_records(self):
        records = _records(4)
        records[0].update(visual=True)
        records[1].update(visual=False)
        records[2].update(visual=True)

        assert pv.count_page_visuals({"image": records}) == {
            "pages": 4,
            "visual": 2,
            "text": 1,
            "unclassified": 1,
        }


class TestKbOptions:
    def test_the_kb_config_overrides_the_project_settings(self, monkeypatch):
        settings = {"PAGE_VISUAL_MODEL": "project-model", "PAGE_VISUAL_REASONING_EFFORT": "low"}
        monkeypatch.setattr(pv, "get_setting", settings.get)

        assert pv.classifier_options({}) == ("project-model", "low")
        assert pv.classifier_options(
            {"page_visuals": {"model": "kb-model", "reasoning_effort": "none"}}
        ) == ("kb-model", "none")
        assert pv.classifier_options({"page_visuals": {"model": "kb-model"}}) == ("kb-model", "low")

    def test_an_empty_effort_setting_sends_none(self, monkeypatch):
        settings = {"PAGE_VISUAL_MODEL": "m", "PAGE_VISUAL_REASONING_EFFORT": ""}
        monkeypatch.setattr(pv, "get_setting", settings.get)

        assert pv.classifier_options(None) == ("m", None)

    @pytest.mark.parametrize(
        "config, error",
        [
            ({"page_visuals": None}, None),
            ({"page_visuals": {}}, None),
            ({"page_visuals": {"model": "gpt-5.4-mini", "reasoning_effort": "low"}}, None),
            (
                # Shut down by OpenAI on 2026-12-11: no longer offered.
                {"page_visuals": {"model": "gpt-5-mini"}},
                (
                    "retrieval_config.page_visuals.model must be a vision model from "
                    "PAGE_VISUAL_MODEL's choices"
                ),
            ),
            ({"page_visuals": {"model": "lyceum/z-ai/glm-5.3-flash"}}, None),
            (
                {"page_visuals": {"model": "lyceum/z-ai/glm-5.3"}},
                (
                    "retrieval_config.page_visuals.model must be a vision model from "
                    "PAGE_VISUAL_MODEL's choices"
                ),
            ),
            (
                {"page_visuals": {"model": "no-such-model"}},
                (
                    "retrieval_config.page_visuals.model must be a vision model from "
                    "PAGE_VISUAL_MODEL's choices"
                ),
            ),
            (
                {"page_visuals": {"reasoning_effort": "lowest"}},
                (
                    "retrieval_config.page_visuals.reasoning_effort must be one of: "
                    "none, minimal, low, medium, high"
                ),
            ),
            ({"page_visuals": "m"}, "retrieval_config.page_visuals must be an object"),
            (
                {"page_visuals": {"model": 3}},
                "retrieval_config.page_visuals.model must be a non-empty string",
            ),
            (
                {"page_visuals": {"model": ""}},
                "retrieval_config.page_visuals.model must be a non-empty string",
            ),
            (
                {"page_visuals": {"reasoning_effort": 1}},
                "retrieval_config.page_visuals.reasoning_effort must be a non-empty string",
            ),
        ],
    )
    def test_the_kb_options_are_validated(self, config, error):
        from agentic_project_service.routes.knowledge_bases import _config_shape_error

        assert _config_shape_error({"retrieval_config": config}) == error


# ------------------------------------------------- dispatch after indexing


class TestIndexingHook:
    @pytest.fixture
    def queued(self, monkeypatch):
        from agentic_project_service.tasks import page_visuals as task_mod

        calls = []
        monkeypatch.setattr(
            task_mod.classify_source_page_visuals,
            "delay",
            lambda sid, knowledge_base_id=None: calls.append((sid, knowledge_base_id)),
        )
        return calls

    def test_an_auto_kb_queues_the_source(self, queued):
        from agentic_project_service.tasks.indexing import _dispatch_page_visuals

        _dispatch_page_visuals({"retrieval_config": {"context_mode": "auto"}}, "kb-1", "src-1")

        assert queued == [("src-1", "kb-1")]

    @pytest.mark.parametrize(
        "kb",
        [
            {"retrieval_config": {"context_mode": "image"}},
            {"retrieval_config": {}},
            {"retrieval_config": "broken"},
            None,
        ],
    )
    def test_other_kbs_queue_nothing(self, queued, kb):
        from agentic_project_service.tasks.indexing import _dispatch_page_visuals

        _dispatch_page_visuals(kb, "kb-1", "src-1")

        assert queued == []

    def test_a_failed_dispatch_does_not_raise(self, monkeypatch):
        from agentic_project_service.tasks import page_visuals as task_mod
        from agentic_project_service.tasks.indexing import _dispatch_page_visuals

        def boom(*args, **kwargs):
            raise RuntimeError("broker down")

        monkeypatch.setattr(task_mod.classify_source_page_visuals, "delay", boom)

        _dispatch_page_visuals({"retrieval_config": {"context_mode": "auto"}}, "kb-1", "src-1")


class TestCircuitBreakerAndBatches:
    def test_classification_stops_after_consecutive_failures(self):
        derivatives = {"image": _records(30), "page_text": _texts(30)}
        storage = FakeStorage({p: LONG_TEXT for p in range(1, 31)})
        ask = MagicMock(return_value=None)

        results, stats = pv.classify_pages(
            derivatives, storage, ask, concurrency=1, max_consecutive_failures=5
        )

        assert results == {}
        assert ask.call_count == 5
        assert stats["aborted"] is True
        assert stats["failed"] == 5 and stats["not_run"] == 25

    def test_a_success_resets_the_failure_count(self):
        derivatives = {"image": _records(12), "page_text": _texts(12)}
        storage = FakeStorage({p: LONG_TEXT for p in range(1, 13)})
        outcomes = iter([None, None, None, None, pv.PageVisual(False, "text", "model")] * 3)
        ask = MagicMock(side_effect=lambda *a: next(outcomes))

        _, stats = pv.classify_pages(
            derivatives, storage, ask, concurrency=1, max_consecutive_failures=5
        )

        assert stats["aborted"] is False and ask.call_count == 12

    def test_results_are_handed_over_batch_by_batch(self):
        derivatives = {"image": _records(7), "page_text": _texts(7)}
        storage = FakeStorage({p: LONG_TEXT for p in range(1, 8)})
        ask = MagicMock(return_value=pv.PageVisual(False, "text", "model"))
        batches = []

        pv.classify_pages(
            derivatives, storage, ask, batch_size=3, on_batch=lambda r: batches.append(len(r))
        )

        assert batches == [3, 3, 1]

    def test_a_batch_callback_can_stop_the_run(self):
        derivatives = {"image": _records(7), "page_text": _texts(7)}
        storage = FakeStorage({p: LONG_TEXT for p in range(1, 8)})
        ask = MagicMock(return_value=pv.PageVisual(False, "text", "model"))

        _, stats = pv.classify_pages(
            derivatives, storage, ask, batch_size=3, on_batch=lambda r: False
        )

        assert ask.call_count == 3
        assert stats["stopped"] is True and stats["not_run"] == 4


class TestStreakAndTicks:
    def test_the_stats_count_the_streak_that_stopped_the_run(self):
        derivatives = {"image": _records(9), "page_text": _texts(9)}
        storage = FakeStorage({p: LONG_TEXT for p in range(1, 10)})
        outcomes = iter([None, None, pv.PageVisual(False, "text", "model")] + [None] * 6)
        ask = MagicMock(side_effect=lambda *a: next(outcomes))

        _, stats = pv.classify_pages(
            derivatives, storage, ask, concurrency=1, max_consecutive_failures=5
        )

        assert stats["failed"] == 7 and stats["failed_in_a_row"] == 5

    def test_a_tick_runs_while_a_slow_batch_is_classified(self):
        import time

        derivatives = {"image": _records(2), "page_text": _texts(2)}
        storage = FakeStorage({1: LONG_TEXT, 2: LONG_TEXT})

        def slow(*a):
            time.sleep(0.3)
            return pv.PageVisual(False, "text", "model")

        ticks = []
        pv.classify_pages(
            derivatives,
            storage,
            slow,
            concurrency=1,
            on_tick=lambda: ticks.append(1),
            tick_seconds=0.05,
        )

        assert len(ticks) >= 3
