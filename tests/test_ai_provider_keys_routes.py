"""Tests for /api/ai-provider-keys — CRUD, batch PUT, and validate endpoint.

Every key here is invented. The tests that run the real validator mock its
HTTP answers with ``responses`` (an unregistered URL raises instead of
reaching the network).
"""

import logging

import pytest
import responses
from cryptography.fernet import Fernet

from agentic_project_service.services import encryption
from agentic_project_service.services.provider_validator import (
    LYCEUM_BAD_KEY_TYPE,
    LYCEUM_DEFAULT_API_BASE,
    validate_provider_key,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

BASE = "/api/ai-provider-keys"
LYCEUM_MODELS_URL = f"{LYCEUM_DEFAULT_API_BASE}/models"
VALIDATOR = "agentic_project_service.routes.ai_provider_keys.validate_provider_key"
SECRET = "FAKEKEYAAAA"


@pytest.fixture(autouse=True)
def encryption_key(monkeypatch):
    """A throwaway Fernet key: saving a key encrypts it."""
    monkeypatch.setenv("API_KEY_ENCRYPTION_KEY", Fernet.generate_key().decode())
    monkeypatch.setattr(encryption, "_fernet", None)


@pytest.fixture
def default_lyceum_base(monkeypatch):
    monkeypatch.delenv("LYCEUM_API_BASE", raising=False)


def _post_key(client, auth_headers, provider: str, api_key: str):
    return client.post(BASE, json={"provider": provider, "api_key": api_key}, headers=auth_headers)


# ---------------------------------------------------------------------------
# GET — list
# ---------------------------------------------------------------------------


class TestListKeys:
    def test_empty_list_returns_empty_array(self, client, mock_auth, auth_headers):
        resp = client.get(BASE, headers=auth_headers)
        assert resp.status_code == 200
        assert resp.get_json() == []


# ---------------------------------------------------------------------------
# POST — single upsert
# ---------------------------------------------------------------------------


class TestPostKey:
    def test_post_new_key_returns_201(self, client, mock_auth, auth_headers, mocker):
        mocker.patch(
            "agentic_project_service.routes.ai_provider_keys.validate_provider_key",
            return_value=_ok_result(),
        )
        resp = _post_key(client, auth_headers, "openai", "sk-valid")
        assert resp.status_code == 201
        data = resp.get_json()
        assert data["provider"] == "openai"
        assert data["is_valid"] is True
        assert "masked_key" in data

    def test_post_replace_key_returns_200(self, client, mock_auth, auth_headers, mocker):
        mocker.patch(
            "agentic_project_service.routes.ai_provider_keys.validate_provider_key",
            return_value=_ok_result(),
        )
        _post_key(client, auth_headers, "openai", "sk-first")
        resp = _post_key(client, auth_headers, "openai", "sk-second")
        assert resp.status_code == 200
        # Only one row should exist
        list_resp = client.get(BASE, headers=auth_headers)
        assert len(list_resp.get_json()) == 1

    def test_post_disallowed_provider_returns_400(self, client, mock_auth, auth_headers):
        resp = _post_key(client, auth_headers, "mistral", "some-key")
        assert resp.status_code == 400
        assert "Unknown provider" in resp.get_json()["error"]

    def test_post_provider_401_returns_400_with_field_error(
        self, client, mock_auth, auth_headers, mocker
    ):
        from agentic_project_service.services.provider_validator import ValidationResult

        mocker.patch(
            "agentic_project_service.routes.ai_provider_keys.validate_provider_key",
            return_value=ValidationResult(ok=False, provider_status=401, error="Unauthorized"),
        )
        resp = _post_key(client, auth_headers, "openai", "sk-bad")
        assert resp.status_code == 400
        body = resp.get_json()
        assert "fields" in body
        assert "openai" in body["fields"]

    def test_post_provider_503_stores_row_as_invalid(self, client, mock_auth, auth_headers, mocker):
        from agentic_project_service.services.provider_validator import ValidationResult

        mocker.patch(
            "agentic_project_service.routes.ai_provider_keys.validate_provider_key",
            return_value=ValidationResult(
                ok=False, provider_status=503, error="Service unavailable"
            ),
        )
        resp = _post_key(client, auth_headers, "openai", "sk-flaky")
        assert resp.status_code == 201
        data = resp.get_json()
        assert data["is_valid"] is False
        assert data["last_validated_at"] is None

    def test_post_berget_key_is_stored(self, client, mock_auth, auth_headers, mocker):
        mocker.patch(
            "agentic_project_service.routes.ai_provider_keys.validate_provider_key",
            return_value=_ok_result(),
        )
        resp = _post_key(client, auth_headers, "berget", "berget-valid")
        assert resp.status_code == 201
        data = resp.get_json()
        assert data["provider"] == "berget"
        assert data["is_valid"] is True

    def test_post_berget_402_is_rejected_not_stored(self, client, mock_auth, auth_headers, mocker):
        """Berget answers 402 for a well-formed key it has no account for: the
        save must fail with Berget's message, not store a dead row."""
        from agentic_project_service.services.provider_validator import ValidationResult

        mocker.patch(
            "agentic_project_service.routes.ai_provider_keys.validate_provider_key",
            return_value=ValidationResult(
                ok=False,
                provider_status=402,
                error="Provider returned 402: No subscription found for this API key.",
                key_rejected=True,
            ),
        )
        resp = _post_key(client, auth_headers, "berget", "berget-unknown")
        assert resp.status_code == 400
        assert "No subscription found" in resp.get_json()["fields"]["berget"]
        assert client.get(BASE, headers=auth_headers).get_json() == []

    def test_post_lyceum_key_is_stored(self, client, mock_auth, auth_headers, mocker):
        mocker.patch(
            "agentic_project_service.routes.ai_provider_keys.validate_provider_key",
            return_value=_ok_result(),
        )
        resp = _post_key(client, auth_headers, "lyceum", "lk_valid")
        assert resp.status_code == 201
        data = resp.get_json()
        assert data["provider"] == "lyceum"
        assert data["is_valid"] is True

    def test_post_lyceum_bad_key_is_rejected_not_stored(
        self, client, mock_auth, auth_headers, mocker
    ):
        """Lyceum's own 401 for a key it does not accept fails the save."""
        from agentic_project_service.services.provider_validator import ValidationResult

        mocker.patch(
            "agentic_project_service.routes.ai_provider_keys.validate_provider_key",
            return_value=ValidationResult(
                ok=False,
                provider_status=401,
                error="Provider returned 401: not authenticated",
            ),
        )
        resp = _post_key(client, auth_headers, "lyceum", "lk_bad")
        assert resp.status_code == 400
        assert "not authenticated" in resp.get_json()["fields"]["lyceum"]
        assert client.get(BASE, headers=auth_headers).get_json() == []

    def test_post_lyceum_401_that_is_not_lyceums_answer_stores_row_as_invalid(
        self, client, mock_auth, auth_headers, mocker
    ):
        """A 401 without Lyceum's JSON error (a proxy, a wrong API base) says
        nothing about the key: the row is saved, marked as not validated."""
        from agentic_project_service.services.provider_validator import ValidationResult

        mocker.patch(
            "agentic_project_service.routes.ai_provider_keys.validate_provider_key",
            return_value=ValidationResult(
                ok=False,
                provider_status=401,
                error="Provider returned 401",
                not_a_key_verdict=True,
            ),
        )
        resp = _post_key(client, auth_headers, "lyceum", "lk_unknown")
        assert resp.status_code == 201
        data = resp.get_json()
        assert data["is_valid"] is False
        assert data["last_validated_at"] is None

    def test_post_missing_fields_returns_400(self, client, mock_auth, auth_headers):
        resp = client.post(BASE, json={"provider": "openai"}, headers=auth_headers)
        assert resp.status_code == 400

    def test_post_non_string_key_returns_400(self, client, mock_auth, auth_headers):
        resp = client.post(
            BASE, json={"provider": "openai", "api_key": 12345}, headers=auth_headers
        )
        assert resp.status_code == 400

    @pytest.mark.parametrize("provider", ["openai", "berget", "lyceum"])
    @pytest.mark.parametrize(
        "key",
        [f"lyc-{SECRET}\nBBBB", f"lyc-{SECRET}\u200bBBBB", f"lyc-{SECRET} BBBB"],
        ids=["line-break", "zero-width-space", "space"],
    )
    def test_post_mangled_key_is_refused_before_any_request(
        self, client, mock_auth, auth_headers, mocker, provider, key
    ):
        """A key wrapped across lines, or with an invisible character in it,
        answers 400 and reaches neither the provider nor the log."""
        validator = mocker.patch(VALIDATOR)
        resp = _post_key(client, auth_headers, provider, key)

        assert resp.status_code == 400
        assert "API key contains" in resp.get_json()["fields"][provider]
        assert SECRET not in resp.get_data(as_text=True)
        validator.assert_not_called()
        assert client.get(BASE, headers=auth_headers).get_json() == []

    def test_post_strips_outer_whitespace(self, client, mock_auth, auth_headers, mocker):
        validator = mocker.patch(VALIDATOR, return_value=_ok_result())
        resp = _post_key(client, auth_headers, "lyceum", "  lk-valid\r\n")
        assert resp.status_code == 201
        validator.assert_called_once_with("lyceum", "lk-valid")

    def test_post_valid_key_has_no_validation_error(self, client, mock_auth, auth_headers, mocker):
        mocker.patch(VALIDATOR, return_value=_ok_result())
        resp = _post_key(client, auth_headers, "lyceum", "lk-valid")
        assert resp.get_json()["validation_error"] is None

    def test_post_soft_fail_returns_the_reason_and_logs_a_warning(
        self, client, mock_auth, auth_headers, mocker, caplog
    ):
        """A key stored as not validated says why, in the response and in the
        log (provider and status; never the key)."""
        from agentic_project_service.services.provider_validator import ValidationResult

        mocker.patch(
            VALIDATOR,
            return_value=ValidationResult(
                ok=False, provider_status=503, error="Provider returned 503: overloaded"
            ),
        )
        with caplog.at_level(logging.WARNING, logger="agentic_project_service"):
            resp = _post_key(client, auth_headers, "lyceum", f"lk-{SECRET}")

        assert resp.status_code == 201
        data = resp.get_json()
        assert data["is_valid"] is False
        assert data["validation_error"] == "Provider returned 503: overloaded"
        (warning,) = [
            r
            for r in caplog.records
            if r.levelno == logging.WARNING and "stored as not validated" in r.getMessage()
        ]
        assert "lyceum" in warning.getMessage()
        assert "503" in warning.getMessage()
        assert SECRET not in caplog.text


# ---------------------------------------------------------------------------
# PUT — batch upsert
# ---------------------------------------------------------------------------


class TestBatchPutKeys:
    def test_put_batch_upserts_multiple_atomically(self, client, mock_auth, auth_headers, mocker):
        mocker.patch(
            "agentic_project_service.routes.ai_provider_keys.validate_provider_key",
            return_value=_ok_result(),
        )
        resp = client.put(
            BASE,
            json={"openai": "sk-oai", "anthropic": "sk-ant"},
            headers=auth_headers,
        )
        assert resp.status_code == 200
        providers = {r["provider"] for r in resp.get_json()}
        assert providers == {"openai", "anthropic"}

    def test_put_with_one_bad_provider_rolls_back_all(
        self, client, mock_auth, auth_headers, mocker
    ):
        from agentic_project_service.services.provider_validator import ValidationResult

        call_count = {"n": 0}

        def _side_effect(provider, api_key):
            call_count["n"] += 1
            if provider == "anthropic":
                return ValidationResult(ok=False, provider_status=401, error="Bad key")
            return _ok_result()

        mocker.patch(
            "agentic_project_service.routes.ai_provider_keys.validate_provider_key",
            side_effect=_side_effect,
        )
        resp = client.put(
            BASE,
            json={"openai": "sk-oai", "anthropic": "sk-bad"},
            headers=auth_headers,
        )
        assert resp.status_code == 400
        body = resp.get_json()
        assert "fields" in body
        assert "anthropic" in body["fields"]

        # No rows should have been committed
        list_resp = client.get(BASE, headers=auth_headers)
        assert list_resp.get_json() == []

    def test_put_does_not_clear_unspecified_providers(
        self, client, mock_auth, auth_headers, mocker
    ):
        mocker.patch(
            "agentic_project_service.routes.ai_provider_keys.validate_provider_key",
            return_value=_ok_result(),
        )
        # Seed openai + anthropic
        client.put(
            BASE,
            json={"openai": "sk-oai", "anthropic": "sk-ant"},
            headers=auth_headers,
        )
        # PUT only google — openai + anthropic must persist
        resp = client.put(BASE, json={"google": "google-key"}, headers=auth_headers)
        assert resp.status_code == 200

        list_resp = client.get(BASE, headers=auth_headers)
        providers = {r["provider"] for r in list_resp.get_json()}
        assert providers == {"openai", "anthropic", "google"}

    @responses.activate
    def test_put_lyceum_key_runs_the_lyceum_check_and_is_stored(
        self, client, mock_auth, auth_headers, default_lyceum_base
    ):
        """The batch PUT provisioning uses, through the real Lyceum check: the
        key is stripped (a trailing newline used to reach the header), sent
        once to GET /models, and stored valid."""
        responses.get(LYCEUM_MODELS_URL, json={"object": "list", "data": []}, status=200)

        resp = client.put(BASE, json={"lyceum": "lk-valid\n"}, headers=auth_headers)

        assert resp.status_code == 200
        (row,) = resp.get_json()
        assert row["provider"] == "lyceum"
        assert row["is_valid"] is True
        assert row["validation_error"] is None
        (call,) = responses.calls
        assert call.request.headers["Authorization"] == "Bearer lk-valid"

    @responses.activate
    def test_put_lyceum_bad_key_rolls_back_the_batch(
        self, client, mock_auth, auth_headers, mocker, default_lyceum_base
    ):
        responses.get(
            LYCEUM_MODELS_URL,
            json={
                "error": {
                    "message": "not authenticated",
                    "type": LYCEUM_BAD_KEY_TYPE,
                    "param": None,
                }
            },
            status=401,
        )
        def validate(provider, api_key):
            return _ok_result() if provider == "openai" else validate_provider_key(provider, api_key)

        mocker.patch(VALIDATOR, side_effect=validate)

        resp = client.put(BASE, json={"openai": "sk-oai", "lyceum": "lk-bad"}, headers=auth_headers)

        assert resp.status_code == 400
        assert "not authenticated" in resp.get_json()["fields"]["lyceum"]
        assert client.get(BASE, headers=auth_headers).get_json() == []

    @responses.activate
    def test_put_soft_failed_lyceum_key_is_stored_with_its_reason(
        self, client, mock_auth, auth_headers, default_lyceum_base, caplog
    ):
        responses.get(LYCEUM_MODELS_URL, body="upstream trouble", status=503)

        with caplog.at_level(logging.WARNING, logger="agentic_project_service"):
            resp = client.put(BASE, json={"lyceum": "lk-some"}, headers=auth_headers)

        assert resp.status_code == 200
        (row,) = resp.get_json()
        assert row["is_valid"] is False
        assert row["validation_error"] == "Provider returned 503"
        assert any(
            "stored as not validated" in r.getMessage() and "503" in r.getMessage()
            for r in caplog.records
        )

    @responses.activate
    def test_put_mangled_key_fails_the_batch_before_any_request(
        self, client, mock_auth, auth_headers
    ):
        resp = client.put(
            BASE,
            json={"openai": "sk-oai", "lyceum": f"lk-{SECRET}\nBBBB"},
            headers=auth_headers,
        )

        assert resp.status_code == 400
        body = resp.get_json()
        assert set(body["fields"]) == {"lyceum"}
        assert "API key contains" in body["fields"]["lyceum"]
        assert SECRET not in resp.get_data(as_text=True)
        assert len(responses.calls) == 0
        assert client.get(BASE, headers=auth_headers).get_json() == []

    def test_put_non_string_value_returns_400(self, client, mock_auth, auth_headers, mocker):
        validator = mocker.patch(VALIDATOR)
        resp = client.put(BASE, json={"lyceum": 12345}, headers=auth_headers)
        assert resp.status_code == 400
        validator.assert_not_called()

    def test_put_null_values_are_noop(self, client, mock_auth, auth_headers, mocker):
        mocker.patch(
            "agentic_project_service.routes.ai_provider_keys.validate_provider_key",
            return_value=_ok_result(),
        )
        # Seed openai
        _post_key(client, auth_headers, "openai", "sk-oai")
        # PUT with null anthropic — openai must still be there, anthropic must not appear
        resp = client.put(BASE, json={"anthropic": None}, headers=auth_headers)
        assert resp.status_code == 200
        list_resp = client.get(BASE, headers=auth_headers)
        providers = {r["provider"] for r in list_resp.get_json()}
        assert "openai" in providers
        assert "anthropic" not in providers


# ---------------------------------------------------------------------------
# DELETE
# ---------------------------------------------------------------------------


class TestDeleteKey:
    def test_delete_removes_row_and_returns_204(self, client, mock_auth, auth_headers, mocker):
        mocker.patch(
            "agentic_project_service.routes.ai_provider_keys.validate_provider_key",
            return_value=_ok_result(),
        )
        _post_key(client, auth_headers, "openai", "sk-oai")
        resp = client.delete(f"{BASE}/openai", headers=auth_headers)
        assert resp.status_code == 204

        list_resp = client.get(BASE, headers=auth_headers)
        assert list_resp.get_json() == []

    def test_delete_nonexistent_provider_is_idempotent(self, client, mock_auth, auth_headers):
        # Provider allowed but row doesn't exist — still 204
        resp = client.delete(f"{BASE}/openai", headers=auth_headers)
        assert resp.status_code == 204

    def test_delete_unknown_provider_returns_400(self, client, mock_auth, auth_headers):
        resp = client.delete(f"{BASE}/mistral", headers=auth_headers)
        assert resp.status_code == 400


# ---------------------------------------------------------------------------
# POST /validate
# ---------------------------------------------------------------------------


class TestValidateEndpoint:
    def test_validate_valid_key_returns_is_valid_true(
        self, client, mock_auth, auth_headers, mocker
    ):
        mocker.patch(
            "agentic_project_service.routes.ai_provider_keys.validate_provider_key",
            return_value=_ok_result(),
        )
        resp = client.post(
            f"{BASE}/validate",
            json={"provider": "openai", "api_key": "sk-test"},
            headers=auth_headers,
        )
        assert resp.status_code == 200
        assert resp.get_json()["is_valid"] is True

    def test_validate_bad_key_returns_is_valid_false(self, client, mock_auth, auth_headers, mocker):
        from agentic_project_service.services.provider_validator import ValidationResult

        mocker.patch(
            "agentic_project_service.routes.ai_provider_keys.validate_provider_key",
            return_value=ValidationResult(ok=False, provider_status=401, error="Unauthorized"),
        )
        resp = client.post(
            f"{BASE}/validate",
            json={"provider": "openai", "api_key": "sk-bad"},
            headers=auth_headers,
        )
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["is_valid"] is False
        assert "error" in data

    def test_validate_does_not_store_row(self, client, mock_auth, auth_headers, mocker):
        mocker.patch(
            "agentic_project_service.routes.ai_provider_keys.validate_provider_key",
            return_value=_ok_result(),
        )
        client.post(
            f"{BASE}/validate",
            json={"provider": "openai", "api_key": "sk-test"},
            headers=auth_headers,
        )
        list_resp = client.get(BASE, headers=auth_headers)
        assert list_resp.get_json() == []

    @responses.activate
    @pytest.mark.parametrize(
        "key",
        [f"lk-{SECRET}\u200bBBBB", f"lk-{SECRET}\nBBBB"],
        ids=["zero-width-space", "line-break"],
    )
    def test_validate_mangled_key_returns_400_not_500(self, client, mock_auth, auth_headers, key):
        """A zero-width space used to reach requests' header encoding and
        answer 500."""
        resp = client.post(
            f"{BASE}/validate", json={"provider": "lyceum", "api_key": key}, headers=auth_headers
        )
        assert resp.status_code == 400
        assert resp.get_json()["is_valid"] is False
        assert SECRET not in resp.get_data(as_text=True)
        assert len(responses.calls) == 0

    def test_validate_unknown_provider_returns_400(self, client, mock_auth, auth_headers):
        resp = client.post(
            f"{BASE}/validate", json={"provider": "mistral", "api_key": "key"}, headers=auth_headers
        )
        assert resp.status_code == 400


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ok_result():
    from agentic_project_service.services.provider_validator import ValidationResult

    return ValidationResult(ok=True, provider_status=200, error=None)
