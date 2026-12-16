"""Supabase Storage service for the project service.

Handles file uploads, downloads, and bucket management via the project's
Supabase Storage API.
"""

import hashlib
import logging
import os
import random
import re
import time
from urllib.parse import quote

from anyascii import anyascii
import httpx

logger = logging.getLogger(__name__)


def _reported_status(response: httpx.Response) -> int:
    """The status an error answer stands for.

    storage-api answers some errors, such as a missing object or bucket, or an
    object the caller's storage policies deny, with HTTP 400 and the real
    status as a string in the JSON body's ``statusCode``.
    """
    if response.status_code == 400:
        try:
            code = response.json().get("statusCode")
        except Exception:
            code = None
        if isinstance(code, str) and code.isdigit():
            return int(code)
    return response.status_code


# A download Storage refused for a moment may be asked again: 429 is what
# Storage answers when its database has no connection free; 502/503/504 come
# from a proxy in front of it. Retrying is opt-in (``download``'s
# ``retry_delays``): background work such as indexing passes
# DOWNLOAD_RETRY_DELAYS, while interactive callers keep a single try so an
# overload does not turn into gateway timeouts and more load.
DOWNLOAD_RETRY_STATUSES = frozenset({429, 502, 503, 504})
DOWNLOAD_RETRY_DELAYS = (1.0, 2.0, 4.0, 8.0)

# Transport errors that may pass. Others (an unsupported protocol, a redirect
# loop) will fail the same way every time.
_TRANSIENT_TRANSPORT_ERRORS = (
    httpx.TimeoutException,
    httpx.NetworkError,
    httpx.RemoteProtocolError,
)


class StorageError(Exception):
    """Raised when a storage operation fails.

    ``status_code`` is the HTTP status Storage answered with, or None when no
    answer came back (a transport error) or the request was never sent.
    ``reported_status`` is the status the answer stands for (see
    :func:`_reported_status`); it is ``status_code`` unless the body says
    otherwise.
    """

    def __init__(
        self,
        message: str = "",
        status_code: int | None = None,
        *,
        reported_status: int | None = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.reported_status = reported_status if reported_status is not None else status_code

    @classmethod
    def from_response(cls, message: str, response: httpx.Response) -> "StorageError":
        """An error for Storage's ``response``; ``message`` should say what failed."""
        return cls(
            f"{message}: {response.text}",
            response.status_code,
            reported_status=_reported_status(response),
        )


def is_transient_storage_error(err: "StorageError") -> bool:
    """Whether Storage may serve the request if asked again: a refusal in
    ``DOWNLOAD_RETRY_STATUSES``, or no answer because of a transport error
    that may pass. An error with no status and no such cause (an invalid path,
    a request never sent) is final."""
    if err.status_code is None:
        return isinstance(err.__cause__, _TRANSIENT_TRANSPORT_ERRORS)
    return err.reported_status in DOWNLOAD_RETRY_STATUSES


def _object_url_path(bucket_id: str, path: str = "") -> str:
    """``bucket/path`` for an object URL, refusing anything that would name
    another bucket once the URL is resolved.

    httpx removes ``.``/``..`` segments before sending, so ``../other/x`` or a
    bucket of ``x/../other`` would reach a different bucket; both are refused.
    The bucket is percent-encoded. The path is passed through as given, so
    existing object keys, and callers that pass an already-escaped key, keep
    the request form they have always had: httpx then percent-encodes only
    what a URL path cannot hold (a space, a non-ASCII letter, ``"``, ``<``),
    refuses control characters, and leaves ``%`` escapes, sub-delimiters such
    as ``+``/``&``, and ``;`` as they are. A caller that takes object names
    from elsewhere must refuse or encode ``?``, ``#`` and ``%`` itself (the
    agent storage tools do).
    """
    if not bucket_id or bucket_id in (".", "..") or "/" in bucket_id:
        raise StorageError(f"Invalid bucket name: {bucket_id!r}")
    if any(segment in (".", "..") for segment in path.split("/")):
        raise StorageError(f"Invalid object path: {path!r}")
    return f"{quote(bucket_id, safe='')}/{path}" if path else quote(bucket_id, safe="")


class SupabaseStorage:
    """Client for Supabase Storage API."""

    def __init__(
        self,
        url: str | None = None,
        service_key: str | None = None,
        public_url: str | None = None,
        bearer: str | None = None,
    ):
        """Initialize the storage client.

        ``bearer`` makes Storage authorize as that JWT (an end user, whose
        storage policies then apply) instead of the service role. The service
        key still goes in ``apikey`` for the gateway, which only checks that a
        project key is present.
        """
        self.service_key = service_key or os.getenv("SERVICE_ROLE_KEY")

        if not self.service_key:
            raise ValueError("SERVICE_ROLE_KEY is required for storage operations")

        # STORAGE_URL bypasses Kong for direct storage-api access (K8s mode)
        storage_url_direct = os.getenv("STORAGE_URL")
        if storage_url_direct:
            self.url = storage_url_direct.rstrip("/")
            self.storage_url = self.url  # Already points to storage-api root
        else:
            self.url = (url or os.getenv("SUPABASE_URL", "http://kong:8000")).rstrip("/")
            self.storage_url = f"{self.url}/storage/v1"
        if bearer == "":
            # An end user with no token must never fall back to the service key.
            raise ValueError("bearer must be a token, or None for the service role")
        self.headers = {
            "Authorization": f"Bearer {bearer if bearer is not None else self.service_key}",
            "apikey": self.service_key,
        }

        # Public URL for externally-reachable signed URLs (e.g. for LLM providers)
        _public = public_url or os.getenv("STORAGE_PUBLIC_URL", "")
        self.public_storage_url: str | None = (
            f"{_public.rstrip('/')}/storage/v1" if _public else None
        )

    def _request(
        self, method: str, path: str, *, log_failure: bool = True, **kwargs
    ) -> httpx.Response:
        """Make a request to the Storage API.

        ``log_failure=False`` leaves logging a transport error to the caller.
        """
        url = f"{self.storage_url}{path}"
        headers = {**self.headers, **kwargs.pop("headers", {})}

        try:
            response = httpx.request(method, url, headers=headers, timeout=30, **kwargs)
            return response
        except httpx.RequestError as e:
            if log_failure:
                logger.error(f"Storage request failed: {e}")
            raise StorageError(f"Storage request failed: {e}") from e

    def list_buckets(self) -> list[dict]:
        """List all buckets."""
        response = self._request("GET", "/bucket")
        if response.status_code != 200:
            raise StorageError(f"Failed to list buckets: {response.text}", response.status_code)
        return response.json()

    def get_bucket(self, bucket_id: str) -> dict | None:
        """Get bucket info, or None if not found."""
        response = self._request("GET", f"/bucket/{_object_url_path(bucket_id)}")
        if response.status_code == 404:
            return None
        if response.status_code == 400:
            if _reported_status(response) == 404:
                return None
            try:
                if "not found" in response.json().get("message", "").lower():
                    return None
            except Exception:
                pass
        if response.status_code != 200:
            raise StorageError.from_response("Failed to get bucket", response)
        return response.json()

    def create_bucket(
        self,
        bucket_id: str,
        public: bool = False,
        file_size_limit: int | None = None,
        allowed_mime_types: list[str] | None = None,
    ) -> dict:
        """Create a new bucket."""
        payload = {"id": bucket_id, "name": bucket_id, "public": public}
        if file_size_limit:
            payload["file_size_limit"] = file_size_limit
        if allowed_mime_types:
            payload["allowed_mime_types"] = allowed_mime_types

        response = self._request("POST", "/bucket", json=payload)

        if response.status_code == 400 and "already exists" in response.text.lower():
            return self.get_bucket(bucket_id)

        if response.status_code not in (200, 201):
            raise StorageError(f"Failed to create bucket: {response.text}", response.status_code)

        return response.json()

    def ensure_bucket(self, bucket_id: str, **kwargs) -> dict:
        """Ensure a bucket exists, creating it if necessary."""
        bucket = self.get_bucket(bucket_id)
        if bucket:
            return bucket
        return self.create_bucket(bucket_id, **kwargs)

    def upload(
        self,
        bucket_id: str,
        path: str,
        file_data: bytes,
        content_type: str = "application/octet-stream",
        upsert: bool = True,
    ) -> str:
        """Upload a file to storage."""
        path = path.lstrip("/")
        headers = {
            "Content-Type": content_type,
            "x-upsert": str(upsert).lower(),
        }

        response = self._request(
            "POST",
            f"/object/{_object_url_path(bucket_id, path)}",
            content=file_data,
            headers=headers,
        )

        if response.status_code not in (200, 201):
            raise StorageError.from_response("Failed to upload file", response)

        return f"{bucket_id}/{path}"

    def stream_download(self, bucket_id: str, path: str, chunk_size: int = 8192):
        """Stream a file download as a generator.

        Uses the first-yield-is-metadata pattern: the first yielded value is
        the Content-Length header (str or None).  Subsequent yields are byte
        chunks.  Callers should call ``next(gen)`` to eagerly trigger the HTTP
        connection and status validation *before* handing the generator to a
        streaming ``Response``.

        The httpx connection stays open until the generator is exhausted or
        garbage-collected.
        """
        path = path.lstrip("/")
        url = f"{self.storage_url}/object/{_object_url_path(bucket_id, path)}"
        headers = {**self.headers}

        try:
            with httpx.stream("GET", url, headers=headers, timeout=30) as response:
                if response.status_code == 404:
                    raise StorageError(f"File not found: {bucket_id}/{path}", 404)
                if response.status_code != 200:
                    raise StorageError(
                        f"Failed to download file: {response.status_code}", response.status_code
                    )
                yield response.headers.get("content-length")  # metadata sentinel
                yield from response.iter_bytes(chunk_size=chunk_size)
        except StorageError:
            raise
        except httpx.RequestError as e:
            logger.error(f"Streaming download failed: {e}")
            raise StorageError(f"Streaming download failed: {e}") from e

    def stream_download_from_path(self, storage_path: str, chunk_size: int = 8192):
        """Stream download using the full storage path (bucket/path)."""
        parts = storage_path.split("/", 1)
        if len(parts) != 2:
            raise StorageError(f"Invalid storage path: {storage_path}")
        bucket_id, path = parts
        return self.stream_download(bucket_id, path, chunk_size)

    def download(self, bucket_id: str, path: str, *, retry_delays: tuple[float, ...] = ()) -> bytes:
        """Download a file from storage.

        With ``retry_delays``, a refusal that may pass (see
        :func:`is_transient_storage_error`) is asked again after a jittered
        pause of up to each delay in turn; the last one raises
        ``StorageError``. Without, the first answer is final.
        """
        path = path.lstrip("/")
        where = f"{bucket_id}/{path}"
        url_path = f"/object/{_object_url_path(bucket_id, path)}"
        tries = len(retry_delays) + 1
        for attempt, delay in enumerate((*retry_delays, None), start=1):
            try:
                response = self._request("GET", url_path, log_failure=False)
            except StorageError as e:
                err = StorageError(f"Failed to download {where}: {e}")
                err.__cause__ = e.__cause__
            else:
                if response.status_code == 200:
                    return response.content
                if response.status_code == 404:
                    err = StorageError(f"File not found: {where}", 404)
                else:
                    err = StorageError.from_response(f"Failed to download {where}", response)
            if delay is None or not is_transient_storage_error(err):
                if attempt > 1:
                    logger.error(
                        "Storage download of %s failed after %d tries: %s", where, attempt, err
                    )
                elif err.status_code is None:
                    logger.error("%s", err)
                raise err
            pause = random.uniform(0, delay)
            logger.warning(
                "Storage download of %s failed (%s), attempt %d/%d; asking again in %.1f s",
                where,
                err.status_code if err.status_code is not None else "no answer",
                attempt,
                tries,
                pause,
            )
            time.sleep(pause)
        raise AssertionError("unreachable")

    def download_from_path(
        self, storage_path: str, *, retry_delays: tuple[float, ...] = ()
    ) -> bytes:
        """Download a file using the full storage path (see :meth:`download`)."""
        parts = storage_path.split("/", 1)
        if len(parts) != 2:
            raise StorageError(f"Invalid storage path: {storage_path}")
        bucket_id, path = parts
        return self.download(bucket_id, path, retry_delays=retry_delays)

    def download_to_file(self, storage_path: str, fileobj, chunk_size: int = 1024 * 1024) -> int:
        """Stream a file (full ``bucket/path``) into *fileobj*; return bytes written.

        ``download`` buffers the body and then joins it, so a large file costs
        twice its size in memory at the peak. Streaming to a file costs one
        chunk.
        """
        parts = storage_path.split("/", 1)
        if len(parts) != 2:
            raise StorageError(f"Invalid storage path: {storage_path}")
        stream = self.stream_download(parts[0], parts[1], chunk_size)
        next(stream)  # content-length sentinel; also raises on a bad status
        written = 0
        for chunk in stream:
            fileobj.write(chunk)
            written += len(chunk)
        return written

    def object_size(self, storage_path: str) -> int | None:
        """Size in bytes of a file (full ``bucket/path``), None if not reported.

        Asks with HEAD, which transfers no body. A storage server that does
        not answer HEAD is asked with a GET whose body is never read.
        """
        parts = storage_path.split("/", 1)
        if len(parts) != 2:
            raise StorageError(f"Invalid storage path: {storage_path}")
        bucket_id, path = parts
        response = self._request("HEAD", f"/object/{_object_url_path(bucket_id, path.lstrip('/'))}")
        if response.status_code in (400, 404):
            # storage-api answers a HEAD for a missing object with 400.
            raise StorageError(f"File not found: {storage_path}", 404)
        if response.status_code == 200:
            length = response.headers.get("content-length")
        else:
            stream = self.stream_download(bucket_id, path)
            try:
                length = next(stream)
            finally:
                stream.close()
        try:
            return int(length)
        except (TypeError, ValueError):
            return None

    def delete(self, bucket_id: str, paths: list[str]) -> None:
        """Delete files from storage."""
        response = self._request(
            "DELETE",
            f"/object/{_object_url_path(bucket_id)}",
            json={"prefixes": paths},
        )
        if response.status_code not in (200, 204):
            raise StorageError(f"Failed to delete files: {response.text}", response.status_code)

    def has_public_url(self) -> bool:
        """Return True if a public storage URL is configured."""
        return self.public_storage_url is not None

    def create_signed_url(
        self,
        bucket_id: str,
        path: str,
        expires_in: int = 3600,
        public: bool = False,
    ) -> str:
        """Create a signed URL for private file access.

        Args:
            bucket_id: Storage bucket identifier.
            path: Object path within the bucket.
            expires_in: Expiry time in seconds (default 3600).
            public: When True and a public storage URL is configured, the
                returned URL uses the public base so external services (e.g.
                LLM providers) can reach it.
        """
        path = path.lstrip("/")
        response = self._request(
            "POST",
            f"/object/sign/{_object_url_path(bucket_id, path)}",
            json={"expiresIn": expires_in},
        )

        if response.status_code != 200:
            raise StorageError.from_response("Failed to create signed URL", response)

        data = response.json()
        signed_url_path = data.get("signedURL")
        if not signed_url_path:
            raise StorageError(f"Unexpected signed URL response (missing 'signedURL'): {data}")
        base_url = (
            self.public_storage_url if public and self.public_storage_url else self.storage_url
        )
        return f"{base_url}{signed_url_path}"


def _sanitize_filename_for_storage(filename: str) -> str:
    """Sanitize a filename for Supabase Storage object keys.

    Uses anyascii to transliterate non-ASCII characters to their closest
    ASCII equivalents, then strips any remaining disallowed characters.
    The original filename is preserved in the source record (name column
    and auto_metadata.origin_path).
    """
    base, ext = os.path.splitext(filename)
    # Transliterate to ASCII (e.g. 测试 → Ce Shi, résumé → resume)
    ascii_base = anyascii(base)
    # Replace any non-word/non-hyphen chars with underscore
    safe_base = re.sub(r"[^\w\-]", "_", ascii_base)
    safe_base = re.sub(r"_+", "_", safe_base).strip("_")
    if not safe_base:
        safe_base = "file"
    # Append short hash of original name to prevent transliteration collisions
    name_hash = hashlib.sha256(filename.encode()).hexdigest()[:8]
    safe_base = f"{safe_base}_{name_hash}"
    safe_ext = re.sub(r"[^\w.]", "", ext, flags=re.ASCII)
    return safe_base + safe_ext


def get_source_storage_path(source_id: str, filename: str) -> str:
    """Get the storage path for a source's original file."""
    return f"{source_id}/original/{_sanitize_filename_for_storage(filename)}"


def get_derivative_storage_path(source_id: str, derivative_type: str, filename: str) -> str:
    """Get the storage path for a source's derivative."""
    return f"{source_id}/derivatives/{derivative_type}/{_sanitize_filename_for_storage(filename)}"


# Default bucket for sources
SOURCES_BUCKET = "sources"


# Singleton instance
_storage_client: SupabaseStorage | None = None


def get_storage() -> SupabaseStorage:
    """Get the storage client singleton."""
    global _storage_client
    if _storage_client is None:
        _storage_client = SupabaseStorage()
    return _storage_client


def get_storage_for_user(token: str) -> SupabaseStorage:
    """A storage client that acts as the end user holding ``token``."""
    if not token:
        raise ValueError("An end user's storage client needs their token")
    return SupabaseStorage(bearer=token)
