"""Offline helpers for tests of outbound URL checks (agentic.outbound).

``FakeDNS`` replaces ``socket.getaddrinfo``: names resolve to the addresses a
test gives them, IP literals resolve to themselves, and every other name does
not resolve. ``redirect_connections`` sends the connection that
``safe_request`` opens to a checked address to a local test server instead, so
a request to a public address can be tested without the network.
"""

from __future__ import annotations

import ipaddress
import socket
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Self

from agentic import outbound

_real_getaddrinfo = socket.getaddrinfo

# A fake "public" host needs a globally routable address: the TEST-NET
# documentation ranges are not public. No test connects to it for real: use
# refuse_connections or redirect_connections whenever a request may be made.
PUBLIC_IP = "93.184.215.14"
PUBLIC_IP_2 = "93.184.215.15"
PRIVATE_IP = "10.20.30.40"


class FakeDNS:
    def __init__(self) -> None:
        self.records: dict[str, list[str]] = {}

    def add(self, host: str, *addresses: str) -> None:
        self.records[host.lower()] = list(addresses)

    def __call__(self, host, port, family=0, type=0, proto=0, flags=0):
        name = host.decode() if isinstance(host, bytes) else str(host)
        try:
            ipaddress.ip_address(name.split("%")[0])
        except ValueError:
            pass
        else:
            return _real_getaddrinfo(name, port, family, type, proto, flags | socket.AI_NUMERICHOST)
        addresses = self.records.get(name.rstrip(".").lower())
        if addresses is None:
            raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
        out = []
        for address in addresses:
            if ipaddress.ip_address(address).version == 4:
                out.append((socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port)))
            else:
                out.append((socket.AF_INET6, socket.SOCK_STREAM, 6, "", (address, port, 0, 0)))
        return out


def install_fake_dns(monkeypatch) -> FakeDNS:
    fake = FakeDNS()
    monkeypatch.setattr(socket, "getaddrinfo", fake)
    monkeypatch.delenv(outbound.OUTBOUND_ALLOW_ENV, raising=False)
    return fake


def refuse_connections(monkeypatch) -> list:
    """Record, and fail, any connection safe_request opens."""
    attempts: list = []

    def refuse(conn, family, sockaddr):
        attempts.append(sockaddr)
        raise AssertionError(f"unexpected connection to {sockaddr}")

    monkeypatch.setattr(outbound, "_open_socket", refuse)
    return attempts


def redirect_connections(monkeypatch, routes: dict[str, int]) -> list:
    """Connect to 127.0.0.1:<port> when safe_request connects to a checked
    address listed in ``routes`` (address -> local port). Records the checked
    addresses it was asked for; any other address fails the test."""
    real_open = outbound._open_socket
    asked: list = []

    def open_socket(conn, family, sockaddr):
        asked.append(sockaddr[0])
        if sockaddr[0] not in routes:
            raise AssertionError(f"unexpected connection to {sockaddr}")
        return real_open(conn, socket.AF_INET, ("127.0.0.1", routes[sockaddr[0]]))

    monkeypatch.setattr(outbound, "_open_socket", open_socket)
    return asked


class LocalServer:
    """A local HTTP server answering GET and POST with ``handler(path)``:
    ``(status, headers, body)``. Records every path it was asked for."""

    def __init__(self, handler: Callable[[str], tuple[int, dict, bytes]]) -> None:
        self.paths: list[str] = []
        server_self = self

        class Handler(BaseHTTPRequestHandler):
            def _answer(self):
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                server_self.paths.append(self.path)
                status, headers, body = handler(self.path)
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = _answer
            do_POST = _answer

            def log_message(self, *a):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._server.shutdown()
        self._server.server_close()
