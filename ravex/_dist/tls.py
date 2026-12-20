"""Optional TLS 1.2+ transport for ``ravex rendezvous`` and ``DeltaExchange``.

Stdlib only (``ssl``): Ravex stays pure Python with no extra dependencies.

``RAVEX_JOB_TOKEN`` authenticates the opening handshake with HMAC, which keeps
strangers out, but it does not encrypt what follows over TCP (``TCPStore`` keys
and model deltas). Setting these variables wraps both the rendezvous gate and
peer-to-peer round exchanges in TLS 1.2+:

- ``RAVEX_TLS_CERT``: PEM certificate (may include the private key, or pair with
  ``RAVEX_TLS_KEY``). Enables TLS on servers, and presents a client certificate
  for mutual TLS when connecting.
- ``RAVEX_TLS_KEY``: optional PEM private key paired with ``RAVEX_TLS_CERT``.
- ``RAVEX_TLS_CA``: PEM CA bundle used to verify peer/server certificates. When
  set on a server alongside ``RAVEX_TLS_CERT``, mutual TLS is required
  (``ssl.CERT_REQUIRED``).
- ``RAVEX_TLS_SERVER_NAME``: optional hostname / SNI override when dialling
  peers by dynamic IP with a shared certificate carrying a fixed DNS SAN.

If TLS variables are set and a certificate, key, or CA cannot be loaded, the
error propagates — this module never silently falls back to plaintext.
"""

from __future__ import annotations

import os
import socket
import ssl
from typing import Optional, Tuple

CERT_ENV = "RAVEX_TLS_CERT"
KEY_ENV = "RAVEX_TLS_KEY"
CA_ENV = "RAVEX_TLS_CA"
SERVER_NAME_ENV = "RAVEX_TLS_SERVER_NAME"


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def config_fingerprint() -> Tuple[str, str, str, str]:
    """Current TLS environment settings, for cache keys such as ``_FORWARDERS``."""
    return (_env(CERT_ENV), _env(KEY_ENV), _env(CA_ENV), _env(SERVER_NAME_ENV))


def server_enabled() -> bool:
    """Whether servers should terminate TLS (``RAVEX_TLS_CERT`` is set)."""
    return bool(_env(CERT_ENV))


def client_enabled() -> bool:
    """Whether clients should wrap outgoing connections in TLS."""
    return bool(_env(CA_ENV) or _env(CERT_ENV))


def server_name_for(host: str) -> str:
    """SNI / verification hostname: ``RAVEX_TLS_SERVER_NAME`` or the dialled host."""
    return _env(SERVER_NAME_ENV) or host.strip("[]")


def server_context() -> Optional[ssl.SSLContext]:
    """Build a TLS 1.2+ server context, or ``None`` when TLS is not configured."""
    cert = _env(CERT_ENV)
    if not cert:
        return None
    key = _env(KEY_ENV) or None
    ca = _env(CA_ENV)

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(certfile=cert, keyfile=key)
    if ca:
        context.load_verify_locations(cafile=ca)
        context.verify_mode = ssl.CERT_REQUIRED
    return context


def client_context() -> Optional[ssl.SSLContext]:
    """Build a TLS 1.2+ client context, or ``None`` when TLS is not configured."""
    cert = _env(CERT_ENV)
    ca = _env(CA_ENV)
    if not cert and not ca:
        return None
    key = _env(KEY_ENV) or None

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.check_hostname = True
    context.verify_mode = ssl.CERT_REQUIRED
    if ca:
        context.load_verify_locations(cafile=ca)
    else:
        context.load_default_certs()
    if cert:
        context.load_cert_chain(certfile=cert, keyfile=key)
    return context


def wrap_server(
    sock: socket.socket,
    context: Optional[ssl.SSLContext] = None,
) -> socket.socket:
    """Wrap an accepted socket with TLS on the server side, if enabled."""
    ctx = server_context() if context is None else context
    if ctx is None:
        return sock
    return ctx.wrap_socket(sock, server_side=True)


def wrap_client(
    sock: socket.socket,
    host: str,
    context: Optional[ssl.SSLContext] = None,
) -> socket.socket:
    """Wrap a connected socket with TLS on the client side, if enabled."""
    ctx = client_context() if context is None else context
    if ctx is None:
        return sock
    return ctx.wrap_socket(sock, server_hostname=server_name_for(host))
