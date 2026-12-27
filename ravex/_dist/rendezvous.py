"""A rendezvous of Ravex's own: nodes that start on their own, with no torchrun.

GPU-129, under GPU-113. Everything above this module — the round exchange, the
membership of GPU-121, the job token — talks to a key-value store and to
nothing else. Until now that store was torch's: the one ``init_process_group``
builds, which exists only once every rank has arrived, lives inside the
torchrun agent of whichever machine is the rendezvous endpoint, and dies with
that machine. For a run whose nodes are rented on different continents and
come and go, two of those are disqualifying:

* **Everybody has to be there at the start.** ``init_process_group`` is
  collective. A node that arrives later has no rank and no world size to be
  given, which is why GPU-121's join was reachable from a test and from nothing
  a user could launch.
* **The store dies with one node.** The exchange reads peer addresses from it
  on every fetch, so losing the endpoint's machine stops every round, not only
  that node's contribution.

So the store moves out of the training processes into one of its own:
``ravex rendezvous``. It is torch's ``TCPStore`` — the same object, with the
``wait`` and ``multi_get`` the agreement code already relies on — hosted by a
small process that trains nothing and can be kept alive somewhere that is not a
spot GPU. The nodes are plain ``python train.py``.

**Identity is a counter, and a number is never handed out twice.** A node takes
the next one with ``add``, which the server applies atomically. The first
``min_nodes`` are the base members: they wait for each other and start the run
together, as ranks did under torchrun. Every later number is a joiner and goes
through :func:`ravex._dist.membership.join`. A node that crashes and comes back
is a new node with a new number, which is the only reading under which
"membership is a function of the round number" survives a restart.

**What it does not do, said before anyone relies on it.**

* ``TCPStore`` has **no authentication** of its own. With ``RAVEX_JOB_TOKEN``
  set (GPU-134), on the server and on every node, it is not what listens on
  the public port: the server keeps it on loopback and puts a gate in front,
  and a node reaches it through a forwarder of its own. Both ends prove they
  hold the token before a byte of the store's protocol goes through, so a
  stranger never gets a number, a key or a place in the membership - and the
  exchange and the ring prove the same token again on their own connections.
  One token per server: jobs sharing a server share it, so they have to trust
  each other. Without the token the store is on the port for anyone, and so is
  the token rank 0 leaves on it; the port belongs on a private network.
* The server is **still a single point** — moved from a rented GPU to a process
  that is cheap to keep alive. If it restarts, the job's state on it is gone.
  Given several addresses, the nodes elect another and carry the run on in a
  new epoch (GPU-229, at the end of this module); the state is not recovered,
  it is started again.
* A base member that dies **before** the run starts cannot be replaced by
  relaunching it: the relaunch takes the next number and arrives as a joiner,
  into a run that never started.
"""

from __future__ import annotations

import datetime
import hmac
import logging
import os
import re
import secrets
import select
import socket
import ssl
import threading
import time
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from ravex._dist import tls

if TYPE_CHECKING:
    # For `host`'s return annotation only; it imports its own at call time.
    import subprocess

logger = logging.getLogger("ravex")

#: Where a node finds the server when the configuration does not say.
ENV = "RAVEX_RENDEZVOUS"

#: The port ``ravex rendezvous`` listens on unless told otherwise. Not torch's
#: 29500, so a rendezvous and a torchrun job can share a box.
DEFAULT_PORT = 29400

#: Every key a job writes lives under this, so one server holds many jobs —
#: which is what a platform hosting it needs, and costs the process nothing.
JOB_PREFIX = "ravex/job/%s/"

#: A job name goes into every key, so it is kept to characters that cannot
#: change what a key means.
_JOB_NAME = re.compile(r"^[A-Za-z0-9._-]{1,128}$")

#: The counter node numbers come from.
NEXT_KEY = "ravex/gpu129/next"

#: Who holds a base member's number, once one does (GPU-237).
CLAIM_KEY = "ravex/gpu237/claim/%d"

#: How often a waiting base member looks again.
POLL = 0.05

#: The token that closes the server, and the one the exchange and the ring
#: prove (GPU-134): one secret per run, handed to the server and to every node.
TOKEN_ENV = "RAVEX_JOB_TOKEN"

#: What a gated server says first, so a node knows it reached one.
GATE_MAGIC = b"RVXGATE1"
NONCE_BYTES = 16
PROOF_CHARS = 64

#: How long either side of the gate waits for the other's half of the
#: handshake. A connection that says nothing costs this and one thread.
GATE_PATIENCE = 10.0

#: How often a node dials again a server that is not up yet.
DIAL_RETRY = 0.5

#: How long a rendezvous may say nothing at all before a node gives up on
#: reaching it (GPU-242). Not the time a node waits for the server to be up -
#: that is ``outer_deadline``, since node 0 may boot minutes later - but how
#: long every dial may go unanswered: no refusal, no reset, the packets lost.
#: A host that is up and not listening yet refuses at once, and a name that
#: does not resolve yet is a machine not made yet; silence is a network that
#: does not carry this pair. On 2026-10-18 two RTX 4090 pods of one region
#: on RunPod never met, twice, and the run paid two GPUs for 15 minutes.
SILENCE_PATIENCE = 120.0

#: How often a node still dialling the rendezvous says so (GPU-501).
WAIT_SAY_EVERY = 30.0

#: Maximum concurrent connections accepted by a ``_Listener`` (``_Gate`` or
#: ``_Forwarder``), matching ``DeltaExchange.MAX_HANDLERS``. Excess connections
#: are closed immediately instead of spawning unbounded threads.
MAX_CONNECTIONS = 256

#: The forwarders of this process's gated clients, one per server, token,
#: timeout and TLS configuration. A ``PrefixStore`` takes no attributes, so
#: nothing else could keep them alive as long as their store. One a server, not
#: one a ``connect``: the failover polls connect once a second, and a forwarder
#: each left a listening socket and its thread behind every time (GPU-618). One
#: forwarder carries any number of connections, each on its own.
_FORWARDERS: Dict[Tuple[str, int, Optional[bytes], float, Tuple[str, str, str, str]], "_Forwarder"] = {}
_FORWARDERS_LOCK = threading.Lock()


def close_forwarders() -> None:
    """Close and forget every cached ``_Forwarder`` in this process."""
    with _FORWARDERS_LOCK:
        forwarders = list(_FORWARDERS.values())
        _FORWARDERS.clear()
    for forwarder in forwarders:
        try:
            forwarder.close()
        except Exception:
            pass


def parse_address(value: str) -> Tuple[str, int]:
    """``host:port``, ``[v6]:port``, or a host alone for :data:`DEFAULT_PORT`."""
    text = str(value).strip()
    host, sep, port = text.rpartition(":")
    if not sep or (text.count(":") > 1 and not text.startswith("[")):
        # No colon, or a bare IPv6 address with no port.
        host, port = text, ""
    host = host.strip("[]")
    if not host:
        raise ValueError("rendezvous address %r has no host" % (value,))
    if not port:
        return host, DEFAULT_PORT
    try:
        number = int(port)
    except ValueError:
        raise ValueError(
            "rendezvous address %r has port %r, which is not a number" % (value, port)
        ) from None
    if not 0 < number < 65536:
        raise ValueError("rendezvous address %r has port %d, out of range" % (value, number))
    return host, number


def valid_job(name: object) -> bool:
    """Whether ``name`` can go into a key as it is."""
    return isinstance(name, str) and bool(_JOB_NAME.match(name))


def _tcp_store(host: str, port: int, is_master: bool, timeout: float):
    """torch's ``TCPStore``, on whichever implementation this torch has.

    libuv first, because it is torch's default and the one built for many
    clients. Windows CPU wheels are built without it and refuse the default
    with a message naming libuv — and ``USE_LIBUV=0``, which that message
    suggests, is not honoured when the argument is passed. The older
    implementation speaks the same protocol, so that is what they get.

    A server is handed a socket already listening on ``host``. Left to open its
    own, torch listens on every interface and takes ``host`` only as the
    address to dial, so the store behind a gate answered other machines with no
    token asked, on a port of its own.
    """
    # Declared only in torch's C extension, and re-exported by
    # `torch.distributed` without being listed there.
    from torch.distributed import TCPStore  # pyright: ignore[reportPrivateImportUsage]

    def opened(**backend):
        if not is_master:
            return TCPStore(
                host, port, None, False, datetime.timedelta(seconds=timeout),
                wait_for_workers=False, **backend,
            )
        listener = socket.create_server(
            (host, port), family=socket.AF_INET6 if ":" in host else socket.AF_INET, dualstack_ipv6=host == "::"
        )
        try:
            store = TCPStore(
                host, listener.getsockname()[1], None, True, datetime.timedelta(seconds=timeout),
                wait_for_workers=False, master_listen_fd=listener.fileno(), **backend,
            )
        except BaseException:
            listener.close()
            raise
        # The store's own from here: it closes it when it goes.
        listener.detach()
        return store

    try:
        return opened()
    except Exception as exc:
        if "libuv" not in str(exc):
            raise
    return opened(use_libuv=False)


def job_token(token: Optional[str] = None) -> Optional[bytes]:
    """``token``, or ``RAVEX_JOB_TOKEN``; None when neither says anything."""
    value = os.environ.get(TOKEN_ENV, "") if token is None else token
    return value.encode("utf-8") if value else None


def _hello(token: bytes, nonces: bytes) -> bytes:
    from ravex._dist.replication import RingLink

    return RingLink._proof(token, b"ravex-rendezvous-hello", nonces)


def _welcome(token: bytes, nonces: bytes) -> bytes:
    from ravex._dist.replication import RingLink

    return RingLink._proof(token, b"ravex-rendezvous-welcome", nonces)


def _recv(sock, size: int) -> bytes:
    data = b""
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise OSError("closed after %d of %d bytes" % (len(data), size))
        data += chunk
    return data


def _close(*socks) -> None:
    for sock in socks:
        try:
            sock.close()
        except OSError:
            pass


_PIPE_HIGH_WATER = 262144


def _pipe(one, other) -> None:
    """Bytes both ways between two sockets on one thread.

    A single non-blocking ``select.select`` loop avoids sharing an
    ``ssl.SSLSocket`` across two threads, which deadlocks OpenSSL / Python
    3.14t free-threaded critical sections under concurrent ``recv`` and
    ``sendall``.
    """
    try:
        one.setblocking(False)
        other.setblocking(False)
    except OSError:
        _close(one, other)
        return

    peer = {one: other, other: one}
    buf: Dict[socket.socket, bytearray] = {one: bytearray(), other: bytearray()}
    want_write_for_read: set[socket.socket] = set()
    want_read_for_write: set[socket.socket] = set()
    eof_seen = False

    def _try_flush(dst: socket.socket) -> bool:
        pending = buf[dst]
        if not pending:
            want_read_for_write.discard(dst)
            return True
        try:
            sent = dst.send(pending)
        except (ssl.SSLWantWriteError, BlockingIOError):
            want_read_for_write.discard(dst)
            return True
        except ssl.SSLWantReadError:
            want_read_for_write.add(dst)
            return True
        except (OSError, ValueError):
            return False
        if sent == 0:
            return False
        del pending[:sent]
        if not pending:
            want_read_for_write.discard(dst)
        return True

    def _flush_on_eof() -> None:
        deadline = time.monotonic() + 2.0
        while (buf[one] or buf[other]) and time.monotonic() < deadline:
            rlist: List[socket.socket] = []
            wlist: List[socket.socket] = []
            for dst in (one, other):
                if not buf[dst]:
                    continue
                if dst in want_read_for_write:
                    rlist.append(dst)
                else:
                    wlist.append(dst)
            if not rlist and not wlist:
                break
            timeout = max(0.0, min(0.05, deadline - time.monotonic()))
            try:
                readable, writable, _ = select.select(rlist, wlist, [], timeout)
            except (OSError, ValueError):
                return
            for dst in set(readable) | set(writable):
                if not _try_flush(dst):
                    return

    try:
        while not eof_seen:
            # Drain buffered decrypted TLS records before sleeping in select.
            for src in (one, other):
                dst = peer[src]
                while len(buf[dst]) < _PIPE_HIGH_WATER and isinstance(src, ssl.SSLSocket) and src.pending() > 0:
                    try:
                        data = src.recv(65536)
                    except (ssl.SSLWantReadError, BlockingIOError):
                        break
                    except ssl.SSLWantWriteError:
                        want_write_for_read.add(src)
                        break
                    except (OSError, ValueError):
                        eof_seen = True
                        break
                    if not data:
                        eof_seen = True
                        break
                    buf[dst].extend(data)
                    if not _try_flush(dst):
                        eof_seen = True
                        break
                if eof_seen:
                    break
            if eof_seen:
                break

            rlist = []
            wlist = []
            for sock in (one, other):
                dst = peer[sock]
                can_read = len(buf[dst]) < _PIPE_HIGH_WATER
                if sock in want_write_for_read and can_read:
                    wlist.append(sock)
                elif sock in want_read_for_write and buf[sock]:
                    rlist.append(sock)
                else:
                    if can_read:
                        rlist.append(sock)
                    if buf[sock]:
                        wlist.append(sock)

            if not rlist and not wlist:
                break

            try:
                readable, writable, _ = select.select(rlist, wlist, [], 0.25)
            except (OSError, ValueError):
                break

            ready_read = set(readable)
            ready_write = set(writable)

            for sock in (one, other):
                # Retry send if socket is writable or TLS wanted read for write.
                if buf[sock] and (sock in ready_write or (sock in want_read_for_write and sock in ready_read)):
                    if not _try_flush(sock):
                        eof_seen = True
                        break
                # Retry recv if socket is readable or TLS wanted write for read.
                dst = peer[sock]
                if len(buf[dst]) < _PIPE_HIGH_WATER and (
                    (sock in want_write_for_read and sock in ready_write)
                    or (sock not in want_write_for_read and sock in ready_read)
                ):
                    want_write_for_read.discard(sock)
                    try:
                        data = sock.recv(65536)
                    except (ssl.SSLWantReadError, BlockingIOError):
                        continue
                    except ssl.SSLWantWriteError:
                        want_write_for_read.add(sock)
                        continue
                    except (OSError, ValueError):
                        eof_seen = True
                        break
                    if not data:
                        eof_seen = True
                        break
                    buf[dst].extend(data)
                    if not _try_flush(dst):
                        eof_seen = True
                        break
        _flush_on_eof()
    finally:
        for sock in (one, other):
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        _close(one, other)


class _Listener:
    """A port, and a bounded pool of handler threads for connections arriving at it."""

    def __init__(self, host: str, port: int, max_connections: int = MAX_CONNECTIONS):
        if ":" in host:
            self.sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if host == "::":
                try:
                    self.sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
                except OSError:
                    pass
        else:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((host, port))
        self.sock.listen(min(128, max_connections))
        self.port = self.sock.getsockname()[1]
        self._slots = threading.Semaphore(max_connections)
        self._closed = False
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        while not self._closed:
            try:
                connection, _ = self.sock.accept()
            except OSError:
                return
            if not self._slots.acquire(blocking=False):
                _close(connection)
                continue
            threading.Thread(target=self._run_handler, args=(connection,), daemon=True).start()

    def _run_handler(self, connection) -> None:
        try:
            self.handle(connection)
        finally:
            self._slots.release()

    def handle(self, connection) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def close(self) -> None:
        self._closed = True
        _close(self.sock)


class _Gate(_Listener):
    """The public port of a server with a token and/or TLS (GPU-134).

    With TLS configured, wraps the accepted socket first (TLS 1.2+, and mTLS
    when ``RAVEX_TLS_CA`` is set). With a token configured, speaks first with a
    nonce and lets through only a connection that answers with a proof of the
    token; then relays bytes to the store on loopback, which never sees
    anything else. Refusing costs the stranger its connection and nothing more:
    no number, no key read, no key written.
    """

    def __init__(
        self,
        host: str,
        port: int,
        token: Optional[bytes],
        store_port: int,
        ssl_context: Optional[ssl.SSLContext] = None,
    ):
        self.token = token
        self.store_port = store_port
        self.ssl_context = ssl_context
        super().__init__(host, port)

    def handle(self, connection) -> None:
        inner = None
        try:
            connection.settimeout(GATE_PATIENCE)
            if self.ssl_context is not None:
                connection = self.ssl_context.wrap_socket(connection, server_side=True)
            if self.token is not None:
                mine = secrets.token_bytes(NONCE_BYTES)
                connection.sendall(GATE_MAGIC + mine)
                answer = _recv(connection, NONCE_BYTES + PROOF_CHARS)
                nonces = mine + answer[:NONCE_BYTES]
                if not hmac.compare_digest(answer[NONCE_BYTES:], _hello(self.token, nonces)):
                    logger.warning("Rendezvous: refused a connection without the job token.")
                    _close(connection)
                    return
                connection.sendall(_welcome(self.token, nonces))
            connection.settimeout(None)
            inner = socket.create_connection(("127.0.0.1", self.store_port))
        except OSError:
            _close(connection)
            if inner is not None:
                _close(inner)
            return
        _pipe(connection, inner)


class Gated:
    """A server behind a gate: what :func:`serve` returns when there is a token.

    Lives as long as this object, like the bare store does without a token.
    """

    def __init__(self, store, gate: _Gate):
        self.store = store
        self.gate = gate
        self.port = gate.port

    def close(self) -> None:
        self.gate.close()

    def __del__(self):
        self.close()


class _Forwarder(_Listener):
    """A node's side of the gate: a port on loopback its store client dials.

    Each connection the client opens is carried to the server, proved, and
    relayed. A server not up yet is dialled again until ``timeout``, because a
    node may well be started before it - the client already came through, and
    it waits on its first read rather than on a refused connect.
    """

    def __init__(
        self,
        host: str,
        port: int,
        token: Optional[bytes],
        timeout: float,
        ssl_context: Optional[ssl.SSLContext] = None,
        server_name: Optional[str] = None,
    ):
        self.remote = (host, port)
        self.token = token
        self.timeout = timeout
        self.ssl_context = ssl_context
        self.server_name = server_name
        super().__init__("127.0.0.1", 0)

    def _dial(self):
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                return socket.create_connection(
                    self.remote, timeout=max(1.0, min(GATE_PATIENCE, deadline - time.monotonic()))
                )
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(DIAL_RETRY)

    def handle(self, connection) -> None:
        outer = None
        try:
            outer = self._dial()
            outer.settimeout(GATE_PATIENCE)
            if self.ssl_context is not None:
                outer = self.ssl_context.wrap_socket(
                    outer,
                    server_hostname=self.server_name or self.remote[0].strip("[]"),
                )
            if self.token is not None:
                greeting = _recv(outer, len(GATE_MAGIC) + NONCE_BYTES)
                if greeting[:len(GATE_MAGIC)] != GATE_MAGIC:
                    raise OSError("it did not open with a ravex gate")
                mine = secrets.token_bytes(NONCE_BYTES)
                nonces = greeting[len(GATE_MAGIC):] + mine
                outer.sendall(mine + _hello(self.token, nonces))
                if not hmac.compare_digest(_recv(outer, PROOF_CHARS), _welcome(self.token, nonces)):
                    raise OSError("it does not hold this job's token")
            outer.settimeout(None)
        except OSError as exc:
            logger.warning(
                "Rendezvous %s:%d refused or did not answer the handshake (%s). "
                "It needs the same %s and TLS settings as this node; one started "
                "without them never speaks the same opening.",
                self.remote[0], self.remote[1], exc, TOKEN_ENV,
            )
            _close(connection)
            if outer is not None:
                _close(outer)
            return
        _pipe(connection, outer)


def serve(host: str = "0.0.0.0", port: int = DEFAULT_PORT, token: Optional[str] = None):
    """Open the server. It lives exactly as long as the returned object.

    With a token - ``token``, or ``RAVEX_JOB_TOKEN`` - and/or TLS
    (``RAVEX_TLS_CERT``), the store listens on loopback only and ``host:port``
    is a :class:`Gated` front: see :class:`_Gate`. Without either, the store
    itself is on ``host:port``.
    """
    secret = job_token(token)
    ssl_ctx = tls.server_context()
    if secret is None and ssl_ctx is None:
        return _tcp_store(host, port, True, 300.0)
    store = _tcp_store("127.0.0.1", 0, True, 300.0)
    return Gated(store, _Gate(host, port, secret, store.port, ssl_context=ssl_ctx))


def connect(address: str, job: str, timeout: float = 300.0, token: Optional[str] = None):
    """A client of the server at ``address``, confined to ``job``'s keys.

    With a token - ``token``, or ``RAVEX_JOB_TOKEN`` - and/or TLS
    (``RAVEX_TLS_CA`` / ``RAVEX_TLS_CERT``), the client goes through a
    :class:`_Forwarder`, which negotiates TLS and/or proves the token to the
    server's gate; the server has to have been started with the same settings.

    ``timeout`` bounds reaching the server — a node may well be started before
    it — and any blocking read after that. Nothing above this module blocks on
    a read on purpose (it asks ``check`` before ``get``), so in practice it is
    the first.
    """
    # From the module that declares it: `torch.distributed` re-exports it
    # without listing it.
    from torch.distributed.distributed_c10d import PrefixStore

    if not valid_job(job):
        raise ValueError(
            "job name %r: use letters, digits, '.', '_' and '-', at most 128" % (job,)
        )
    host, port = parse_address(address)
    secret = job_token(token)
    ssl_ctx = tls.client_context()
    if secret is not None or ssl_ctx is not None:
        with _FORWARDERS_LOCK:
            key = (host, port, secret, float(timeout), tls.config_fingerprint())
            forwarder = _FORWARDERS.get(key)
            if forwarder is None:
                server_name = os.environ.get(tls.SERVER_NAME_ENV, "").strip() or None
                forwarder = _FORWARDERS[key] = _Forwarder(
                    host, port, secret, timeout, ssl_context=ssl_ctx, server_name=server_name
                )
        host, port = "127.0.0.1", forwarder.port
    return PrefixStore(JOB_PREFIX % job, _tcp_store(host, port, False, timeout))


def reach(address: str, deadline: float, silence: float = SILENCE_PATIENCE,
          dial: Optional[float] = None) -> None:
    """Wait until something answers at ``address``, or ``deadline``.

    Raises :class:`ravex._dist.exchange.RegionUnreachable` when every dial
    for ``silence`` seconds went unanswered (GPU-242): the run cannot meet on
    these machines, and a launcher sends it back to the queue for others,
    as it does a region whose nodes cannot reach each other (GPU-233). A
    refused dial, or a name that does not resolve, is a server or a machine
    not up yet, and it is waited for, up to ``deadline``; past it this
    returns, and the connect that follows fails as it always has.
    """
    dial = PROBE_TIMEOUT if dial is None else dial
    host, port = parse_address(address)
    quiet_since: Optional[float] = None
    started = said = time.monotonic()
    while True:
        now = time.monotonic()
        if now >= deadline:
            return
        if now - said >= WAIT_SAY_EVERY:
            # Up to `outer_deadline` of waiting, and none of it was in the log
            # (GPU-501): a node whose rendezvous name did not resolve yet
            # read exactly like one that had hung.
            said = now
            logger.info(
                "Still dialling the rendezvous at %s after %.0fs: %s. Waiting up to %.0fs more.",
                address, now - started,
                "no answer" if quiet_since is not None else "refused, or its name does not resolve yet",
                deadline - now,
            )
        try:
            sock = socket.create_connection((host, port), timeout=max(0.1, min(dial, deadline - now)))
        except socket.timeout:
            quiet_since = now if quiet_since is None else quiet_since
            if time.monotonic() - quiet_since >= silence:
                from ravex._dist.exchange import RegionUnreachable

                raise RegionUnreachable("", -1, {}, said=(
                    "the rendezvous at %s did not answer for %ds: no refusal, no reset, "
                    "nothing, so the network between this node and node 0 does not carry "
                    "it. Start the run again on other machines." % (address, silence)
                )) from None
        except OSError:
            # Refused, or a name that does not resolve yet: there is a
            # network, and the server or its machine is not up yet.
            quiet_since = None
        else:
            _close(sock)
            return
        time.sleep(DIAL_RETRY)


def register(store) -> int:
    """This node's number: the next one, never handed out before."""
    return int(store.add(NEXT_KEY, 1)) - 1


def take_number(store, base: int, wanted: Optional[int] = None) -> Tuple[int, bool]:
    """This node's number and whether it joins a run in progress (GPU-237).

    Arrival still decides who starts the run: the first ``base`` nodes to
    arrive are its base members, any later one joins, as GPU-129 made it.
    What changes is which number a base member gets. One that knows its
    place in the run (``wanted``: ``outer_member``, the node of the console
    its store belongs to) gets that place, if no other node holds it, so
    "node 0" in the logs and the round reports is the console's node 0 also
    when node 1 restored its store first and arrived first.

    The numbers below ``base`` are claimed one by one, so two nodes never
    hold one: a node that wanted none, or one already held, takes its
    arrival's number or else the lowest one left - there is always one,
    since only ``base`` nodes ever claim. A joiner keeps its arrival's
    number, never below ``base``, so the numbers of all nodes stay unique and
    below the counter, which is how far peers look for join keys.
    """
    arrival = register(store)
    if arrival >= base:
        return arrival, True
    tried = ([wanted] if wanted is not None and 0 <= wanted < base else []) + [arrival] + list(range(base))
    for number in tried:
        if int(store.add(CLAIM_KEY % number, 1)) == 1:
            return number, False
    # Not reachable: base arrivals for base numbers.
    raise RuntimeError("no node number below %d is free at the rendezvous" % base)


def registered(store) -> int:
    """How many numbers have been handed out, including to nodes long gone."""
    return int(store.add(NEXT_KEY, 0))


def wait_for_base(store, min_nodes: int, deadline: float, poll: float = POLL) -> bool:
    """Wait until the first ``min_nodes`` nodes have registered. False at ``deadline``.

    Only base members wait. They are the ones that start the run, and its seed
    round is theirs: a base member that started training before the others had
    arrived would have nobody to take the starting parameters from, or to give
    them to.
    """
    said = False
    while True:
        count = registered(store)
        if count >= min_nodes:
            return True
        if time.monotonic() >= deadline:
            return False
        if not said:
            logger.info(
                "Waiting at the rendezvous for %d more node(s) to start the run.",
                min_nodes - count,
            )
            said = True
        time.sleep(poll)


# ─── another machine takes over (GPU-229) ───────────────────────────────────
#
# Everything above says it plainly: the server is a single point, and if it
# goes, the job's state on it goes too. With the server on member 0's machine,
# as the platform runs it, that is every run whose first node dies.
#
# What follows does not rebuild the dead server's state, and that is the
# decision the rest hangs on. Copying keys onto a new store - the counter, the
# join keys, the round decisions - from whatever the survivors happen to have
# read is one unread key away from a membership that diverges without a word,
# which is the failure the whole of `membership` exists to rule out. Instead
# the survivors start an **epoch**: a fresh store on one of their own
# machines, where they register again from zero and take the outer parameters
# from one of them in a seed round, exactly as a run starts. Nothing on the old
# store is needed, so nothing on it can be missed.
#
# Which machine is decided by a list every node is given in the same order -
# ``outer_rendezvous`` with several addresses, the first the original server -
# and by a **quorum**: an epoch is used only once more than half of the nodes
# that closed the last round have registered on it. Two survivors that cannot
# see each other may each open a server; at most one of them gathers a quorum,
# and a node registered on the other gives up on it and looks again. So a
# network cut in two never trains two models; its smaller side waits instead.

#: On an epoch's store: the epoch it serves. Written by its host, which is how
#: a node that dials a candidate tells a server of this run's next epoch from
#: one that is still starting, or one of an epoch already over.
EPOCH_KEY = "ravex/gpu229/epoch"

#: On an epoch's store: set once its quorum has registered. A node arriving
#: later reads it to tell the epoch the run is on from one that never opened.
OPEN_KEY = "ravex/gpu229/open"

#: On the job's own keys of a server that hosts a later epoch: which one. What a
#: node arriving after a failover reads to find where the run is now.
CURRENT_KEY = "ravex/gpu229/current"

#: How long dialling one candidate may take while looking for a server. Short,
#: because a candidate that is not answering is the ordinary case here: it is
#: the dead one, or one whose node has not got this far yet.
PROBE_TIMEOUT = 5.0

#: How long each place in the list waits, beyond the one before it, before
#: opening a server of its own. Survivors notice the loss at different moments,
#: so without a stagger the second and third candidate would both open one at
#: once; with it, the third finds the second's already there.
STAGGER = 3.0


def candidates(value: Optional[str]) -> List[str]:
    """The addresses ``outer_rendezvous`` names, in order: one or several,
    separated by commas. The first is where the run starts. Unset, it names
    none, and says so rather than trying to parse ``"None"``."""
    found = [part.strip() for part in str(value or "").split(",") if part.strip()]
    for address in found:
        parse_address(address)
    if not found:
        raise ValueError("outer_rendezvous names no address")
    return found


def epoch_job(job: str, epoch: int) -> str:
    """The job's name on an epoch's store. Epoch 0 is the job itself, so a run
    that never loses its server is keyed exactly as before."""
    return job if epoch == 0 else "%s.e%d" % (job, int(epoch))


#: Why a probe of a rendezvous found no server there, as :func:`heard` says it.
#: Only ``NO_ANSWER`` is a network that may not carry the pair (GPU-242): the
#: others are a server or a machine not up yet, or not a ravex gate.
NO_ANSWER = "no answer"
REFUSED = "refused"
UNRESOLVED = "its name does not resolve"
NOT_A_GATE = "something else listens there"


def heard(address: str, timeout: float = PROBE_TIMEOUT) -> Optional[str]:
    """``None`` when this run's server listens at ``address``, otherwise why
    not - one of ``NO_ANSWER``, ``REFUSED``, ``UNRESOLVED``, ``NOT_A_GATE`` -
    without becoming a client of it. With a token, only a ravex gate counts:
    a port that is open but never says ``GATE_MAGIC`` is not this run's
    server. The reason is what a node waiting on the run's servers says, and
    what tells a network that drops its packets from one not up yet
    (GPU-501: a node waited 15 minutes in silence on a name it could not
    reach, and nothing said whether it resolved)."""
    host, port = parse_address(address)
    try:
        sock = socket.create_connection((host, port), timeout=timeout)
    except socket.timeout:
        return NO_ANSWER
    except socket.gaierror:
        return UNRESOLVED
    except OSError:
        return REFUSED
    try:
        if tls.client_enabled():
            sock.settimeout(timeout)
            sock = tls.wrap_client(sock, host)
        if job_token() is None:
            return None
        sock.settimeout(timeout)
        return None if _recv(sock, len(GATE_MAGIC)) == GATE_MAGIC else NOT_A_GATE
    except OSError:
        return NOT_A_GATE
    finally:
        _close(sock)


def answers(address: str, timeout: float = PROBE_TIMEOUT) -> bool:
    """Whether this run's server listens at ``address`` (:func:`heard`)."""
    return heard(address, timeout) is None


def alive(store, timeout: float = PROBE_TIMEOUT) -> bool:
    """Whether ``store``'s server still answers a read. Leaves the store with
    ``timeout`` as its patience: the caller gives it back its own with
    :func:`restore_timeout`."""
    try:
        store.set_timeout(datetime.timedelta(seconds=timeout))
    except Exception:
        pass
    try:
        store.check([EPOCH_KEY])
        return True
    except Exception:
        return False


def serving_epoch(address: str, job: str, epoch: int, timeout: float = PROBE_TIMEOUT):
    """A client of the server at ``address`` if it serves ``epoch`` of
    ``job``, else None. One that answers but has not said which epoch it
    serves yet is given ``timeout`` to say so."""
    if not answers(address, timeout):
        return None
    try:
        store = connect(address, epoch_job(job, epoch), timeout=timeout)
    except Exception:
        return None
    deadline = time.monotonic() + timeout
    while True:
        try:
            if store.check([EPOCH_KEY]):
                if int(store.get(EPOCH_KEY)) == int(epoch):
                    return store
                return None
        except Exception:
            return None
        if time.monotonic() >= deadline:
            return None
        time.sleep(POLL * 4)


def host(address: str) -> "subprocess.Popen":
    """Start ``ravex rendezvous`` on this machine, on ``address``'s port.

    A process of its own, in a session of its own, for the reason GPU-186
    learnt on real machines: the server has to outlive the training process
    that started it, which may finish while the others still train. It goes
    when the machine does. The job token, if any, is inherited.
    """
    import subprocess
    import sys

    _, port = parse_address(address)
    process = subprocess.Popen(
        [sys.executable, "-m", "ravex._cli", "rendezvous", "--host", "0.0.0.0",
         "--port", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    logger.warning(
        "Serving the run's rendezvous from this machine at %s, pid %d.",
        address, process.pid,
    )
    return process


def elect(addresses: List[str], member: Optional[int], job: str, epoch: int,
          deadline: float, timeout: float = 300.0):
    """The store of ``epoch``, found on another candidate or opened here.

    Every candidate is dialled in order for one already serving ``epoch``; the
    first found is used. If none is, a node that has a place in the list -
    ``member`` - waits its turn (:data:`STAGGER` per place ahead of it), looks
    once more, and only then opens one on its own address. A node with no
    place in the list cannot host and keeps looking until ``deadline``.

    Returns ``(store, address, process)``: ``process`` is the server this call
    started, or None. Raises ``TimeoutError`` at ``deadline``.
    """
    turn = time.monotonic() + (STAGGER * member if member is not None else 0.0)
    while True:
        for address in addresses:
            store = serving_epoch(address, job, epoch)
            if store is not None:
                logger.warning(
                    "Rendezvous for epoch %d found at %s.", epoch, address,
                )
                return restore_timeout(store, timeout), address, None
        now = time.monotonic()
        if member is not None and 0 <= member < len(addresses) and now >= turn:
            mine = addresses[member]
            if answers(mine, timeout=1.0):
                # Something is already on this port: an earlier epoch's
                # server this machine still runs, or one that has not said
                # which epoch it serves. Not ours to replace.
                pass
            else:
                process = host(mine)
                store = connect(mine, epoch_job(job, epoch), timeout=timeout)
                store.set(EPOCH_KEY, str(int(epoch)))
                # A candidate placed before this one may have opened its own
                # while this one's was starting - a server takes a second or
                # two to listen, and the probe above saw nothing. The run
                # settles on the first in the list, so this one gives way.
                settle = time.monotonic() + STAGGER
                while time.monotonic() < settle:
                    for address in addresses[:member]:
                        lower = serving_epoch(address, job, epoch, timeout=1.0)
                        if lower is not None:
                            process.kill()
                            logger.warning(
                                "Rendezvous for epoch %d found at %s, opened "
                                "at the same time as this one; closing this one.",
                                epoch, address,
                            )
                            return restore_timeout(lower, timeout), address, None
                    time.sleep(POLL * 10)
                return store, mine, process
        if now >= deadline:
            raise TimeoutError(
                "no rendezvous for epoch %d among %s" % (epoch, ", ".join(addresses))
            )
        time.sleep(1.0)


def restore_timeout(store, timeout: float):
    """A store probed with a short patience, given back the run's."""
    try:
        store.set_timeout(datetime.timedelta(seconds=timeout))
    except Exception:
        pass
    return store


def opened(address: str, job: str, epoch: int, store) -> None:
    """Say on ``store`` that ``epoch`` has its quorum, and on the server's
    record of the job that it is the epoch this server is on."""
    store.set(OPEN_KEY, b"1")
    if epoch:
        connect(address, job, timeout=PROBE_TIMEOUT).set(CURRENT_KEY, str(int(epoch)))


def current(addresses: List[str], job: str, deadline: float, timeout: float = 300.0,
            silence: float = SILENCE_PATIENCE):
    """The store of the newest open epoch among ``addresses``, for a node that
    arrives in a run already going: after a failover the first address is the
    dead one. ``(store, epoch, address)``.

    The first address with no epoch recorded is epoch 0, the run's until it
    dies. A later epoch counts only once opened, so a server a cut-off
    minority started is never taken for the run's.

    It is also the way in of every starting node but the first when
    ``outer_rendezvous`` lists several addresses, so it waits as
    :func:`reach` does (GPU-501): every ``WAIT_SAY_EVERY`` seconds it says
    why each address has no server yet, and when nothing answers and the
    first address - where the run starts - has gone unanswered for
    ``silence`` seconds it raises ``RegionUnreachable`` (GPU-242) rather than
    wait out ``deadline``. On 2026-11-22 node 1 of two L40S pods waited here
    15 minutes, silent, for a node 0 its packets never reached.
    """
    started = said = time.monotonic()
    quiet_since: Optional[float] = None
    while True:
        best = None
        why: Dict[str, str] = {}
        for index, address in enumerate(addresses):
            reason = heard(address)
            if reason is not None:
                why[address] = reason
                continue
            try:
                record = connect(address, job, timeout=PROBE_TIMEOUT)
                if record.check([CURRENT_KEY]):
                    epoch = int(record.get(CURRENT_KEY))
                elif index == 0:
                    epoch = 0
                else:
                    continue
            except Exception:
                continue
            if best is None or epoch > best[0]:
                best = (epoch, address)
        if best is not None:
            epoch, address = best
            try:
                return connect(address, epoch_job(job, epoch), timeout=timeout), epoch, address
            except Exception as exc:
                # The server answered the probe and died before the store was
                # opened on it: the moment a failover begins, which is when a
                # node arriving late is most likely to ask. Asked again, the
                # dead address is passed over and the next epoch, once open,
                # is found - where letting this out failed the arrival, every
                # time on a machine where a connect is slow (GPU-229).
                logger.info("The rendezvous at %s stopped answering while being joined: %s", address, exc)
        now = time.monotonic()
        said_why = ", ".join("%s: %s" % (address, why.get(address, "no open epoch")) for address in addresses)
        # Only the run's first server not answering at all, with no other
        # server up: after a failover the first is a dead machine and as
        # silent, but then a survivor answers or refuses within seconds.
        if why.get(addresses[0]) == NO_ANSWER and len(why) == len(addresses):
            quiet_since = now if quiet_since is None else quiet_since
            if now - quiet_since >= silence:
                from ravex._dist.exchange import RegionUnreachable

                raise RegionUnreachable("", -1, {}, said=(
                    "the rendezvous at %s did not answer for %ds: no refusal, no reset, "
                    "nothing, so the network between this node and node 0 does not carry "
                    "it (%s). Start the run again on other machines."
                    % (addresses[0], silence, said_why)
                ))
        else:
            quiet_since = None
        if now >= deadline:
            raise TimeoutError("no rendezvous answers among %s" % said_why)
        if now - said >= WAIT_SAY_EVERY:
            said = now
            logger.info(
                "Still looking for the run's rendezvous after %.0fs (%s). Waiting up to %.0fs more.",
                now - started, said_why, deadline - now,
            )
        time.sleep(1.0)
