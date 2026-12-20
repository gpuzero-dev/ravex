"""Unit tests for optional TLS transport and listener hardening."""

import socket
import ssl
import threading
import time

import pytest

from ravex._dist import rendezvous, tls

# Static self-signed test CA + localhost cert/key (valid 100 years, SAN:
# DNS:localhost, IP:127.0.0.1, IP:::1) so these tests need zero external
# binaries or packages on Windows, macOS, or slim Linux containers.
_CA_PEM = """\
-----BEGIN CERTIFICATE-----
MIIDEzCCAfugAwIBAgIUOyCGmBAn97G33+6OV0Gd4OAi+rowDQYJKoZIhvcNAQEL
BQAwGDEWMBQGA1UEAwwNcmF2ZXgtdGVzdC1jYTAgFw0yNjEyMjAxMzA5NTFaGA8y
MTI2MTEyNjEzMDk1MVowGDEWMBQGA1UEAwwNcmF2ZXgtdGVzdC1jYTCCASIwDQYJ
KoZIhvcNAQEBBQADggEPADCCAQoCggEBAN0UAtT/5ScQcZnBVt08iDRdgOcMir1A
qbSDwQ/4gUvzSSTMgbaxjpdRLN34M4gJwimV+06SB7iSxsMjxo4HoDea/xZXyKzf
MQ2sIL+hhFq9cklffEf7EJS2j4F6xDYNa/rFU4bCcFOv+V2mylu4gmE5eB5JFrIr
d2iSZN02ZvIRHn3VFFQIMVqJxhs0XCmoovWFCHc3JqSykXPhujPI9olG1uMg6JmY
jpFlg0U/3chO6z3pOBBfMtpeQaOFbhLP4ta+1DM22UKlM6pQRX9hi650Qciouu9s
foSXkx3SlfdKlT3BWg5TG3SRUX8RPsCRqnQc1JUJouhQSfZPW28VGiECAwEAAaNT
MFEwHQYDVR0OBBYEFL2ycU2uSNYbp86A/GXHrKf7rHXgMB8GA1UdIwQYMBaAFL2y
cU2uSNYbp86A/GXHrKf7rHXgMA8GA1UdEwEB/wQFMAMBAf8wDQYJKoZIhvcNAQEL
BQADggEBAKBnN919y8Jyi+ZfoJwC+fAlu51zLDEt6W5HuA/8jrSeYcMj+4fNcTma
TbaUzNyULdoB8L3R5uBjkN96MEClMVpkOU9CS7Rl8VImWWY7BUNU4wFP6B2bXQDA
9JQbWtyWmYw6n7lNIEVQ1OHXYLlZApiyXQuack8qBYj8WJtDKeNLF+4LeedPfJ3p
G/fOVY1dQg3sN9YTLEVQOhit4VO50Qrx6i8TUPPNeyweBepleTQ8f0/+mUSRDkOe
wB6RGkJwElvYUQS1K9UjUzwmK3N9RvnpXPXctsR53/+i7WiLvkRGo+lvlvA3a51D
Ao2QWKxnh4Qn05VNOc2R8T0DIhb/tP0=
-----END CERTIFICATE-----
"""

_SERVER_PEM = """\
-----BEGIN CERTIFICATE-----
MIIDTTCCAjWgAwIBAgIUThoIq+L2iGdXgL7kt1LBF2PVKc8wDQYJKoZIhvcNAQEL
BQAwGDEWMBQGA1UEAwwNcmF2ZXgtdGVzdC1jYTAgFw0yNjEyMjAxMzA5NTJaGA8y
MTI2MTEyNjEzMDk1MlowFDESMBAGA1UEAwwJbG9jYWxob3N0MIIBIjANBgkqhkiG
9w0BAQEFAAOCAQ8AMIIBCgKCAQEAhGcvbjsG6ENNHsKIVdYBRbTTqd2xVvMNNnKZ
jptY5pV9LQsDqWX2ZbK53SEYu8+tcqSULSOXOE8yf5R5Zyzjzku2xg3Z68VDsG3K
YYLPq3Ml5NPbao2OLwfPD7IMzNTzAnBjQvhQG2OPjt5JpNcWMFqGOiRf78pdiorq
fGHX+C5HhYuOu+3VSDkmDfffAO6OkGj/s8QaCO8m0MNwnhh+t5ErHJVvmC8yRiy+
8lpIupe51hOyB3E4ZDvrEP5w9I0owuUHSWcU0WJoLqbsMOXaAXlNpe3rdyd1/waR
whw6Yg4VlxZMLAM3gpJ7UI4N6gpjLKN70TxROmfCfrNsgJE5TwIDAQABo4GQMIGN
MCwGA1UdEQQlMCOCCWxvY2FsaG9zdIcEfwAAAYcQAAAAAAAAAAAAAAAAAAAAATAd
BgNVHSUEFjAUBggrBgEFBQcDAQYIKwYBBQUHAwIwHQYDVR0OBBYEFAwHO/toJi29
1mydoTr+CppJjtA7MB8GA1UdIwQYMBaAFL2ycU2uSNYbp86A/GXHrKf7rHXgMA0G
CSqGSIb3DQEBCwUAA4IBAQC6U2mgSruSavv2w8qKFaDS/YR9xJq2UQ9fUS/aNoQ2
2+2RjULGKrE+JAbFFVoDV+l2lHNxAbR0nAfqeCl7H6GcvFFo8SQxuaHRqkfYT4sD
WLqLFbLc4qlInMHgHljnRClHX+WBDHNi+VkITepthgwoUPIYhWxnDhtDlm/WI45D
9OyLW74o1k/DfeUSmlb09JH9kpvmwVSr39i+FxvwtqXl4Fe+FiZr+8IZvrT6FSXR
sXN6Z2JCcltGhosRJkQCu2SwI7982oC9wE2iBwMox3FLp9jniB/eorpgHkURQJm9
daQh7zIw+tlVXBw+40IgU2uVVPgAVlM+/4IfzyUibQVl
-----END CERTIFICATE-----
"""

_SERVER_KEY = """\
-----BEGIN PRIVATE KEY-----
MIIEuwIBADANBgkqhkiG9w0BAQEFAASCBKUwggShAgEAAoIBAQCEZy9uOwboQ00e
wohV1gFFtNOp3bFW8w02cpmOm1jmlX0tCwOpZfZlsrndIRi7z61ypJQtI5c4TzJ/
lHlnLOPOS7bGDdnrxUOwbcphgs+rcyXk09tqjY4vB88PsgzM1PMCcGNC+FAbY4+O
3kmk1xYwWoY6JF/vyl2Kiup8Ydf4LkeFi4677dVIOSYN998A7o6QaP+zxBoI7ybQ
w3CeGH63kSsclW+YLzJGLL7yWki6l7nWE7IHcThkO+sQ/nD0jSjC5QdJZxTRYmgu
puww5doBeU2l7et3J3X/BpHCHDpiDhWXFkwsAzeCkntQjg3qCmMso3vRPFE6Z8J+
s2yAkTlPAgMBAAECggEAOiwDwNCaVk3LgmpB8ESYRoIORSGsGuGqunNbWDaUtqqT
VsjyEOlFeqUt2CQEc+/o6ue4WqS6efkB3N/k/xnP9QF7CkVnq5j+BnQWaQVKLK/o
xEL4sjYDdFJf/StjSFN/eWDbm77xozb5CfJMNOpzS0dalg0JQZeNxaMHJyLt+pHo
/0WlHdPKvQe3/EZZjIF4o4vCD18ayQjDMPVyGKBcb1tRvB3kLxhanJTtSi4tZTZi
blsgi/ljqu97PxjJ++MMtCZQat0R9f5XsHb7iHPSZRr0rK+syncaH4X/ZQaIUQwx
R9K0EFy6bLFpiZHzKw13U1c5nKtmpKrKGjhl7MeVsQKBgQC4Nmt4O46hc8/WZnlv
r1BS1CNm4Vy/mB6sPXLDkMv33rSo4kbttxkPo/RgLMKzZPykNDtp3g2s0BS3E1Vf
q/wYaV/MOD63qxR55kkmh4D+1BXrCuy4FlzbGhkVcoJOSVaK2Th9sH0NBYHrt9JS
zaVmoZ7EFjfQZ6Unn/dQHpwsKwKBgQC4ABlGLaT0RXrRHw24Nx1XzaiblfRAmlse
eEgYjuLlMrstLxcCN5s7d1FNDTh94tQKsKSZ0n3GrnWitgS9Pf7Jw6q1hIK9ZC5o
NAAihYjSEJ+he+baaoTTRhWp4DNvhfGvOqgyR875YZgAG+3+GkXZBrgkZOSS439i
VXCFP1LBbQKBgQCtG2aum7kS+5Pp9G5Vh7fBvlxuR4Uy/q6ESVJZeO5TxdKbidgB
dzhzvCzfW/CzSEkpvXO/rs3HAdsVl3N47lN+VTeS36AAVSJu0vsW2+tajM70C1Yc
P9eOhd3gi7TsAHr1C9/MLVe2LuDCNAHPkjTGV0atGfvlOiC3NdngToOP9QKBgEwG
DmtGlK8wvewFjp+cdg0/NfkC3iaLIDbYr8El2G2mplum5zTNUOAjDn5thffNbpr0
HS5JIBqlHomZ9x9RrCIlLDVPiM1DxUDcq2mYDs3sfGg2T03TUQoSHQVRUy8zAobK
D5CmxseXITx6Tbz9kfp3okG3RhHC2XEBqDoFzeWJAn8a55/afhmdy5iEkEVbtMKN
uAqERPb8CiZYdt1P5A+PjErHPOBbwSqeWs5x0vVlWcKrdIAMqoO0C55skqUc/JcG
lXYNsgdiAFfnLe3XRsG/Y8DZ2C+tfKQQ7yjAf1ZZzVnHJPERuyn/itNb1k49oLLR
8OdkOMsM//zhWEtpQgBy
-----END PRIVATE KEY-----
"""

_OTHER_CA_PEM = """\
-----BEGIN CERTIFICATE-----
MIIDFTCCAf2gAwIBAgIUEtwisXrS/JgYXkapnqrxK1KR9HQwDQYJKoZIhvcNAQEL
BQAwGTEXMBUGA1UEAwwOcmF2ZXgtb3RoZXItY2EwIBcNMjYxMjIwMTMwOTUyWhgP
MjEyNjExMjYxMzA5NTJaMBkxFzAVBgNVBAMMDnJhdmV4LW90aGVyLWNhMIIBIjAN
BgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEA2rlLPH9uWUGhZEJtkXxecbsse+1e
5mroVd1Q47CR9G/xSXivcIHzeuer97GKIzAqlUkze9hT5qfCFCe0qlNB5QZjnLjC
jryBFRA+1R4zN1BRwy1lq6T9BhkSgk4CiCxW8vLEhVrzXSD1PZcJHoU32eLiu5am
/ZIQ+1Gqk8ia8MsSaNaD1+4lbqYittLv5vQnzYCnUgd+XfCgI7Pp2jJyS4Kf/f0/
rIbMPtEl7fzmc8ZEfIICegpWYRt426kNN4tZ5Wn0YrkzhUJzb6/zHT+nSGeeKUX5
AVBHsQBEwe1l1o6JGqPZcKugC1Lx50wDaRF8LxKtGWXWXxmA2ANugVr4CQIDAQAB
o1MwUTAdBgNVHQ4EFgQUmJp8jCYfWPaUFo4n/7gqAN8ZSfswHwYDVR0jBBgwFoAU
mJp8jCYfWPaUFo4n/7gqAN8ZSfswDwYDVR0TAQH/BAUwAwEB/zANBgkqhkiG9w0B
AQsFAAOCAQEAI5nldQsZbjenNE7pmwP9ylG4VPjyARU69UD5Pe/T/MreEJs82l5k
RDJXr5VQdktw98yvzemWBZDgh36N6Dai3nE26UGDsOb11FlefgvGp/yiW6/o0DEz
5qKZH0VfKSSbzS8y2tz5GrD5eDqQCr9hfujrsEs7JiNm6vKY0j9abE9GXnN5GOQr
S5/SnwK55XUjZwm5z95kqTExGH9G3niyvA55iuuSHBwWTmYcJDPCDAiTTntIiObp
YZuSz84mh3QcOb61Fyp7Rn6KcSq+rR7HiUkJHUOmm4NvCB8DXvzsIB4NPwjw70/y
7YwaQu2qc7uDokNSbCXcTs6casWVV35xOQ==
-----END CERTIFICATE-----
"""


@pytest.fixture
def certs(tmp_path):
    ca = tmp_path / "ca.pem"
    cert = tmp_path / "server.pem"
    key = tmp_path / "server.key"
    other_ca = tmp_path / "other_ca.pem"
    ca.write_text(_CA_PEM, encoding="utf-8")
    cert.write_text(_SERVER_PEM, encoding="utf-8")
    key.write_text(_SERVER_KEY, encoding="utf-8")
    other_ca.write_text(_OTHER_CA_PEM, encoding="utf-8")
    return {
        "ca": str(ca),
        "cert": str(cert),
        "key": str(key),
        "other_ca": str(other_ca),
    }


@pytest.fixture(autouse=True)
def clean_tls_env(monkeypatch):
    for var in (tls.CERT_ENV, tls.KEY_ENV, tls.CA_ENV, tls.SERVER_NAME_ENV, rendezvous.TOKEN_ENV):
        monkeypatch.delenv(var, raising=False)
    yield
    rendezvous.close_forwarders()


def test_tls_is_disabled_by_default():
    assert not tls.server_enabled()
    assert not tls.client_enabled()
    assert tls.server_context() is None
    assert tls.client_context() is None
    marker = object()
    assert tls.wrap_server(marker) is marker  # type: ignore[arg-type]
    assert tls.wrap_client(marker, "127.0.0.1") is marker  # type: ignore[arg-type]


def test_config_fingerprint_tracks_all_tls_vars(monkeypatch, certs):
    base = tls.config_fingerprint()
    for var, value in (
        (tls.CERT_ENV, certs["cert"]),
        (tls.KEY_ENV, certs["key"]),
        (tls.CA_ENV, certs["ca"]),
        (tls.SERVER_NAME_ENV, "localhost"),
    ):
        monkeypatch.setenv(var, value)
        assert tls.config_fingerprint() != base
        monkeypatch.delenv(var)


def test_invalid_tls_cert_fails_loudly(monkeypatch, tmp_path):
    monkeypatch.setenv(tls.CERT_ENV, str(tmp_path / "missing.pem"))
    with pytest.raises((OSError, ssl.SSLError)):
        tls.server_context()


@pytest.mark.parametrize("with_token", [False, True])
def test_rendezvous_over_tls(monkeypatch, certs, with_token):
    monkeypatch.setenv(tls.CERT_ENV, certs["cert"])
    monkeypatch.setenv(tls.KEY_ENV, certs["key"])
    monkeypatch.setenv(tls.CA_ENV, certs["ca"])
    if with_token:
        monkeypatch.setenv(rendezvous.TOKEN_ENV, "secret-token")

    gated = rendezvous.serve("127.0.0.1", 0)
    address = "127.0.0.1:%d" % gated.port
    try:
        assert rendezvous.heard(address, timeout=5) is None

        store = rendezvous.connect(address, "tls-job", timeout=10)
        assert rendezvous.register(store) == 0
        assert rendezvous.register(rendezvous.connect(address, "tls-job", timeout=10)) == 1

        # Plaintext raw client must be rejected by TLS listener.
        raw = socket.create_connection(("127.0.0.1", gated.port), timeout=5)
        try:
            raw.sendall(b"plain-tcp-garbage\r\n")
            raw.settimeout(5)
            data = raw.recv(64)
            assert data == b"" or not data.startswith(rendezvous.GATE_MAGIC)
        except OSError:
            pass
        finally:
            raw.close()

        # Wrong CA must fail probe as NOT_A_GATE.
        monkeypatch.setenv(tls.CA_ENV, certs["other_ca"])
        assert rendezvous.heard(address, timeout=5) == rendezvous.NOT_A_GATE
    finally:
        gated.close()


def test_close_forwarders_clears_cache(monkeypatch, certs):
    monkeypatch.setenv(tls.CERT_ENV, certs["cert"])
    monkeypatch.setenv(tls.KEY_ENV, certs["key"])
    monkeypatch.setenv(tls.CA_ENV, certs["ca"])

    gated = rendezvous.serve("127.0.0.1", 0)
    try:
        address = "127.0.0.1:%d" % gated.port
        rendezvous.connect(address, "job", timeout=10)
        assert len(rendezvous._FORWARDERS) >= 1
        rendezvous.close_forwarders()
        assert rendezvous._FORWARDERS == {}
    finally:
        gated.close()


def test_listener_caps_concurrent_connections():
    entered = threading.Event()
    release = threading.Event()
    active = 0
    max_seen = 0
    lock = threading.Lock()

    class HoldingListener(rendezvous._Listener):
        def handle(self, connection):
            nonlocal active, max_seen
            with lock:
                active += 1
                max_seen = max(max_seen, active)
                if active >= 2:
                    entered.set()
            try:
                release.wait(timeout=5)
            finally:
                with lock:
                    active -= 1
                connection.close()

    listener = HoldingListener("127.0.0.1", 0, max_connections=2)
    clients = []
    try:
        for _ in range(2):
            clients.append(socket.create_connection(("127.0.0.1", listener.port), timeout=5))
        assert entered.wait(timeout=5)

        extra = socket.create_connection(("127.0.0.1", listener.port), timeout=5)
        extra.settimeout(5)
        assert extra.recv(16) == b""
        extra.close()
        assert max_seen == 2

        release.set()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            with lock:
                if active == 0:
                    break
            time.sleep(0.02)

        # Slots are released after handlers finish.
        release.clear()
        after = socket.create_connection(("127.0.0.1", listener.port), timeout=5)
        release.set()
        after.close()
    finally:
        release.set()
        for c in clients:
            c.close()
        listener.close()


def test_listener_supports_ipv6_loopback():
    try:
        probe = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        probe.bind(("::1", 0))
        probe.close()
    except OSError:
        pytest.skip("IPv6 loopback is not available on this host")

    class EchoListener(rendezvous._Listener):
        def handle(self, connection):
            try:
                data = connection.recv(16)
                connection.sendall(data)
            finally:
                connection.close()

    listener = EchoListener("::1", 0)
    try:
        with socket.create_connection(("::1", listener.port), timeout=5) as sock:
            sock.sendall(b"ping")
            assert sock.recv(16) == b"ping"
    finally:
        listener.close()


def test_delta_exchange_over_tls(monkeypatch, certs, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("moonclip")

    from ravex._dist import report as _report
    from ravex._dist.exchange import DeltaExchange
    from test_dist_exchange import FakeStore

    monkeypatch.setenv(tls.CERT_ENV, certs["cert"])
    monkeypatch.setenv(tls.KEY_ENV, certs["key"])
    monkeypatch.setenv(tls.CA_ENV, certs["ca"])
    monkeypatch.setenv(tls.SERVER_NAME_ENV, "localhost")

    store = FakeStore()
    r0 = DeltaExchange(0, store, root=str(tmp_path / "r0"), node="n0", patience=5.0)
    r1 = DeltaExchange(1, store, root=str(tmp_path / "r1"), node="n1", patience=5.0)
    assert r0.start()
    assert r1.start()
    try:
        delta = {"w": torch.randn(3, 4)}
        expected = _report.expectation(delta)
        r0.publish(delta, 1, 5)
        fetched = r1.fetch(0, 1, expected, time.monotonic() + 10.0)
        assert fetched is not None
        assert torch.equal(fetched.delta["w"], delta["w"])

        # Untrusted CA must fail to fetch.
        r1._client_ssl = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        r1._client_ssl.load_verify_locations(cafile=certs["other_ca"])
        assert r1.fetch(0, 1, expected, time.monotonic() + 5.0) is None
    finally:
        r0.close()
        r1.close()
