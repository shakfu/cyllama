"""Regression tests for the MCP client transports and the JSON-RPC server (review 261129)."""

import http.server
import io
import json
import logging
import sys
import threading
import time

import pytest

import cyllama
from cyllama.agents import jsonrpc as _jsonrpc
from cyllama.agents import mcp as _mcp
from cyllama.agents.jsonrpc import (
    ErrorCode,
    JsonRpcRequest,
    JsonRpcResponse,
    JsonRpcServer,
    RpcError,
    StdioTransport,
)
from cyllama.agents.mcp import McpClient, McpHttpConnection, McpServerConfig, McpStdioConnection, McpTransportType

# ---------------------------------------------------------------------------
# Streamable HTTP
# ---------------------------------------------------------------------------


class _StreamableHandler(http.server.BaseHTTPRequestHandler):
    """Fake MCP server: initialize answers JSON with a session id, tools/list answers SSE."""

    mcp_version = "2025-06-18"
    session_id = "sess-1"
    delete_status = 200
    expire_session = False
    sse_without_response = False

    def _record(self, body):
        self.server.log.append({"verb": self.command, "headers": dict(self.headers), "body": body})

    def do_DELETE(self):
        self._record(None)
        self.send_response(self.delete_status)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        msg = json.loads(raw)
        self._record(msg)
        if "method" not in msg or "id" not in msg:  # notification or reply to our request
            self.send_response(202)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.expire_session and self.headers.get("Mcp-Session-Id"):
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if msg["method"] == "initialize":
            result = {"protocolVersion": self.mcp_version, "capabilities": {}, "serverInfo": {"name": "fake"}}
            body = json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            if self.session_id:
                self.send_header("Mcp-Session-Id", self.session_id)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        events = [
            ": comment line",
            'event: message\ndata: {"jsonrpc":"2.0","id":"srv-ping","method":"ping"}',
            'data: {"jsonrpc":"2.0","method":"notifications/message","params":{}}',
            "data: not json",
            'data: {"jsonrpc":"2.0","id":12345,"result":"stale"}',
        ]
        if not self.sse_without_response:
            # split over two data lines, which SSE joins with a newline
            result = {"tools": [{"name": "t1"}]} if msg["method"] == "tools/list" else {"resources": []}
            events.append('data: {"jsonrpc":"2.0","id":%d,\ndata: "result":%s}' % (msg["id"], json.dumps(result)))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for event in events:
            self.wfile.write(event.encode() + b"\n\n")
            self.wfile.flush()

    def log_message(self, *args):
        pass


@pytest.fixture
def mcp_http():
    servers = []

    def make(**attrs):
        handler = type("H", (_StreamableHandler,), attrs)
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        srv.log = []
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        config = McpServerConfig(
            name="h", transport=McpTransportType.HTTP, url=f"http://127.0.0.1:{srv.server_address[1]}/mcp"
        )
        return srv, config

    yield make
    for srv in servers:
        srv.shutdown()
        srv.server_close()


def _posts(srv, method=None):
    return [e for e in srv.log if e["verb"] == "POST" and (method is None or e["body"].get("method") == method)]


def _header(entry, name):
    return {k.lower(): v for k, v in entry["headers"].items()}.get(name.lower())


def test_http_streamable_session_headers_sse_and_delete(mcp_http):
    srv, config = mcp_http()
    client = McpClient([config])
    client.connect_all()
    # the SSE body was rejected as invalid JSON, so no tools were found
    assert [t.name for t in client.get_tools()] == ["t1"]

    init = _posts(srv, "initialize")[0]
    assert init["body"]["params"]["protocolVersion"] == "2025-06-18"
    assert init["body"]["params"]["clientInfo"]["version"] == cyllama.__version__
    assert _header(init, "Mcp-Session-Id") is None
    assert _header(init, "MCP-Protocol-Version") is None
    for entry in _posts(srv):
        assert _header(entry, "Accept") == "application/json, text/event-stream"
    for entry in _posts(srv)[1:]:
        assert _header(entry, "Mcp-Session-Id") == "sess-1"
        assert _header(entry, "MCP-Protocol-Version") == "2025-06-18"

    # the server's ping inside the SSE stream is answered with a POSTed reply
    replies = [e["body"] for e in _posts(srv) if e["body"].get("id") == "srv-ping"]
    assert replies and all(r == {"jsonrpc": "2.0", "id": "srv-ping", "result": {}} for r in replies)

    client.disconnect_all()
    deletes = [e for e in srv.log if e["verb"] == "DELETE"]
    assert len(deletes) == 1 and _header(deletes[0], "Mcp-Session-Id") == "sess-1"


def test_http_negotiated_older_version_is_sent(mcp_http):
    srv, config = mcp_http(mcp_version="2025-03-26", session_id=None)
    with McpClient([config]) as client:
        assert client.is_connected
    later = _posts(srv)[1:]
    assert later and all(_header(e, "MCP-Protocol-Version") == "2025-03-26" for e in later)
    assert all(_header(e, "Mcp-Session-Id") is None for e in later)
    assert not [e for e in srv.log if e["verb"] == "DELETE"]  # no session, nothing to end


def test_http_unsupported_version_disconnects(mcp_http):
    srv, config = mcp_http(mcp_version="1999-01-01")
    client = McpClient()
    with pytest.raises(RuntimeError, match="unsupported protocol version"):
        client._connect_server(config)
    assert not client.is_connected
    assert [e for e in srv.log if e["verb"] == "DELETE"]


def test_http_delete_405_is_ignored(mcp_http, caplog):
    srv, config = mcp_http(delete_status=405)
    conn = McpHttpConnection(config)
    conn.send_request("initialize", {})
    with caplog.at_level(logging.WARNING, logger="cyllama.agents.mcp"):
        conn.disconnect()
    assert "DELETE failed" not in caplog.text
    conn.disconnect()  # idempotent: the session is gone
    assert len([e for e in srv.log if e["verb"] == "DELETE"]) == 1


def test_http_expired_session_is_dropped(mcp_http):
    srv, config = mcp_http(expire_session=True)
    conn = McpHttpConnection(config)
    conn.send_request("initialize", {})
    with pytest.raises(RuntimeError, match="ended the session"):
        conn.send_request("tools/list")
    assert conn._session_id is None


def test_http_invalid_session_id_rejected(mcp_http):
    srv, config = mcp_http(session_id="bad\x7fid")
    with pytest.raises(RuntimeError, match="invalid Mcp-Session-Id"):
        McpHttpConnection(config).send_request("initialize", {})


def test_http_sse_stream_without_response(mcp_http):
    srv, config = mcp_http(sse_without_response=True)
    with pytest.raises(RuntimeError, match="closed the SSE stream"):
        McpHttpConnection(config).send_request("tools/list")


@pytest.mark.parametrize(
    "url,warns",
    [
        ("http://example.com/mcp", True),
        ("http://10.0.0.1/mcp", True),
        ("http://localhost:9000/mcp", False),
        ("http://127.0.0.1:9000/mcp", False),
        ("http://[::1]:9000/mcp", False),
        ("https://example.com/mcp", False),
    ],
)
def test_plain_http_to_remote_host_warns(url, warns, caplog):
    with caplog.at_level(logging.WARNING, logger="cyllama.agents.mcp"):
        McpServerConfig(name="h", transport=McpTransportType.HTTP, url=url).validate()
    assert ("unencrypted" in caplog.text) is warns


# ---------------------------------------------------------------------------
# stdio
# ---------------------------------------------------------------------------

_NOISY = r"""
import json, sys
for line in sys.stdin:
    req = json.loads(line)
    print("starting up...", flush=True)
    print(json.dumps({"jsonrpc": "2.0", "id": req["id"], "result": {"ok": True}}), flush=True)
"""

_PINGS_FIRST = r"""
import json, sys
print(json.dumps({"jsonrpc": "2.0", "id": "srv-1", "method": "ping"}), flush=True)
first = json.loads(sys.stdin.readline())
with open(sys.argv[1], "w") as f:
    json.dump(first, f)
for line in sys.stdin:
    req = json.loads(line)
    print(json.dumps({"jsonrpc": "2.0", "id": req["id"], "result": first}), flush=True)
"""


def _stdio(*args):
    conn = McpStdioConnection(McpServerConfig(name="s", command=sys.executable, args=list(args), request_timeout=10))
    conn.connect()
    return conn


def test_stdio_non_json_line_is_skipped():
    # the log line raised ValueError out of send_request
    conn = _stdio("-c", _NOISY)
    try:
        assert conn.send_request("x") == {"ok": True}
        assert conn.send_request("y") == {"ok": True}
    finally:
        conn.disconnect()


def test_stdio_ping_answered_with_no_request_in_flight(tmp_path):
    marker = tmp_path / "first.json"
    conn = _stdio("-c", _PINGS_FIRST, str(marker))
    try:
        deadline = time.monotonic() + 10
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert marker.exists(), "ping was not answered while idle"
        assert conn.send_request("x") == {"jsonrpc": "2.0", "id": "srv-1", "result": {}}
    finally:
        conn.disconnect()


def test_stdio_queue_bounded_and_eof_still_delivered():
    conn = McpStdioConnection(McpServerConfig(name="s", command="unused"))
    assert conn._responses.maxsize == _mcp.MAX_QUEUED_MESSAGES
    for i in range(_mcp.MAX_QUEUED_MESSAGES):
        conn._responses.put_nowait(JsonRpcResponse(id=1000 + i, result=None))
    conn._put_eof()  # must not block on the full queue
    with pytest.raises(RuntimeError, match="closed connection"):
        conn._await_response(request_id=1, timeout=5.0)


# ---------------------------------------------------------------------------
# JSON-RPC server
# ---------------------------------------------------------------------------


def test_jsonrpc_timeout_race_returns_late_response_without_leak(monkeypatch):
    server = JsonRpcServer(StdioTransport(io.StringIO(), io.StringIO()))

    class RacingEvent(threading.Event):
        def wait(self, timeout=None):
            # the response arrives after the wait expired but before the timeout path takes the lock
            server._handle_message(JsonRpcResponse(id=1, result="late"))
            return False

    monkeypatch.setattr(_jsonrpc.threading, "Event", RacingEvent)
    response = server.send_request("m", timeout=0.01)
    assert response.result == "late"
    assert server._pending_responses == {} and server._pending_requests == {}


def test_jsonrpc_rpc_error_sets_code():
    server = JsonRpcServer(StdioTransport(io.StringIO(), io.StringIO()))

    def handler(params):
        raise RpcError(ErrorCode.INVALID_PARAMS, "sessionId is required", data={"field": "sessionId"})

    server.register("m", handler)
    response = server._handle_message(JsonRpcRequest(method="m", id=1))
    assert response.error.code == ErrorCode.INVALID_PARAMS == -32602
    assert response.error.message == "sessionId is required"
    assert response.error.data == {"field": "sessionId"}


class _RotatingSessionHandler(http.server.BaseHTTPRequestHandler):
    """Fake server that issues a new session id per initialize and 404s ids in ``server.expired``."""

    def do_DELETE(self):
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _reply(self, msg_id, result, headers=()):
        body = json.dumps({"jsonrpc": "2.0", "id": msg_id, "result": result}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        for k, v in headers:
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        msg = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        sid = self.headers.get("Mcp-Session-Id")
        self.server.log.append((msg.get("method"), sid))
        if "method" not in msg or "id" not in msg:
            self.send_response(202)
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif sid in self.server.expired:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif msg["method"] == "initialize":
            self.server.n_sessions += 1
            result = {"protocolVersion": "2025-06-18", "capabilities": {}, "serverInfo": {"name": "fake"}}
            self._reply(msg["id"], result, [("Mcp-Session-Id", f"sess-{self.server.n_sessions}")])
        elif msg["method"] == "tools/list":
            self._reply(msg["id"], {"tools": [{"name": "echo"}]})
        elif msg["method"] == "resources/list":
            self._reply(msg["id"], {"resources": []})
        else:
            self._reply(msg["id"], {"content": [{"type": "text", "text": "ok"}]})

    def log_message(self, *args):
        pass


@pytest.fixture
def rotating_server():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RotatingSessionHandler)
    srv.log, srv.expired, srv.n_sessions = [], set(), 0
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    config = McpServerConfig(name="r", transport=McpTransportType.HTTP, url=f"http://127.0.0.1:{srv.server_address[1]}")
    yield srv, config
    srv.shutdown()
    srv.server_close()


def test_client_reinitializes_after_session_expiry(rotating_server):
    # the spec requires a new session on 404; the client raised and every later call failed
    srv, config = rotating_server
    client = McpClient([config])
    client.connect_all()
    srv.expired.add("sess-1")
    srv.log.clear()
    assert client.call_tool("r/echo", {}) == "ok"
    assert srv.log == [
        ("tools/call", "sess-1"),
        ("initialize", None),
        ("notifications/initialized", "sess-2"),
        ("tools/call", "sess-2"),
    ]
    client.disconnect_all()


def test_client_retries_only_once(rotating_server):
    srv, config = rotating_server
    client = McpClient([config])
    client.connect_all()
    srv.expired.update({"sess-1", "sess-2"})
    with pytest.raises(_mcp.McpSessionExpired):
        client.call_tool("r/echo", {})
    assert [m for m, _ in srv.log].count("tools/call") == 2
    client.disconnect_all()
