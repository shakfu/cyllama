"""
Model Context Protocol (MCP) client implementation.

Provides connectivity to MCP servers via stdio and HTTP transports,
enabling cyllama agents to access external tools and resources.
"""

import ipaddress
import logging
import queue
import subprocess
import threading
import time
import os
from typing import Any, Callable, Dict, List, Optional, Protocol, runtime_checkable
from dataclasses import dataclass
from enum import Enum
import urllib.error
import urllib.parse
import urllib.request

from .tools import Tool
from .jsonrpc import (
    ErrorCode,
    JsonRpcError,
    JsonRpcRequest,
    JsonRpcResponse,
    parse_message,
    serialize_message,
)

logger = logging.getLogger(__name__)

# Default timeout values (in seconds)
DEFAULT_REQUEST_TIMEOUT = 30.0
DEFAULT_SHUTDOWN_TIMEOUT = 5.0

# Largest HTTP response body or stdout line accepted from an MCP server.
MAX_MESSAGE_BYTES = 16 * 1024 * 1024
# Cap on pages fetched from one paginated */list call; a server repeating a cursor would loop forever.
MAX_LIST_PAGES = 100
# Stdout messages buffered ahead of the reader; when full, the reader stops reading the server's stdout.
MAX_QUEUED_MESSAGES = 64

# Newest first; the first is requested in initialize, any is accepted back.
SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")

# Environment variables a stdio server inherits unless inherit_env is set;
# the rest of the parent environment (API keys, tokens) stays out of it.
_INHERITED_ENV = (
    (
        "APPDATA",
        "HOMEDRIVE",
        "HOMEPATH",
        "LOCALAPPDATA",
        "PATH",
        "PROCESSOR_ARCHITECTURE",
        "SYSTEMDRIVE",
        "SYSTEMROOT",
        "TEMP",
        "USERNAME",
        "USERPROFILE",
    )
    if os.name == "nt"
    else ("HOME", "LOGNAME", "PATH", "SHELL", "TERM", "USER", "LANG", "LC_ALL", "TMPDIR")
)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects: urllib would resend the configured headers, credentials included, to the new host."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        raise urllib.error.HTTPError(req.full_url, code, f"redirect to {newurl} refused", headers, fp)


_HTTP_OPENER = urllib.request.build_opener(_NoRedirect)


class McpTransportType(Enum):
    """MCP server transport types."""

    STDIO = "stdio"
    HTTP = "http"
    SSE = "sse"  # Server-Sent Events (not implemented initially)


@dataclass
class McpServerConfig:
    """Configuration for an MCP server connection."""

    name: str
    transport: McpTransportType = McpTransportType.STDIO

    # Stdio transport options
    command: Optional[str] = None
    args: Optional[List[str]] = None
    env: Optional[Dict[str, str]] = None
    cwd: Optional[str] = None

    # HTTP transport options
    url: Optional[str] = None
    headers: Optional[Dict[str, str]] = None

    # Timeout options
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT
    shutdown_timeout: float = DEFAULT_SHUTDOWN_TIMEOUT

    # Stdio: pass the whole parent environment, not just _INHERITED_ENV plus `env`.
    inherit_env: bool = False

    def validate(self) -> None:
        """Validate the configuration."""
        if self.transport == McpTransportType.STDIO:
            if not self.command:
                raise ValueError(f"MCP server '{self.name}': stdio transport requires 'command'")
        elif self.transport == McpTransportType.HTTP:
            if not self.url:
                raise ValueError(f"MCP server '{self.name}': http transport requires 'url'")
            parts = urllib.parse.urlsplit(self.url)
            if parts.scheme not in ("http", "https"):
                raise ValueError(f"MCP server '{self.name}': url must be http or https, got {parts.scheme!r}")
            if parts.scheme == "http" and not _is_loopback(parts.hostname):
                logger.warning(
                    "MCP server '%s': plain http to %s sends requests and headers unencrypted",
                    self.name,
                    parts.hostname,
                )


def _is_loopback(host: Optional[str]) -> bool:
    if host is None:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@dataclass
class McpTool:
    """Tool definition from an MCP server."""

    name: str
    description: str
    input_schema: Dict[str, Any]
    server_name: str

    def to_cyllama_tool(self, call_func: Callable[..., Any]) -> Tool:
        """Convert to a cyllama Tool instance."""
        full_name = f"{self.server_name}/{self.name}"

        def make_tool_func(name: str, func: Callable[..., Any]) -> Callable[..., Any]:
            def tool_wrapper(**kwargs: Any) -> Any:
                return func(name, kwargs)

            return tool_wrapper

        return Tool(
            name=full_name,
            description=f"[{self.server_name}] {self.description}",
            func=make_tool_func(full_name, call_func),
            parameters=self.input_schema,
        )


@dataclass
class McpResource:
    """Resource definition from an MCP server."""

    uri: str
    name: str
    description: Optional[str] = None
    mime_type: Optional[str] = None
    server_name: str = ""


@runtime_checkable
class McpConnectionProtocol(Protocol):
    """Structural contract for MCP transport connections.

    Satisfied by :class:`McpStdioConnection` and :class:`McpHttpConnection`
    (Streamable HTTP), and any future transport (the legacy HTTP+SSE
    ``McpTransportType.SSE`` enum member is reserved). Replaces the
    previous ``Union[McpStdioConnection, McpHttpConnection]`` alias so
    new transports can drop in without touching call sites.
    """

    def connect(self) -> None:
        """Establish the transport (start subprocess, validate URL, etc.)."""
        ...

    def disconnect(self) -> None:
        """Tear down the transport. Safe to call multiple times."""
        ...

    def send_request(
        self,
        method: str,
        params: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> Any:
        """Send a JSON-RPC request and return its result.

        ``timeout=None`` uses ``config.request_timeout``.
        """
        ...

    def send_notification(self, method: str, params: Optional[Dict[str, Any]] = None) -> None:
        """Send a JSON-RPC notification (no response expected)."""
        ...


def _server_request_reply(request: JsonRpcRequest) -> JsonRpcResponse:
    """Reply to a server-to-client request.

    The spec requires a reply to every request (``ping`` gets ``{}``). Unanswered, a
    server waits on it. No other client feature is implemented, so the rest get -32601.
    """
    if request.method == "ping":
        return JsonRpcResponse(id=request.id, result={})
    error = JsonRpcError(code=ErrorCode.METHOD_NOT_FOUND, message=f"Method not found: {request.method}")
    return JsonRpcResponse(id=request.id, error=error)


class McpStdioConnection(McpConnectionProtocol):
    """
    MCP connection over stdio to a subprocess.
    """

    def __init__(self, config: McpServerConfig) -> None:
        self._config = config
        self._process: Optional["subprocess.Popen[str]"] = None
        self._request_id = 0
        self._lock = threading.Lock()
        self._read_lock = threading.Lock()  # one request awaits a response at a time
        self._write_lock = threading.Lock()  # stdin is shared with the reader's replies
        self._responses: "queue.Queue[Optional[JsonRpcResponse]]" = queue.Queue(MAX_QUEUED_MESSAGES)
        self._readers: List[threading.Thread] = []

    def connect(self) -> None:
        """Start the MCP server subprocess."""
        if self._config.inherit_env:
            env = os.environ.copy()
        else:
            env = {k: os.environ[k] for k in _INHERITED_ENV if k in os.environ}
        if self._config.env:
            env.update(self._config.env)

        if not self._config.command:
            raise RuntimeError(f"MCP server '{self._config.name}': stdio transport requires command")
        cmd: List[str] = [self._config.command] + list(self._config.args or [])
        logger.info("Starting MCP server '%s': %s", self._config.name, " ".join(cmd))

        self._process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            cwd=self._config.cwd,
            text=True,
            bufsize=1,  # Line buffered
        )
        self._start_readers()

    def _start_readers(self) -> None:
        """Drain stdout into a queue and stderr into the log.

        Both are needed. Reading stdout on a thread is what lets
        send_request honour its timeout, since a blocking readline() on the
        calling thread cannot be interrupted. Draining stderr keeps a chatty
        server from filling that pipe and blocking on its own diagnostics,
        which would stall stdin processing even while stdout is healthy.

        The stdout reader answers server requests itself, so a ``ping`` sent
        between client requests is answered. Only responses are queued.
        """
        process = self._process
        assert process is not None
        name = self._config.name
        out_stream: Any = process.stdout
        err_stream: Any = process.stderr

        def _read_stdout() -> None:
            try:
                while True:
                    line = out_stream.readline(MAX_MESSAGE_BYTES + 1)
                    if not line:
                        break
                    if len(line) > MAX_MESSAGE_BYTES:
                        logger.error("MCP server '%s' sent a line over %d bytes; dropped", name, MAX_MESSAGE_BYTES)
                        while line and not line.endswith("\n"):
                            line = out_stream.readline(MAX_MESSAGE_BYTES)
                        continue
                    self._dispatch_line(line)
            except (ValueError, OSError):
                pass  # pipe closed during shutdown
            except Exception:
                logger.exception("MCP server '%s' stdout reader stopped", name)
            finally:
                self._put_eof()

        def _read_stderr() -> None:
            try:
                for line in err_stream:
                    logger.debug("MCP server '%s' stderr: %s", name, line.rstrip("\n"))
            except (ValueError, OSError):
                pass
            except Exception:
                logger.exception("MCP server '%s' stderr reader stopped", name)

        self._readers = []
        for target, stream, suffix in (
            (_read_stdout, out_stream, "stdout"),
            (_read_stderr, err_stream, "stderr"),
        ):
            if stream is None:
                continue
            reader = threading.Thread(target=target, name=f"mcp-{name}-{suffix}", daemon=True)
            reader.start()
            self._readers.append(reader)

    def _dispatch_line(self, line: str) -> None:
        """Queue a response, answer a request, drop a notification or a non-JSON-RPC line."""
        line = line.strip()
        if not line:
            return
        try:
            msg = parse_message(line)
        except ValueError as e:
            logger.warning("MCP server '%s' sent an invalid message, skipped: %s", self._config.name, e)
            return
        if isinstance(msg, JsonRpcResponse):
            self._responses.put(msg)  # blocks when full: back-pressure on the server's stdout
        elif msg.is_notification:
            logger.debug("MCP server '%s' sent a notification, ignoring", self._config.name)
        else:
            try:
                self._answer_server_request(msg)
            except (OSError, ValueError) as e:
                logger.warning("MCP server '%s': could not answer %s: %s", self._config.name, msg.method, e)

    def _put_eof(self) -> None:
        """Queue the EOF sentinel, dropping the oldest queued response if the queue is full."""
        while True:
            try:
                self._responses.put_nowait(None)
                return
            except queue.Full:
                try:
                    self._responses.get_nowait()
                except queue.Empty:
                    pass

    def disconnect(self) -> None:
        """Stop the MCP server subprocess."""
        if self._process:
            logger.info("Stopping MCP server '%s'", self._config.name)
            self._process.terminate()
            try:
                self._process.wait(timeout=self._config.shutdown_timeout)
            except subprocess.TimeoutExpired:
                self._process.kill()
            for reader in self._readers:
                reader.join(timeout=1.0)
            self._readers = []
            self._process = None

    def _next_id(self) -> int:
        with self._lock:
            self._request_id += 1
            return self._request_id

    def send_request(
        self, method: str, params: Optional[Dict[str, Any]] = None, timeout: Optional[float] = None
    ) -> Any:
        """
        Send a JSON-RPC request and wait for response.

        Args:
            method: RPC method name
            params: Method parameters
            timeout: Response timeout in seconds (defaults to config.request_timeout)

        Returns:
            The result from the response

        Raises:
            RuntimeError: If request fails or times out
        """
        if not self._process or self._process.poll() is not None:
            raise RuntimeError(f"MCP server '{self._config.name}' is not running")

        if self._process.stdin is None or self._process.stdout is None:
            raise RuntimeError(f"MCP server '{self._config.name}' stdio not available")

        # Use config timeout if not specified
        if timeout is None:
            timeout = self._config.request_timeout

        request_id = self._next_id()
        request = JsonRpcRequest(method=method, params=params, id=request_id)
        request_str = serialize_message(request) + "\n"

        logger.debug("MCP request to '%s': %s", self._config.name, method)

        try:
            with self._read_lock:
                with self._write_lock:
                    self._process.stdin.write(request_str)
                    self._process.stdin.flush()
                msg = self._await_response(request_id, timeout)
        except TimeoutError:
            raise  # TimeoutError subclasses OSError; don't report it as a lost connection
        except (BrokenPipeError, OSError) as e:
            raise RuntimeError(f"MCP server '{self._config.name}' connection lost: {e}") from e

        if msg.error:
            raise RuntimeError(f"MCP error from '{self._config.name}': {msg.error.message} (code: {msg.error.code})")

        return msg.result

    def _await_response(self, request_id: int, timeout: float) -> JsonRpcResponse:
        """Wait up to ``timeout`` seconds for the response to ``request_id``.

        Messages with another id are discarded: a request that timed out
        earlier may still have its late response sitting in the queue, and
        handing that to the next caller would return one request's result
        for another.

        Raises:
            TimeoutError: If no matching response arrives in time
            RuntimeError: If the server closed its stdout
        """
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"MCP server '{self._config.name}' did not respond within {timeout}s")
            try:
                msg = self._responses.get(timeout=remaining)
            except queue.Empty:
                raise TimeoutError(f"MCP server '{self._config.name}' did not respond within {timeout}s") from None
            if msg is None:
                self._put_eof()  # keep the connection marked closed for the next caller
                raise RuntimeError(f"MCP server '{self._config.name}' closed connection")
            if msg.id != request_id:
                logger.debug(
                    "MCP server '%s' sent a response for id %s while awaiting %s, discarding",
                    self._config.name,
                    msg.id,
                    request_id,
                )
                continue
            return msg

    def _answer_server_request(self, request: JsonRpcRequest) -> None:
        """Reply to a server-to-client request from the stdout reader thread."""
        reply = _server_request_reply(request)
        process = self._process
        if process is None or process.stdin is None:
            return
        with self._write_lock:
            process.stdin.write(serialize_message(reply) + "\n")
            process.stdin.flush()

    def send_notification(self, method: str, params: Optional[Dict[str, Any]] = None) -> None:
        """Send a notification (no response expected)."""
        if not self._process or self._process.poll() is not None:
            raise RuntimeError(f"MCP server '{self._config.name}' is not running")

        if self._process.stdin is None:
            raise RuntimeError(f"MCP server '{self._config.name}' stdin is not available")

        request = JsonRpcRequest(method=method, params=params, id=None)
        request_str = serialize_message(request) + "\n"

        try:
            with self._write_lock:
                self._process.stdin.write(request_str)
                self._process.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise RuntimeError(f"MCP server '{self._config.name}' connection lost: {e}") from e


class McpSessionExpired(RuntimeError):
    """The HTTP server answered 404 for our session id: the session ended and must be re-initialized."""


class McpHttpConnection(McpConnectionProtocol):
    """
    MCP connection over Streamable HTTP (MCP spec 2025-06-18, basic/transports).

    Each message is a POST. A request's reply is one JSON body or an SSE
    stream. The session id and protocol version from ``initialize`` go on
    every later request. The optional GET stream for server-initiated
    messages is not opened, and an interrupted SSE stream is not resumed.
    """

    def __init__(self, config: McpServerConfig) -> None:
        self._config = config
        self._request_id = 0
        self._lock = threading.Lock()
        self._session_id: Optional[str] = None
        self._protocol_version: Optional[str] = None

    def connect(self) -> None:
        """No-op: the session starts with the ``initialize`` request."""
        logger.info("Connecting to MCP HTTP server '%s' at %s", self._config.name, self._config.url)

    def disconnect(self) -> None:
        """End the session with DELETE, if the server assigned one. Safe to call repeatedly."""
        if self._session_id is None or not self._config.url:
            return
        req = urllib.request.Request(self._config.url, headers=self._headers(), method="DELETE")
        self._session_id = None
        self._protocol_version = None
        try:
            with _HTTP_OPENER.open(req, timeout=self._config.shutdown_timeout):
                pass
        except urllib.error.HTTPError as e:
            if e.code != 405:  # 405: the server does not let clients end sessions
                logger.warning("MCP server '%s': session DELETE failed: %s", self._config.name, e)
        except (urllib.error.URLError, OSError) as e:
            logger.warning("MCP server '%s': session DELETE failed: %s", self._config.name, e)

    def _next_id(self) -> int:
        with self._lock:
            self._request_id += 1
            return self._request_id

    def _headers(self) -> Dict[str, str]:
        headers = dict(self._config.headers or {})
        headers["Content-Type"] = "application/json"
        headers["Accept"] = "application/json, text/event-stream"
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        if self._protocol_version:
            headers["MCP-Protocol-Version"] = self._protocol_version
        return headers

    def _post(self, msg: Any, timeout: float) -> Any:
        """POST one JSON-RPC message; return the open response."""
        if not self._config.url:
            raise RuntimeError(f"MCP server '{self._config.name}': http transport requires url")
        data = serialize_message(msg).encode("utf-8")
        req = urllib.request.Request(self._config.url, data=data, headers=self._headers(), method="POST")
        try:
            return _HTTP_OPENER.open(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            if e.code == 404 and self._session_id:
                self._session_id = None
                raise McpSessionExpired(f"MCP server '{self._config.name}' ended the session (HTTP 404)") from e
            raise RuntimeError(f"MCP HTTP error: {e}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"MCP HTTP error: {e}") from e

    def send_request(
        self,
        method: str,
        params: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> Any:
        """Send a JSON-RPC request over HTTP; ``timeout=None`` uses ``config.request_timeout``."""
        if timeout is None:
            timeout = self._config.request_timeout
        if method == "initialize":
            self._session_id = None  # a new session starts without the old id
            self._protocol_version = None
        request_id = self._next_id()
        logger.debug("MCP HTTP request to '%s': %s", self._config.name, method)

        deadline = time.monotonic() + timeout
        with self._post(JsonRpcRequest(method=method, params=params, id=request_id), timeout) as response:
            if response.headers.get_content_type() == "text/event-stream":
                msg = self._read_sse(response, request_id, deadline)
            else:
                msg = self._read_json(response)
            if method == "initialize" and not msg.error:
                self._start_session(response.headers.get("Mcp-Session-Id"), msg.result)

        if msg.error:
            raise RuntimeError(f"MCP error from '{self._config.name}': {msg.error.message} (code: {msg.error.code})")

        return msg.result

    def _start_session(self, session_id: Optional[str], result: Any) -> None:
        if session_id is not None:
            # The spec limits session ids to visible ASCII; anything else could split the header.
            if not session_id or not all(0x21 <= ord(c) <= 0x7E for c in session_id):
                raise RuntimeError(f"MCP server '{self._config.name}' sent an invalid Mcp-Session-Id")
            self._session_id = session_id
        version = result.get("protocolVersion") if isinstance(result, dict) else None
        if version in SUPPORTED_PROTOCOL_VERSIONS:
            self._protocol_version = version

    def _read_json(self, response: Any) -> JsonRpcResponse:
        body = response.read(MAX_MESSAGE_BYTES + 1)
        if len(body) > MAX_MESSAGE_BYTES:
            raise RuntimeError(f"MCP HTTP response from '{self._config.name}' exceeds {MAX_MESSAGE_BYTES} bytes")
        msg = parse_message(body.decode("utf-8"))
        if not isinstance(msg, JsonRpcResponse):
            raise RuntimeError(f"Expected response, got: {type(msg)}")
        return msg

    def _read_sse(self, response: Any, request_id: int, deadline: float) -> JsonRpcResponse:
        """Read SSE events until the response to ``request_id``; answer server requests on the way."""
        data: List[str] = []
        size = 0
        while time.monotonic() < deadline:
            line = response.readline(MAX_MESSAGE_BYTES + 1)
            if not line:
                raise RuntimeError(
                    f"MCP server '{self._config.name}' closed the SSE stream before answering request {request_id}"
                )
            size += len(line)
            if size > MAX_MESSAGE_BYTES:
                raise RuntimeError(f"MCP SSE event from '{self._config.name}' exceeds {MAX_MESSAGE_BYTES} bytes")
            text = line.decode("utf-8").rstrip("\r\n")
            if text:
                field, _, value = text.partition(":")
                if field == "data":
                    data.append(value[1:] if value.startswith(" ") else value)
                continue  # event, id, retry and ":" comments are not used
            if data:  # a blank line ends the event
                msg = self._sse_message("\n".join(data), request_id)
                if msg is not None:
                    return msg
            data, size = [], 0
        raise TimeoutError(f"MCP server '{self._config.name}' did not respond within the timeout")

    def _sse_message(self, data: str, request_id: int) -> Optional[JsonRpcResponse]:
        try:
            msg = parse_message(data)
        except ValueError as e:
            logger.warning("MCP server '%s' sent an invalid SSE message, skipped: %s", self._config.name, e)
            return None
        if isinstance(msg, JsonRpcResponse):
            if msg.id == request_id:
                return msg
            logger.debug("MCP server '%s' sent a response for id %s, discarding", self._config.name, msg.id)
        elif not msg.is_notification:
            self._send_one_way(_server_request_reply(msg))
        return None

    def _send_one_way(self, msg: Any) -> None:
        """POST a notification or a reply; the server answers 202 with no body."""
        try:
            with self._post(msg, timeout=10.0):
                pass
        except RuntimeError as e:
            logger.warning("MCP message to '%s' failed: %s", self._config.name, e)

    def send_notification(self, method: str, params: Optional[Dict[str, Any]] = None) -> None:
        """Send a notification over HTTP."""
        if not self._config.url:
            raise RuntimeError(f"MCP server '{self._config.name}': http transport requires url")
        self._send_one_way(JsonRpcRequest(method=method, params=params, id=None))


# Backwards-compatible alias. New code should reference
# ``McpConnectionProtocol`` directly; ``McpConnection`` remains as a
# shorter local alias for the existing call sites in this module.
McpConnection = McpConnectionProtocol


class McpClient:
    """
    Client for connecting to multiple MCP servers.

    Discovers and aggregates tools from all connected servers,
    exposing them as cyllama Tool instances.
    """

    def __init__(self, servers: Optional[List[McpServerConfig]] = None):
        self._servers = servers or []
        self._connections: Dict[str, McpConnection] = {}
        self._tools: Dict[str, McpTool] = {}
        self._resources: Dict[str, McpResource] = {}
        self._connected = False

    def add_server(self, config: McpServerConfig) -> None:
        """Add an MCP server configuration."""
        config.validate()
        self._servers.append(config)

    def connect_all(self) -> None:
        """Connect to all configured MCP servers."""
        for config in self._servers:
            try:
                self._connect_server(config)
            except Exception as e:
                logger.error("Failed to connect to MCP server '%s': %s", config.name, e)

        self._connected = True

    def _connect_server(self, config: McpServerConfig) -> None:
        """Connect to a single MCP server."""
        config.validate()

        # Create connection based on transport type
        conn: McpConnection
        if config.transport == McpTransportType.STDIO:
            conn = McpStdioConnection(config)
        elif config.transport == McpTransportType.HTTP:
            conn = McpHttpConnection(config)
        else:
            raise ValueError(f"Unsupported transport: {config.transport}")

        # Reconnecting a name replaced its connection without stopping it, leaking the server process.
        self._drop_server(config.name)
        conn.connect()
        try:
            self._initialize_connection(config.name, conn)  # MCP handshake
        except BaseException:
            conn.disconnect()
            raise
        self._connections[config.name] = conn

        # Discover tools
        self._discover_tools(config.name, conn)

        # Discover resources
        self._discover_resources(config.name, conn)

    def _drop_server(self, name: str) -> None:
        """Disconnect the server ``name`` if connected, and forget its tools and resources."""
        old = self._connections.pop(name, None)
        if old is None:
            return
        self._tools = {k: t for k, t in self._tools.items() if t.server_name != name}
        self._resources = {k: r for k, r in self._resources.items() if r.server_name != name}
        try:
            old.disconnect()
        except Exception as e:
            logger.error("Error disconnecting from '%s': %s", name, e)

    def _send(self, name: str, conn: McpConnection, method: str, params: Optional[Dict[str, Any]] = None) -> Any:
        """Send a request; on an expired HTTP session, re-initialize and retry once, as the spec requires."""
        try:
            return conn.send_request(method, params)
        except McpSessionExpired:
            # A 404 means the server did not process the request, so a retry is safe.
            logger.info("MCP server '%s' ended the session; re-initializing", name)
            self._initialize_connection(name, conn)
            return conn.send_request(method, params)

    def _list_all(self, name: str, conn: McpConnection, method: str, key: str) -> List[Dict[str, Any]]:
        """Every item of a paginated ``*/list`` result, following ``nextCursor``."""
        items: List[Dict[str, Any]] = []
        cursor = None
        for _ in range(MAX_LIST_PAGES):
            result = self._send(name, conn, method, {"cursor": cursor} if cursor else None) or {}
            items.extend(result.get(key, []))
            cursor = result.get("nextCursor")
            if not cursor:
                return items
        logger.warning("%s: stopped after %d pages", method, MAX_LIST_PAGES)
        return items

    def _initialize_connection(self, name: str, conn: McpConnection) -> None:
        """Perform MCP initialization handshake."""
        from .. import __version__

        result = conn.send_request(
            "initialize",
            {
                "protocolVersion": SUPPORTED_PROTOCOL_VERSIONS[0],
                # No client features: declaring roots obliged us to answer roots/list, which we cannot.
                "capabilities": {},
                "clientInfo": {"name": "cyllama", "version": __version__},
            },
        )
        version = result.get("protocolVersion")
        if version not in SUPPORTED_PROTOCOL_VERSIONS:
            # The spec says a client SHOULD disconnect from a version it does not support.
            raise RuntimeError(f"MCP server '{name}' negotiated unsupported protocol version {version!r}")
        logger.info("MCP server '%s' initialized: %s", name, result.get("serverInfo", {}))

        # Send initialized notification
        conn.send_notification("notifications/initialized")

    def _discover_tools(self, name: str, conn: McpConnection) -> None:
        """Discover tools from an MCP server."""
        try:
            tools = self._list_all(name, conn, "tools/list", "tools")

            for tool_def in tools:
                tool = McpTool(
                    name=tool_def["name"],
                    description=tool_def.get("description", ""),
                    input_schema=tool_def.get("inputSchema", {"type": "object", "properties": {}}),
                    server_name=name,
                )
                full_name = f"{name}/{tool.name}"
                self._tools[full_name] = tool
                logger.debug("Discovered MCP tool: %s", full_name)

            logger.info("Discovered %d tools from MCP server '%s'", len(tools), name)

        except Exception as e:
            logger.warning("Failed to discover tools from '%s': %s", name, e)

    def _discover_resources(self, name: str, conn: McpConnection) -> None:
        """Discover resources from an MCP server."""
        try:
            resources = self._list_all(name, conn, "resources/list", "resources")

            for res_def in resources:
                resource = McpResource(
                    uri=res_def["uri"],
                    name=res_def.get("name", res_def["uri"]),
                    description=res_def.get("description"),
                    mime_type=res_def.get("mimeType"),
                    server_name=name,
                )
                self._resources[resource.uri] = resource
                logger.debug("Discovered MCP resource: %s", resource.uri)

            logger.info("Discovered %d resources from MCP server '%s'", len(resources), name)

        except Exception as e:
            logger.warning("Failed to discover resources from '%s': %s", name, e)

    def disconnect_all(self) -> None:
        """Disconnect from all MCP servers."""
        for name, conn in self._connections.items():
            try:
                conn.disconnect()
            except Exception as e:
                logger.error("Error disconnecting from '%s': %s", name, e)

        self._connections.clear()
        self._tools.clear()
        self._resources.clear()
        self._connected = False

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Any:
        """
        Call a tool on an MCP server.

        Args:
            name: Full tool name (server_name/tool_name)
            arguments: Tool arguments

        Returns:
            Tool result

        Raises:
            ValueError: If tool not found
            RuntimeError: If tool call fails
        """
        if "/" not in name:
            raise ValueError(f"Invalid tool name '{name}': expected 'server/tool' format")

        server_name, tool_name = name.split("/", 1)

        if server_name not in self._connections:
            raise ValueError(f"MCP server '{server_name}' not connected")

        conn = self._connections[server_name]

        result = self._send(server_name, conn, "tools/call", {"name": tool_name, "arguments": arguments})
        if not isinstance(result, dict):
            return None

        # MCP returns content array; isError marks a failed call whose content is the message
        content = result.get("content") or []
        if result.get("isError"):
            text = "; ".join(str(i.get("text", "")) for i in content if isinstance(i, dict))
            raise RuntimeError(f"MCP tool '{name}' failed: {text or 'no details'}")
        if not content:
            return None

        # All text items: returning the first dropped the rest of a multi-part result
        texts = [str(i.get("text", "")) for i in content if isinstance(i, dict) and i.get("type") == "text"]
        if texts:
            return "\n".join(texts)

        # Return first content item's data
        return content[0]

    def read_resource(self, uri: str) -> str:
        """
        Read a resource from an MCP server.

        Args:
            uri: Resource URI

        Returns:
            Resource content as string
        """
        resource = self._resources.get(uri)
        if not resource:
            raise ValueError(f"Resource not found: {uri}")

        conn = self._connections.get(resource.server_name)
        if not conn:
            raise ValueError(f"MCP server '{resource.server_name}' not connected")

        result = self._send(resource.server_name, conn, "resources/read", {"uri": uri})
        contents = result.get("contents", [])

        if not contents:
            return ""

        # Return text content
        for item in contents:
            if "text" in item:
                return str(item["text"])

        return ""

    def get_tools(self) -> List[McpTool]:
        """Get all discovered MCP tools."""
        return list(self._tools.values())

    def get_tools_for_agent(self) -> List[Tool]:
        """
        Convert MCP tools to cyllama Tool instances.

        Returns:
            List of Tool instances that call MCP servers
        """
        return [tool.to_cyllama_tool(self.call_tool) for tool in self._tools.values()]

    def get_resources(self) -> List[McpResource]:
        """Get all discovered MCP resources."""
        return list(self._resources.values())

    def get_capabilities(self) -> Dict[str, Any]:
        """
        Get MCP capabilities for ACP initialization.

        Returns:
            Capabilities dict for ACP initialize response
        """
        return {
            "servers": [
                {
                    "name": config.name,
                    "transport": config.transport.value,
                    "connected": config.name in self._connections,
                    "tools": len([t for t in self._tools.values() if t.server_name == config.name]),
                    "resources": len([r for r in self._resources.values() if r.server_name == config.name]),
                }
                for config in self._servers
            ]
        }

    @property
    def is_connected(self) -> bool:
        """Check if any MCP servers are connected."""
        return self._connected and len(self._connections) > 0

    def __enter__(self) -> "McpClient":
        self.connect_all()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.disconnect_all()
