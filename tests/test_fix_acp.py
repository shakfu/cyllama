"""Regression tests for ACP fixes from docs/dev/261129-review.md."""

import json
import os
import threading
from unittest.mock import Mock

import pytest

from cyllama.agents.acp import ACPAgent
from cyllama.agents.constrained import ConstrainedAgent
from cyllama.agents.jsonrpc import JsonRpcResponse
from cyllama.agents.session import Session
from cyllama.agents.tools import Tool
from cyllama.agents.types import EventType

FS_CAPS = {"fs": {"readTextFile": True, "writeTextFile": True}}


def _fs_agent(cwd):
    agent = ACPAgent(llm=Mock())
    agent._handle_initialize({"clientCapabilities": FS_CAPS})
    sent = []

    def send_request(method, params=None, timeout=None):
        sent.append(method)
        if method == "session/request_permission":
            return JsonRpcResponse(id=1, result={"outcome": {"outcome": "selected", "optionId": "allow_once"}})
        if method == "fs/read_text_file" and params["path"].endswith("new.txt"):
            from cyllama.agents.jsonrpc import JsonRpcError

            return JsonRpcResponse(id=2, error=JsonRpcError(code=-32002, message="not found"))
        return JsonRpcResponse(id=3, result={"content": "file text"})

    agent._server = Mock()
    agent._server.send_request.side_effect = send_request
    agent._session_store.save(Session(id="s1", metadata={"cwd": str(cwd)}))
    agent._current_session_id = "s1"
    return {t.name: t for t in agent._create_acp_tools()}, sent


class TestPathConfinement:
    @pytest.fixture
    def cwd(self, tmp_path):
        work = tmp_path / "work"
        work.mkdir()
        (tmp_path / "secret").write_text("s")
        os.symlink(tmp_path / "secret", work / "link")
        return work

    @pytest.mark.parametrize("path", ["../secret", "/etc/passwd", "link", "sub/../../secret"])
    def test_read_outside_cwd_refused(self, cwd, path):
        tools, sent = _fs_agent(cwd)
        result = tools["read_file"](path=path)
        assert result.startswith("Error") and "outside the session directory" in result
        assert sent == []

    @pytest.mark.parametrize("path", ["../new.txt", "/tmp/new.txt", "link"])
    def test_write_outside_cwd_refused_before_asking(self, cwd, path):
        tools, sent = _fs_agent(cwd)
        result = tools["write_file"](path=path, content="x")
        assert result.startswith("Error") and "outside" in result
        assert sent == []

    def test_edit_outside_cwd_refused(self, cwd):
        tools, sent = _fs_agent(cwd)
        result = tools["edit_file"](path="../secret", old_text="s", new_text="t")
        assert result.startswith("Error") and "outside" in result
        assert sent == []

    @pytest.mark.parametrize("path", ["a.txt", "sub/../a.txt", "ABS"])
    def test_inside_cwd_allowed(self, cwd, path):
        tools, sent = _fs_agent(cwd)
        if path == "ABS":
            path = str(cwd / "a.txt")
        assert tools["read_file"](path=path) == "file text"
        assert sent == ["fs/read_text_file"]


class TestQueuedCancel:
    def test_cancel_applies_to_queued_prompt(self):
        """A cancel for a session whose prompt waits behind another turn cancels that prompt."""
        r_in, w_in = os.pipe()
        r_out, w_out = os.pipe()
        to_agent = os.fdopen(w_in, "w", buffering=1)
        from_agent = os.fdopen(r_out, "r")
        release = threading.Event()
        started = threading.Event()
        calls = []

        def llm(prompt, *a, **k):
            calls.append(prompt)
            if len(calls) == 1:
                started.set()
                release.wait(5)
            return "Answer: done"

        agent = ACPAgent(llm=Mock(side_effect=llm))
        t = threading.Thread(
            target=agent.serve, args=(os.fdopen(r_in, "r"), os.fdopen(w_out, "w", buffering=1)), daemon=True
        )
        t.start()

        def send(msg):
            to_agent.write(json.dumps({"jsonrpc": "2.0", **msg}) + "\n")

        def wait_for(id_):
            while True:
                msg = json.loads(from_agent.readline())
                if msg.get("id") == id_:
                    return msg

        send({"id": 1, "method": "initialize", "params": {"protocolVersion": 1, "clientCapabilities": {}}})
        wait_for(1)
        sids = []
        for i in (2, 3):
            send({"id": i, "method": "session/new", "params": {"cwd": "/tmp", "mcpServers": []}})
            sids.append(wait_for(i)["result"]["sessionId"])

        prompt = [{"type": "text", "text": "hi"}]
        send({"id": 4, "method": "session/prompt", "params": {"sessionId": sids[0], "prompt": prompt}})
        assert started.wait(5)
        send({"id": 5, "method": "session/prompt", "params": {"sessionId": sids[1], "prompt": prompt}})
        send({"method": "session/cancel", "params": {"sessionId": sids[1]}})
        # the reader thread answers a bad line in order, so the cancel was handled before it
        to_agent.write("not json\n")
        while "error" not in (msg := json.loads(from_agent.readline())):
            pass
        assert msg["error"]["code"] == -32700
        release.set()
        assert wait_for(4)["result"] == {"stopReason": "end_turn"}
        assert wait_for(5)["result"] == {"stopReason": "cancelled"}
        assert len(calls) == 1  # the queued prompt never reached the model

        # a later prompt for the cancelled session is not affected
        send({"id": 6, "method": "session/prompt", "params": {"sessionId": sids[1], "prompt": prompt}})
        assert wait_for(6)["result"] == {"stopReason": "end_turn"}
        to_agent.close()
        t.join(timeout=5)

    def test_stale_cancel_does_not_cancel_next_prompt(self):
        agent = ACPAgent(llm=Mock(return_value="Answer: ok"))
        agent._session_store.save(Session(id="s1"))
        agent._handle_session_cancel({"sessionId": "s1"})  # nothing running or queued
        result = agent._handle_session_prompt({"sessionId": "s1", "prompt": [{"type": "text", "text": "q"}]})
        assert result == {"stopReason": "end_turn"}


class TestCancelAfterTool:
    def test_cancel_during_tool_stops_before_next_step(self):
        """Not a bug: the cancel is seen on the observation, before the next LLM step."""
        calls = []

        def llm(prompt, *a, **k):
            calls.append(1)
            return "Thought: t\nAction: slow({})" if len(calls) == 1 else "Answer: done"

        agent = ACPAgent(llm=Mock(side_effect=llm))

        def slow() -> str:
            agent._handle_session_cancel({"sessionId": "s1"})
            return "ok"

        agent.tools = [Tool(name="slow", description="slow", func=slow, parameters={"type": "object"})]
        agent._server = Mock()
        agent._session_store.save(Session(id="s1"))
        result = agent._handle_session_prompt({"sessionId": "s1", "prompt": [{"type": "text", "text": "go"}]})
        assert result == {"stopReason": "cancelled"}
        assert len(calls) == 1

    def test_cancel_during_tool_closes_tool_call(self):
        """The in-progress tool call gets a final failed update before the cancelled response."""
        agent = ACPAgent(llm=Mock(return_value="Thought: t\nAction: slow({})"))

        def slow() -> str:
            agent._handle_session_cancel({"sessionId": "s1"})
            return "ok"

        agent.tools = [Tool(name="slow", description="slow", func=slow, parameters={"type": "object"})]
        agent._server = Mock()
        agent._session_store.save(Session(id="s1"))
        result = agent._handle_session_prompt({"sessionId": "s1", "prompt": [{"type": "text", "text": "go"}]})
        assert result == {"stopReason": "cancelled"}
        updates = [c.args[1]["update"] for c in agent._server.send_notification.call_args_list]
        calls = [u for u in updates if u["sessionUpdate"] in ("tool_call", "tool_call_update")]
        assert [u["sessionUpdate"] for u in calls] == ["tool_call", "tool_call_update"]
        assert calls[0]["status"] == "in_progress"
        assert calls[1]["toolCallId"] == calls[0]["toolCallId"]
        assert calls[1]["status"] == "failed"


class TestConstrainedToolErrors:
    def _observation(self, func, args):
        agent = ConstrainedAgent(
            llm=Mock(),
            tools=[
                Tool(
                    name="t",
                    description="t",
                    func=func,
                    parameters={"type": "object", "properties": {"n": {"type": "integer"}}},
                )
            ],
        )
        return agent._call_tool("t", args)[0]

    def _status(self, observation):
        from cyllama.agents.types import AgentEvent

        update = ACPAgent(llm=Mock())._event_to_update(
            "s1", AgentEvent(type=EventType.OBSERVATION, content=observation)
        )
        return update.to_dict()["update"]["status"]

    def test_execution_error_marks_call_failed(self):
        def boom(n: int = 0) -> str:
            raise RuntimeError("boom")

        obs = self._observation(boom, {})
        assert obs == "Error: Tool execution failed - boom"
        assert self._status(obs) == "failed"

    def test_argument_error_marks_call_failed(self):
        obs = self._observation(lambda n=0: "ok", {"n": "not a number", "extra": 1})
        assert obs.startswith("Error: t: ")
        assert self._status(obs) == "failed"
