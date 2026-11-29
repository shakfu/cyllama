"""Regression tests for agent-layer fixes from the pre-1.0.0 review."""

from unittest.mock import Mock

import pytest

from cyllama.agents import tool
from cyllama.agents.acp import ACPAgent
from cyllama.agents.contract import ContractAgent, ContractPolicy, contract_assert
from cyllama.agents.jsonrpc import JsonRpcResponse
from cyllama.agents.types import AgentEvent, EventType
from cyllama.agents.workflow import END, Workflow, agent_node


class ScriptedLLM:
    """Returns canned responses in order, as the ReAct / constrained fallback path calls it."""

    def __init__(self, outputs):
        self.outputs = list(outputs)

    def __call__(self, prompt, config=None, stream=False):
        return self.outputs.pop(0)


@tool
def check_positive(x: int) -> str:
    """Assert x > 0 with an OBSERVE override."""
    contract_assert(x > 0, "x positive", policy=ContractPolicy.OBSERVE)
    return "ok"


@tool
def check_enforced(x: int) -> str:
    """Assert x > 0 under the agent's policy."""
    contract_assert(x > 0, "x positive")
    return "ok"


class TestContractAssertPolicyOverride:
    def test_observe_override_does_not_stop_an_enforce_agent(self):
        # The override was ignored: the agent's ENFORCE context terminated the run.
        handler = Mock()
        agent = ContractAgent(
            llm=ScriptedLLM(["Thought: t\nAction: check_positive(x=-1)", "Thought: t\nAnswer: done"]),
            tools=[check_positive],
            violation_handler=handler,
        )
        result = agent.run("q")
        assert result.success and result.answer == "done"
        assert handler.call_count == 1
        assert handler.call_args.args[0].policy == ContractPolicy.OBSERVE

    def test_enforce_override_stops_an_observe_agent(self):
        @tool
        def strict(x: int) -> str:
            """Strict."""
            contract_assert(x > 0, "x positive", policy=ContractPolicy.ENFORCE)
            return "ok"

        agent = ContractAgent(
            llm=ScriptedLLM(["Thought: t\nAction: strict(x=-1)", "Thought: t\nAnswer: done"]),
            tools=[strict],
            policy=ContractPolicy.OBSERVE,
            violation_handler=Mock(),
        )
        result = agent.run("q")
        assert not result.success
        assert "x positive" in result.error


def test_contract_run_succeeds_after_recovered_tool_error():
    # An unknown-tool ERROR the inner agent recovered from made run() report failure.
    agent = ContractAgent(
        llm=ScriptedLLM(["Thought: t\nAction: nosuch(x=1)", "Thought: t\nAnswer: done"]),
        tools=[check_positive],
    )
    result = agent.run("q")
    assert result.success and result.answer == "done" and result.error is None


def test_contract_answer_postcondition_failure_still_fails():
    agent = ContractAgent(
        llm=ScriptedLLM(["Thought: t\nAnswer: done"]),
        tools=[check_positive],
        answer_postconditions=[lambda a: a == "other"],
        violation_handler=Mock(),
    )
    result = agent.run("q")
    assert not result.success


def test_constrained_inner_agent_stops_on_contract_termination():
    # ConstrainedAgent's catch-all turned the termination into "Unexpected error".
    agent = ContractAgent(
        llm=ScriptedLLM(
            [
                '{"type": "tool_call", "tool_name": "check_enforced", "tool_args": {"x": -1}}',
                '{"type": "answer", "content": "done"}',
            ]
        ),
        tools=[check_enforced],
        agent_type="constrained",
        violation_handler=Mock(),
    )
    result = agent.run("q")
    assert not result.success
    assert [e.type for e in result.steps][-2:] == [EventType.CONTRACT_VIOLATION, EventType.ERROR]
    assert "Unexpected error" not in result.error


def test_acp_allow_always_persists_in_file_store(tmp_path):
    # A file store loads a new Session; the turn's final save overwrote the cached permission.
    agent = ACPAgent(llm=Mock(), session_storage="file", session_path=str(tmp_path))
    agent._handle_initialize({"clientCapabilities": {"terminal": True}})
    asked = []

    def send_request(method, params=None, timeout=None):
        if method == "session/request_permission":
            asked.append(params)
            return JsonRpcResponse(id=1, result={"outcome": {"outcome": "selected", "optionId": "allow_always"}})
        if method == "terminal/create":
            return JsonRpcResponse(id=2, result={"terminalId": "t"})
        return JsonRpcResponse(id=3, result={"output": "ok"})

    agent._server = Mock()
    agent._server.send_request.side_effect = send_request
    sid = agent._handle_session_new({"cwd": str(tmp_path)})["sessionId"]

    class Inner:
        def stream(self, task):
            run = {t.name: t for t in agent._create_acp_tools()}["run_command"]
            yield AgentEvent(type=EventType.OBSERVATION, content=run(command="ls"))
            yield AgentEvent(type=EventType.ANSWER, content="done")

    agent._create_inner_agent = lambda session: Inner()
    for _ in range(2):
        agent._handle_session_prompt({"sessionId": sid, "prompt": [{"type": "text", "text": "go"}]})
    assert agent._session_store.load(sid).get_permission("run_command").kind == "allow_always"
    assert len(asked) == 1  # the second turn used the cached decision


def test_workflow_cycle_reruns_static_successor():
    # gen -> check (static) -> gen (routed): check was skipped on the second pass, ending the loop.
    calls = []

    def gen(s):
        calls.append("gen")
        return {"n": s.get("n", 0) + 1}

    def check(s):
        calls.append("check")
        return {"ok": s["n"] >= 3}

    flow = Workflow()
    flow.add_node("gen", gen)
    flow.add_node("check", check)
    flow.add_edge("gen", "check")
    flow.add_conditional_edge("check", lambda s: END if s["ok"] else "gen")
    flow.set_entry("gen")
    result = flow.run()
    assert result.success
    assert calls == ["gen", "check"] * 3
    assert result.state["ok"] is True


def test_streaming_agent_node_does_not_rerun_a_started_agent():
    # A stream that failed midway fell back to run(), repeating its tool calls.
    class Agent:
        runs = 0

        def stream(self, task):
            yield AgentEvent(type=EventType.ACTION, content="write()")
            raise RuntimeError("boom")

        def run(self, task):
            Agent.runs += 1
            return Mock(answer="again")

    flow = Workflow()
    flow.add_node("a", agent_node(Agent(), "a", task_param="task", forward_events=True))
    flow.set_entry("a")
    result = flow.run(task="t")
    assert not result.success and "boom" in result.error
    assert Agent.runs == 0


def test_streaming_agent_node_falls_back_when_stream_unsupported():
    class Agent:
        def stream(self, task):
            raise NotImplementedError

        def run(self, task):
            return Mock(answer="ran")

    flow = Workflow()
    flow.add_node("a", agent_node(Agent(), "a", task_param="task", forward_events=True))
    flow.set_entry("a")
    assert flow.run(task="t").state["a"] == "ran"


def test_grammar_generation_after_cancel(model_path):
    # cancel() left ctx.cancel set; generate_with_grammar never cleared it, so every later call aborted.
    from cyllama import LLM
    from cyllama.agents.constrained import ConstrainedAgent

    llm = LLM(model_path, n_gpu_layers=0, verbose=False)
    try:
        agent = ConstrainedAgent(llm=llm, tools=[])
        agent.generation_config.max_tokens = 32
        assert agent.run("Say hi").success
        llm.cancel()  # e.g. an ACP session/cancel between steps
        result = agent.run("Say hi")
        assert result.success, result.error
        # The grammar path bypassed LLM's busy lock, so two threads could decode on one context.
        assert llm._busy_lock.acquire(blocking=False)
        try:
            with pytest.raises(RuntimeError, match="another thread"):
                llm.generate_with_grammar("x", grammar='root ::= "a"')
        finally:
            llm._busy_lock.release()
        assert llm.generate_with_grammar("x", grammar='root ::= "a"') == "a"
    finally:
        llm.close()


_FAKE_MCP = r"""
import json, sys
def send(o):
    print(json.dumps(o), flush=True)
lines = iter(sys.stdin)
for line in lines:
    req = json.loads(line)
    m, i = req.get("method"), req.get("id")
    if i is None:
        continue
    if m == "initialize":
        send({"jsonrpc": "2.0", "id": i, "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}},
              "serverInfo": {"name": "fake"}, "echo": req["params"]}})
    elif m == "tools/list":
        if (req.get("params") or {}).get("cursor") is None:
            send({"jsonrpc": "2.0", "id": i, "result": {"tools": [{"name": "one"}], "nextCursor": "p2"}})
        else:
            send({"jsonrpc": "2.0", "id": i, "result": {"tools": [{"name": "two"}]}})
    elif m == "resources/list":
        send({"jsonrpc": "2.0", "id": i, "result": {"resources": []}})
    elif m == "tools/call":
        send({"jsonrpc": "2.0", "id": "srv-1", "method": "ping"})
        reply = json.loads(next(lines))  # the call is answered only once the ping is
        send({"jsonrpc": "2.0", "id": i, "result": {"content": [
            {"type": "text", "text": "pong=" + json.dumps(reply.get("result"))},
            {"type": "text", "text": "second"}]}})
"""


@pytest.fixture
def fake_mcp(tmp_path):
    import sys

    from cyllama.agents.mcp import McpServerConfig, McpTransportType

    script = tmp_path / "fake_mcp.py"
    script.write_text(_FAKE_MCP)
    return lambda: McpServerConfig(
        name="fake", transport=McpTransportType.STDIO, command=sys.executable, args=[str(script)], request_timeout=10
    )


class TestMcpClientProtocol:
    def test_paginated_tools_and_full_text_result_and_ping(self, fake_mcp):
        from cyllama.agents.mcp import McpClient

        with McpClient([fake_mcp()]) as client:
            # tools/list nextCursor was ignored, dropping every tool after page one
            assert sorted(t.name for t in client.get_tools()) == ["one", "two"]
            # the server's ping must be answered ({}) before it replies; only the first text item was returned
            assert client.call_tool("fake/one", {}) == "pong={}\nsecond"

    def test_reconnect_stops_the_old_server(self, fake_mcp):
        from cyllama.agents.mcp import McpClient

        client = McpClient([fake_mcp()])
        client.connect_all()
        first = client._connections["fake"]._process
        client._connect_server(fake_mcp())
        try:
            assert first.wait(timeout=10) is not None
            assert sorted(t.name for t in client.get_tools()) == ["one", "two"]
        finally:
            client.disconnect_all()

    def test_acp_session_new_reuses_connected_server(self, fake_mcp):
        import sys

        agent = ACPAgent(llm=Mock())
        spec = [{"name": "fake", "command": sys.executable, "args": fake_mcp().args}]
        try:
            agent._handle_session_new({"cwd": "/tmp", "mcpServers": spec})
            first = agent._mcp_client._connections["fake"]._process
            agent._handle_session_new({"cwd": "/tmp", "mcpServers": spec})
            assert agent._mcp_client._connections["fake"]._process is first
            assert len(agent._mcp_client._servers) == 1
        finally:
            agent._mcp_client.disconnect_all()
        assert first.poll() is not None
