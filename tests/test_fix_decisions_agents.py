"""Regression tests for the approved agents fixes (react, workflow, async_agent)."""

from unittest.mock import patch

import pytest

from cyllama.agents.react import ReActAgent
from cyllama.agents.types import AgentEvent, AgentResult, EventType
from cyllama.agents.workflow import Workflow, WorkflowExecutionError, agent_node


def _agent():
    return ReActAgent(llm=lambda *a, **k: "", tools=[])


# --- react.py: strict JSON is decoded once --------------------------------


def test_strict_json_keeps_escaped_backslash():
    # JSON "C:\\new" is the 6-char string C:\new, not C:<newline>ew.
    _, args = _agent()._parse_action(r'edit_file({"path": "C:\\new", "text": "a\\nb"})')
    assert args == {"path": "C:\\new", "text": "a\\nb"}


def test_strict_json_newline_escape_decoded_once():
    _, args = _agent()._parse_action(r'execute({"code": "line1\nline2"})')
    assert args["code"] == "line1\nline2"


def test_single_quote_fallback_still_unescapes():
    # Not valid JSON; the single-quote fallback keeps the extra decode.
    _, args = _agent()._parse_action(r"execute({'code': 'line1\\nline2'})")
    assert args["code"] == "line1\nline2"


# --- workflow.py: a failed agent run fails the workflow --------------------


class _FailingAgent:
    def stream(self, task):
        yield AgentEvent(type=EventType.THOUGHT, content="hmm")
        yield AgentEvent(type=EventType.ERROR, content="max iterations reached")

    def run(self, task):
        return AgentResult(answer="", steps=[], iterations=1, success=False, error="max iterations reached")


@pytest.mark.parametrize("forward_events", [False, True])
def test_agent_node_failed_run_fails_workflow(forward_events):
    flow = Workflow()
    flow.add_node("a", agent_node(_FailingAgent(), "a", forward_events=forward_events))
    flow.set_entry("a")
    result = flow.run(task="t")
    assert not result.success
    assert "max iterations reached" in result.error
    assert "a" not in result.state


def test_agent_node_run_path_raises_execution_error():
    node = agent_node(_FailingAgent(), "a", forward_events=False)
    with pytest.raises(WorkflowExecutionError, match="max iterations reached"):
        node({"task": "t"})


def test_streaming_agent_node_answer_after_error_succeeds():
    # A recovered tool error followed by an ANSWER is success, as in ReActAgent.run().
    class Agent:
        def stream(self, task):
            yield AgentEvent(type=EventType.ERROR, content="tool failed")
            yield AgentEvent(type=EventType.ANSWER, content="ok")

    flow = Workflow()
    flow.add_node("a", agent_node(Agent(), "a"))
    flow.set_entry("a")
    result = flow.run(task="t")
    assert result.success and result.state["a"] == "ok"


def test_streaming_agent_node_fallback_run_failure_raises():
    class Agent:
        def stream(self, task):
            raise NotImplementedError

        def run(self, task):
            return AgentResult(answer="", steps=[], iterations=0, success=False, error="no model")

    flow = Workflow()
    flow.add_node("a", agent_node(Agent(), "a"))
    flow.set_entry("a")
    result = flow.run(task="t")
    assert not result.success and "no model" in result.error


# --- async_agent.py: loop limits default to ReActAgent's -------------------


def test_async_react_agent_uses_react_loop_defaults():
    from cyllama.agents.async_agent import AsyncReActAgent

    with patch("cyllama.agents.async_agent.LLM"):
        inner = AsyncReActAgent("m.gguf")._agent
    assert (inner.max_consecutive_same_action, inner.max_consecutive_same_tool) == (2, 4)


def test_async_react_agent_passes_explicit_loop_limits():
    from cyllama.agents.async_agent import AsyncReActAgent

    with patch("cyllama.agents.async_agent.LLM"):
        inner = AsyncReActAgent("m.gguf", max_consecutive_same_action=7, max_consecutive_same_tool=9)._agent
    assert (inner.max_consecutive_same_action, inner.max_consecutive_same_tool) == (7, 9)
