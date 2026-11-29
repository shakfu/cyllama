"""Regression tests for agent fixes from docs/dev/261129-review.md."""

import pytest

from cyllama.agents.composition import verdict_accepts
from cyllama.agents.react import ReActAgent
from cyllama.agents.tools import tool
from cyllama.agents.workflow import END, Workflow
from cyllama.api import GenerationStats, Response


class _SeqLLM:
    def __init__(self, responses):
        self.responses = list(responses)

    def __call__(self, prompt, config=None, stream=False, on_token=None):
        return self.responses.pop(0)


def _resp(text, n):
    return Response(
        text=text, stats=GenerationStats(prompt_tokens=1, generated_tokens=n, total_time=0.0, tokens_per_second=0.0)
    )


# -- ReActAgent._extract_action ---------------------------------------------


def test_extract_action_multiline_json_call():
    agent = ReActAgent(llm=_SeqLLM([]), tools=[])
    text = 'Thought: search\nAction: search({\n  "query": "a (b) }",\n  "k": 3\n})\nmore text'
    assert agent._extract_action(text) == 'search({\n  "query": "a (b) }",\n  "k": 3\n})'


def test_extract_action_multiline_call_parses():
    agent = ReActAgent(llm=_SeqLLM([]), tools=[])
    action = agent._extract_action('Action: search({\n  "query": "x"\n})')
    assert agent._parse_action(action) == ("search", {"query": "x"})


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Action: search(query='x')", "search(query='x')"),
        ("Action: Action: my_tool()", "my_tool()"),
        ("Action: None", "None"),
        ("Action: broken(\nno close", "broken("),  # unclosed: the line, as before
    ],
)
def test_extract_action_single_line_unchanged(text, expected):
    agent = ReActAgent(llm=_SeqLLM([]), tools=[])
    assert agent._extract_action(text) == expected


# -- AgentMetrics.tokens_generated -------------------------------------------


def test_react_metrics_tokens_generated():
    @tool
    def echo(x: str) -> str:
        """Echo."""
        return x

    llm = _SeqLLM([_resp("Thought: t\nAction: echo(x='a')", 7), _resp("Answer: a", 5)])
    agent = ReActAgent(llm=llm, tools=[echo])
    result = agent.run("q")
    assert result.success
    assert result.metrics.tokens_generated == 12


def test_react_metrics_tokens_plain_string_llm():
    agent = ReActAgent(llm=_SeqLLM(["Answer: a"]), tools=[])
    assert agent.run("q").metrics.tokens_generated == 0


# -- verdict_accepts negations -----------------------------------------------


@pytest.mark.parametrize(
    "answer",
    [
        "I doesn't ACCEPT this",
        "I didn't ACCEPT it",
        "We shouldn't ACCEPT it",
        "I am unable to ACCEPT",
        "I don’t ACCEPT this",
        "I can‘t ACCEPT this",
        "These aren't ACCEPTED",
        "It wasn't ACCEPTED",
        "I couldn't ACCEPT",
        "We haven't ACCEPTED",
    ],
)
def test_verdict_negations_rejected(answer):
    assert not verdict_accepts(answer)


def test_verdict_plain_accept_still_accepts():
    assert verdict_accepts("Looks good. ACCEPT")


# -- Workflow dry_run / to_mermaid -------------------------------------------


def _edge_map_flow():
    flow = Workflow()
    flow.add_node("router", lambda s: {})
    flow.add_node("alpha", lambda s: {})
    flow.add_node("beta", lambda s: {})
    flow.add_node("done", lambda s: {})
    flow.add_edge("alpha", "done")
    flow.add_conditional_edge("router", lambda s: "alpha", {"a": "alpha", "b": "beta"})
    flow.set_entry("router")
    return flow


def test_dry_run_conditional_targets_not_roots():
    plan = _edge_map_flow().dry_run()
    assert plan.levels == (("router",), ("alpha", "beta"), ("done",))


def _route_flow():
    flow = Workflow()

    @flow.node
    def search(q: str):
        return [q]

    @flow.node
    def summarize():
        return "s"

    @flow.node
    def fallback():
        return "f"

    @flow.route(after="search")
    def pick(search: list):
        return "summarize" if search else "fallback"

    flow.set_entry("search")
    return flow


def test_dry_run_route_without_edge_map():
    plan = _route_flow().dry_run()
    assert plan.conditional_nodes == frozenset({"summarize", "fallback"})
    assert plan.levels == (("search",), ("fallback", "summarize"))


def test_mermaid_route_without_edge_map_has_targets():
    m = _route_flow().to_mermaid()
    assert "???" not in m
    assert 'search -.->|"(dynamic)"| summarize' in m
    assert 'search -.->|"(dynamic)"| fallback' in m


def test_mermaid_route_without_candidates_is_valid():
    flow = Workflow()
    flow.add_node("a", lambda s: {})
    flow.add_node("b", lambda s: {})
    flow.add_edge("a", "b")
    flow.add_conditional_edge("b", lambda s: END)
    flow.set_entry("a")
    m = flow.to_mermaid()
    assert "???" not in m
    assert 'b -.->|"(dynamic)"| b_route{{"?"}}' in m


def test_dry_run_loop_back_excluded():
    flow = Workflow()
    flow.add_node("gen", lambda s: {})
    flow.add_node("check", lambda s: {})
    flow.add_edge("gen", "check")
    flow.add_conditional_edge("check", lambda s: END, {"retry": "gen", "ok": END})
    flow.set_entry("gen")
    assert flow.dry_run().levels == (("gen",), ("check",))


def test_timed_out_node_blocks_next_run_until_finished():
    import asyncio
    import threading

    release = threading.Event()

    def slow(s):
        release.wait(10)
        return {"done": True}

    flow = Workflow()
    flow.add_node("slow", slow, timeout=0.05)
    flow.set_entry("slow")
    compiled = flow.compile()
    try:
        first = compiled.run()
        assert not first.success
        assert "timeout" in first.error
        with pytest.raises(RuntimeError, match="'slow'"):
            compiled.run()
        with pytest.raises(RuntimeError, match="'slow'"):
            asyncio.run(compiled.arun())
        with pytest.raises(RuntimeError, match="'slow'"):
            list(compiled.stream())
        with pytest.raises(RuntimeError, match="'slow'"):
            flow.run()
    finally:
        release.set()
    for t in list(compiled._abandoned):
        t.join(5)
    assert compiled.run().success
