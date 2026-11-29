"""LLM.cancel() finish_reason and ConstrainedAgent token metrics."""

from cyllama import LLM, GenerationConfig
from cyllama.agents.constrained import ConstrainedAgent
from cyllama.agents.tools import tool


def test_cancel_reports_cancelled(model_path):
    # a cancelled run reported "stop", the same as a natural end
    with LLM(model_path, verbose=False) as llm:
        seen = []

        def on_token(piece):
            seen.append(piece)
            llm.cancel()

        resp = llm("Count from 1 to 50:", config=GenerationConfig(max_tokens=64, temperature=0.0), on_token=on_token)
        assert resp.finish_reason == "cancelled"
        assert resp.stats.generated_tokens < 64
        # the next call starts clean
        resp = llm("Say hi.", config=GenerationConfig(max_tokens=4, temperature=0.0))
        assert resp.finish_reason in ("stop", "length")


@tool
def noop() -> str:
    """Do nothing."""
    return "ok"


def test_constrained_agent_counts_tokens(model_path):
    # ConstrainedAgent never set AgentMetrics.tokens_generated
    llm = LLM(model_path, config=GenerationConfig(max_tokens=64, temperature=0.0), verbose=False)
    try:
        agent = ConstrainedAgent(llm=llm, tools=[noop], max_iterations=1)
        agent.run("Reply with a final answer: hello")
        assert agent.metrics.iterations == 1
        assert agent.metrics.tokens_generated == llm._grammar_tokens_generated > 0
    finally:
        llm.close()
