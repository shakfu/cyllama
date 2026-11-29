# Workflow runtime: implementation record

Build history for [`docs/agents/workflow.md`](../agents/workflow.md): file layout, phases, validation and cost. The design itself stays in that document.

## 1. File layout (as landed)

```text
src/cyllama/agents/
  workflow.py            # main module (all five phases)
                         # includes the `reducer` namespace inline
                         # rather than a separate workflow_reducers.py

tests/
  test_agents_workflow.py  # all workflow tests in a single file,
                           # organized by phase + feature (TestReducers,
                           # TestWorkflowInvariants, TestAgentProtocolCompliance,
                           # TestAgentNodeStreaming, TestWorkflowNode,
                           # TestAgentAsToolIntegration,
                           # TestReflectionLoopIntegration)

docs/
  agents/workflow.md     # the design doc
```

The originally-planned `workflow-user.md` and the planned three-file test split did not ship; the single test file stays navigable, and the patterns doc (`docs/agents/patterns.md`) covers the user-tutorial role.

## 2. Implementation phases

**All five phases have landed.** Each phase shipped as a self-contained landing with its own tests, CHANGELOG entry, and validation pass.

### Phase 1 — Layer B core (Workflow + compile + run) — **landed**

- `Workflow.__init__` with optional state schema.

- `add_node`, `add_edge`, `add_conditional_edge`, `set_entry`, `set_exit`.

- `compile()` — validation + topological levels.

- `CompiledWorkflow.run()` / `arun()` — sequential + level-parallel execution with conditional routing.

- `WorkflowResult` dataclass.

- `WorkflowDefinitionError`, `WorkflowExecutionError`, `WorkflowRoutingError`.

- `END` sentinel.

- Sync nodes (via `asyncio.to_thread`), async nodes (awaited directly).

- ~400 LoC + 25 tests.

### Phase 2 — Layer C sugar (decorators + inference) — **landed**

- `@flow.node` and `@flow.node(name=..., timeout=...)`.

- `@flow.route(after=...)`.

- `flow.add_node(fn)` non-decorator form.

- Dependency inference from parameter names.

- Derived state schema (`flow.derived_state_schema`).

- ~150 LoC + 20 tests.

### Phase 3 — Helpers, streaming, visualization — **landed**

- `agent_node()` and `tool_node()` adapters.

- `stream()` method on `Workflow` / `CompiledWorkflow`.

- New `EventType` variants (`NODE_START`, `NODE_END`, `WORKFLOW_START`, `WORKFLOW_END`).

- `to_mermaid()`, `to_dot()`, `dry_run()`.

- ~150 LoC + 15 tests.

### Phase 4 — Contracts, reducers, typed state — **landed**

- `WorkflowInvariant` + `WorkflowExecutionState`.

- `ContractPolicy` integration; `CONTRACT_VIOLATION` events emitted during workflow runs.

- Per-node `timeout=`.

- Built-in reducers (`append`, `extend`, `merge_dict`, `add`, `last`).

- Custom reducer registration.

- Generic `Workflow[StateT]` typing (PEP 484 compatible).

- ~250 LoC + 25 tests.

### Phase 5 — `AgentProtocol` compliance via `as_agent()`, sub-workflow composition — **landed**

- `Workflow.as_agent()` and `CompiledWorkflow.as_agent()` return a `_WorkflowAgentAdapter` that satisfies `AgentProtocol` (`run(task: str) -> AgentResult`, `arun(task)`, `stream(task)`, `astream(task)`, `metrics` property). Callers opt in at the protocol boundary: `agent_as_tool(flow.as_agent(), ...)`, `ReflectionLoop(worker.as_agent(), critic, ...)`, `TieredAgentTeam(workers=[AgentRole("name", flow.as_agent(), ...)])`.

- The workflow's native API stays **kwargs-only**: `flow.run(**kwargs)` returns `WorkflowResult`. No polymorphic positional overloading. This trades one extra method call at protocol boundaries for an unambiguous native API — `flow.run` always means "kwargs in, WorkflowResult out".

- `_WorkflowAgentAdapter.run(task)` projects the final workflow state to an `AgentResult` by reading `state[answer_key]` (set via `Workflow(answer_key=...)`, or implicitly to the sole exit when one is registered). The adapter accepts a per-call override: `flow.as_agent(task_param="query", answer_key="response")`.

- `WorkflowResult` exposes convenience properties (`answer` / `steps` / `iterations`) so direct callers can read the projected output without going through the adapter; same projection rules.

- Final `EventType.ANSWER` event emitted just before `WORKFLOW_END`, carrying the resolved answer string — so consumers that only watch for `ANSWER` (e.g. `ReflectionLoop.stream`) see the canonical "I'm done" event without walking metadata.

- `metrics` property on `Workflow` delegates to the cached `CompiledWorkflow`, which stores the most-recent run's `AgentMetrics` via `object.__setattr__` on the frozen dataclass. Both run paths (`Workflow.run` → `CompiledWorkflow.arun`, and direct `CompiledWorkflow.run`) update the same cache; sync `stream()` records metrics on `WORKFLOW_END`. The adapter delegates to this property.

- `NODE_START` and `NODE_END` events carry a stable `metadata["event_id"]` (uuid4) so consumers can reconstruct the nesting tree.

- `agent_node(agent, name, task_param="task", *, forward_events=True)` default flipped to stream-based dispatch: events from the inner agent stream live (not batched) into the outer event stream between `NODE_START` and `NODE_END` with `source=name` and `parent_event_id=<NODE_START event_id>`. The runtime sets a per-call `_event_sink` attribute on streaming node bodies, then drains a shared `asyncio.Queue` concurrently with the node tasks (one DONE sentinel per node) so each event yields the instant it lands. Sync bodies hand events across thread boundaries via `loop.call_soon_threadsafe`; async bodies use plain `await queue.put`. Pass `forward_events=False` for the original fast (run-based) path.

- New `workflow_node(compiled, name, *, task_param="task", project_state=False)` free function wraps another `CompiledWorkflow` (or `Workflow`, auto-compiled) as a node in an outer workflow. Inner events forwarded with `source` / `parent_event_id` rewriting (preserving any deeper nesting set by the inner workflow). Inner failures re-raise as `WorkflowExecutionError` on the outer (captured into `WorkflowResult.error`). `project_state=True` exposes the entire final sub-state under `state[name]`; default surfaces only the inner `answer_key` value (AgentResult-shape).

- Internal `_run_one` dispatch extended to detect async-`__call__` callable instances (`asyncio.iscoroutinefunction(node.fn.__call__)`) so `_SubWorkflowNodeBody` and similar stateful node bodies dispatch via the async path instead of being incorrectly run on `asyncio.to_thread`.

- ~250 LoC + 21 tests (across `TestAgentProtocolCompliance`, `TestAgentNodeStreaming`, `TestWorkflowNode`, `TestAgentAsToolIntegration`, `TestReflectionLoopIntegration`).

## 3. Documentation updates

As landed:

- `docs/agents/workflow.md` stays as the design reference.

- `docs/agents/patterns.md` §9 flipped from "not supported" to "first-class"; recipe shows a Layer-C workflow that branches on data. It also covers the user-tutorial role; `workflow-user.md` did not ship (section 1).

- `docs/agents_overview.md` gains a "Workflows" section that references the user tutorial and lists the Phase 1-5 capability matrix.

- `CHANGELOG.md` `[Unreleased]` section in both repos: one entry per phase landing (5 entries total), each in the existing prose style.

- `TODO.md` pattern-gaps "not on the roadmap" entry for Workflow/State-Machine is removed.

## 4. Validation

Each phase's landing must pass:

1. `make test` (all existing + new tests).

2. `make qa` (lint + typecheck strict).

3. Cross-cutting integration: at least one Phase-5 test exercises a workflow that contains a `ReActAgent`, hits a `ToolTimeoutError` path, and trips a `WorkflowInvariant` — verifying that all three subsystems compose correctly.

4. Documentation updates land in the same PR as the code.

5. CHANGELOG entry written in the existing dense prose style.

## 5. Cost summary (estimated vs. actual)

| Phase | Estimated LoC | Estimated Tests | Actual Tests |
|---|---|---|---|
| 1. Layer B core | 400 | 25 | 35 |
| 2. Layer C sugar | 150 | 20 | 24 |
| 3. Helpers + streaming + viz | 150 | 15 | 19 |
| 4. Contracts + reducers + typed state | 250 | 25 | 19 |
| 5. AgentProtocol + sub-workflows | 100 | 15 | 21 |
| **Total** | **~1050** | **~100** | **118** |

Final implementation: a single `workflow.py` (including the inline `reducer` namespace) and a single test file `test_agents_workflow.py`. The landed code reuses `ContractPolicy` / `ContractViolation` from `contract.py`, `AgentEvent.source` / `parent_event_id` from `types.py`, and the `AgentProtocol` structural contract — no parallel reimplementations.
