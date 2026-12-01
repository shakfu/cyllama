# DAG-based agent workflow orchestration

**Implementation specification for `src/cyllama/agents/workflow.py`.** This document records the design as built.

## 1. Thesis

The framework ships **two layered APIs** for the same underlying runtime:

- **Layer B (explicit StateGraph):** a LangGraph-style typed state-graph: explicit nodes, explicit edges, explicit state schema. This is the **canonical runtime model**. Every workflow ultimately compiles to this.

- **Layer C (decorated functions):** a higher-level decorator API that desugars to Layer B. Parameter names bind from state; function return values update state; dependencies between nodes are inferred from matching parameter names. Concise for the common case.

The two layers are interoperable. A single workflow can mix decorator nodes (Layer C) with explicit `add_node` / `add_edge` calls (Layer B) on the same `Workflow` object. The decorator is sugar; the underlying graph is one shape.

## 2. Goals

1. Express any directed acyclic agent workflow with typed state, parallel execution of independent nodes, and conditional routing.

2. Provide a single canonical runtime model (Layer B) so every workflow has the same execution semantics regardless of authoring style.

3. Provide a concise decorator API (Layer C) for the common case where node dependencies are obvious from data flow.

4. Integrate with the existing agent primitives (`AgentProtocol`, `Tool`, `ContractPolicy`, `AgentEvent`, `SemanticMemory`) without re-implementing them.

5. Zero new runtime dependencies. Pure stdlib only (asyncio, typing, dataclasses, contextvars).

6. Synchronous-default API; async variant available; matches the `ReActAgent` / `AsyncReActAgent` pattern.

7. Single-process. Cross-process sub-agents are already handled by `mcp_agent_tool`.

## 3. Three shapes weighed

For completeness, the three design shapes considered:

### Shape A — Prefect-style implicit DAG from data flow

User writes a workflow function; the runtime traces data dependencies between decorated tasks. The DAG is inferred from `task_b(task_a())` patterns in plain Python.

```python
@workflow_task
def search(query): ...

@workflow_task
def summarize(docs): ...

@workflow
def research_flow(query):
    return summarize(search(query))
```

Inference is fragile: conditionals, loops, and assignments in the workflow function need special handling. Hard to introspect the graph before running, hard to visualize, hard to checkpoint (state is implicit in the Python stack). Rejected for cyllama.

### Shape B — Explicit StateGraph

User defines a state schema, declares nodes that receive and update state, declares edges (static or conditional). Compile then run.

```python
class State(TypedDict):
    query: str
    docs: list[str]
    answer: str

flow = Workflow(State)
flow.add_node("search", search_fn)
flow.add_node("summarize", summarize_fn)
flow.add_edge("search", "summarize")
flow.set_entry("search")
flow.set_exit("summarize")

compiled = flow.compile()
result = compiled.run({"query": "..."})
```

Verbose but explicit. Graph is a first-class object. Easy to introspect, visualize, validate, checkpoint. Conditional edges are natural. The canonical model.

### Shape C — Decorated functions over a Workflow

Nodes are decorated functions whose parameters bind from state by name. Dependencies between nodes come from parameter names that match other nodes' names.

```python
flow = Workflow()

@flow.node
def search(query: str) -> list[str]:
    return rag.search(query)

@flow.node
def summarize(search: list[str]) -> str:
    return llm(...).text

result = flow.run(query="...")
```

Concise. Type-checkable: parameters and returns are real types. Dependencies visible from a casual read.

### Choice: B is the runtime, C is sugar

The doc commits to **building both, with C compiling to B**. Every `@flow.node` decorator emits the same `Workflow.add_node` + `Workflow.add_edge` calls a user could write by hand. Every workflow authored in pure Layer B works without the decorator. Mixed authoring on the same `Workflow` object is supported.

The reason for the layering:

- **B alone** is verbose for the 80% case (single-state-key per node, parameter-name = upstream-node-name).

- **C alone** can't express the 20% case (custom state schemas with multiple keys per node, reducer-based merging, hand-written routers with complex edge maps).

- **B + C** lets users start in C and drop to B when the shape doesn't fit. The runtime is one model regardless.

## 4. State model

State is a `TypedDict` (or plain `dict`) threaded through every node. Each node receives the current state and returns a **partial update** that gets shallow-merged into the running state.

### 4.1 Explicit state schema (Layer B)

```python
from typing import TypedDict

class ResearchState(TypedDict):
    query: str
    docs: list[str]
    summary: str
    error: str | None

flow = Workflow(ResearchState)
```

The state class is the workflow's I/O contract:

- Initial state passed to `run()` should satisfy the schema. The runtime does not check it; mypy can.

- Each node returns a `dict` containing a subset of state keys.

- Final state matches the schema.

When no schema is supplied (`Workflow()` without an argument), state is a plain `dict[str, Any]` with no validation.

### 4.2 Implicit state schema (Layer C)

When using only the decorator API, the state schema is **derived**: each node's name becomes a state key whose value type is the node's return type. So:

```python
@flow.node
def search(query: str) -> list[str]: ...
```

derives:

```python
{"search": list[str], "query": typing.Any}
```

`query` is in the schema because some node consumes it; `search` is in the schema because the node named `search` produces it. Only node outputs take their annotated type; consumed inputs are typed `Any`. The derived schema is available on `flow.derived_state_schema` after compilation.

### 4.3 Reducer semantics

By default, each state key has **one writer** — a node returning a key already written by another node fails the run with `WorkflowExecutionError`. This is the safest default and what the decorator API enforces.

For multi-writer keys (e.g., a `messages` list aggregated across nodes), declare a reducer on the state field:

```python
from cyllama.agents.workflow import Workflow, reducer

class State(TypedDict):
    messages: list[str]

flow = Workflow(State, reducers={"messages": reducer.append})
```

Built-in reducers (in `cyllama.agents.workflow.reducer`):

- `reducer.append` — append to list

- `reducer.extend` — extend list with another list

- `reducer.merge_dict` — dict.update style

- `reducer.add` — numeric accumulation

- `reducer.last` — last-writer-wins (explicit override of the default conflict error)

Custom reducers: any `Callable[[Existing, Update], Merged]`.

## 5. Layer B specification

Full canonical API. Everything else compiles to this.

### 5.1 `Workflow[StateT]` class

```python
class Workflow(Generic[StateT]):
    def __init__(
        self,
        state_schema: type[StateT] | None = None,
        *,
        max_steps: int = 100,
        reducers: dict[str, Reducer] | None = None,
        invariants: list[WorkflowInvariant] | None = None,
        policy: ContractPolicy = ContractPolicy.ENFORCE,
        task_param: str = "task",
        answer_key: str | None = None,
    ) -> None: ...

    # Static graph building
    def add_node(
        self,
        name_or_fn: str | Callable[..., Any],
        fn: Callable[[StateT], dict] | None = None,
        *,
        name: str | None = None,
        timeout: float | None = None,
    ) -> None: ...

    def add_edge(self, from_node: str, to_node: str) -> None: ...

    def add_conditional_edge(
        self,
        from_node: str,
        router: Callable[[StateT], str],
        edge_map: dict[str, str] | None = None,
    ) -> None: ...

    def set_entry(self, name: str) -> None: ...
    def set_exit(self, name: str) -> None: ...  # call once per exit for multi-exit

    # Decorator API (Layer C; section 6)
    def node(self, fn: Callable | None = None, *, name: str | None = None,
             timeout: float | None = None) -> Callable: ...
    def route(self, after: str) -> Callable: ...

    # Inspection
    @property
    def nodes(self) -> dict[str, Node]: ...
    @property
    def static_edges(self) -> dict[str, list[str]]: ...
    @property
    def conditional_edges(self) -> dict[str, ConditionalEdge]: ...
    @property
    def derived_state_schema(self) -> dict[str, Any]: ...

    # Compile + run
    def compile(self) -> "CompiledWorkflow[StateT]": ...
    def run(self, **initial_state) -> "WorkflowResult[StateT]": ...
    def arun(self, **initial_state) -> Awaitable["WorkflowResult[StateT]"]: ...
    def stream(self, **initial_state) -> Iterator[AgentEvent]: ...

    # Visualization
    def to_mermaid(self) -> str: ...
    def to_dot(self) -> str: ...
    def dry_run(self) -> "DryRunPlan": ...
```

`run()` is a thin sync wrapper over `arun()` (uses `asyncio.run`). Calling `run()` or `stream()` on an uncompiled workflow lazily compiles first; the compile step is idempotent.

### 5.2 Node functions (Layer B)

A Layer-B node has the signature:

```python
def node(state: StateT) -> dict: ...
```

It returns a `dict` whose keys are state keys to update. Returning `{}` is valid (no state change). The runtime does not check keys against the schema.

`async def` nodes are supported and awaited; sync nodes run on `asyncio.to_thread` so the event loop isn't blocked.

### 5.3 Edges and routing

Two edge kinds:

**Static edge.** `add_edge("a", "b")` declares "`b` runs after `a`". A node may have multiple incoming static edges (all must complete before it runs) and multiple outgoing static edges (all run after it completes).

**Conditional edge.** `add_conditional_edge(from_node, router, edge_map)` declares "after `from_node` runs, call `router(state)`, take its return value, look up the target node in `edge_map`".

```python
def route(state: State) -> str:
    return "summarize" if state["docs"] else "fallback"

flow.add_conditional_edge("search", route, {
    "summarize": "summarize",
    "fallback": "fallback",
})
```

The `edge_map` argument is optional. If omitted, the router's return value is used directly as the next node's name. Routers may return the sentinel `END` (importable from `cyllama.agents.workflow`) to terminate this branch without going to another node.

A node may have *either* static outgoing edges *or* conditional outgoing edges, not both — keeps the routing model deterministic. Mixing them at compile time raises `WorkflowDefinitionError`.

### 5.4 Entry and exit

`set_entry(name)` declares the workflow's start node. Exactly one entry is required.

`set_exit(name)` declares an exit node. Multiple calls register multiple exits — the workflow terminates whenever any exit node completes (useful for branching workflows where each branch ends at its own exit).

If `set_exit` is never called, all sink nodes (nodes with no outgoing edges) are exits.

### 5.5 Compile

`Workflow.compile()` runs validation and returns a `CompiledWorkflow`:

- All referenced node names exist (in `add_edge`, `add_conditional_edge`, `set_entry`, `set_exit`, and in `edge_map` values).

- Entry node is set.

- Graph (over static edges) is acyclic — topological sort succeeds. Conditional edges *can* create cycles (a router could route back to an earlier node), but the cycle bound is the workflow's configurable `max_steps` (default 100); see §7.5.

Compilation is the only failure mode for definition errors — runtime errors are different (§9).

### 5.6 Run, stream, arun

The workflow's native API is **kwargs-only**:

```python
# Canonical: kwargs map to state.
result = flow.run(query="Treaty of Westphalia")
# WorkflowResult(state=..., events=..., success=True, error=None,
#                metrics=AgentMetrics(...))

# CompiledWorkflow takes a single optional positional dict:
result = compiled.run({"query": "Treaty of Westphalia"})
```

`Workflow.run(**kwargs)` → `WorkflowResult`. Same kwargs-only shape for `arun` (async), `stream` (sync iterator over `AgentEvent`), and `astream` (async iterator). `CompiledWorkflow` takes the dict positionally because compiled callers usually have the state pre-built.

`stream(...)` yields `AgentEvent`s as the workflow executes (§8). The stream emits `EventType.ANSWER` just before `EventType.WORKFLOW_END`, carrying the resolved answer string (the value at `state[answer_key]`, or the last-run node's state entry when `answer_key` is unset). `WORKFLOW_END` carries the full state under `metadata["state"]`.

The `metrics` property on `Workflow` delegates to the cached `CompiledWorkflow`, which stashes the most-recent run's `AgentMetrics` on the (frozen) instance via `object.__setattr__`. Both run paths (`Workflow.run` → `CompiledWorkflow.arun`, or direct `CompiledWorkflow.run`) update the same cache; the sync `stream()` path records metrics on `WORKFLOW_END`.

The `answer_key` (set via the `Workflow(answer_key=...)` constructor kwarg, or implicitly to the sole exit when one is registered) controls what `WorkflowResult.answer` returns and what content lands on the final `ANSWER` event.

#### AgentProtocol compliance via `as_agent()`

A workflow's native shape is "typed state in, typed state out"; the `AgentProtocol` shape (`run(task: str) -> AgentResult`) is a lossy projection of that. Rather than overloading `run` to mean both things, `Workflow` and `CompiledWorkflow` expose `as_agent()` returning a small adapter that satisfies `AgentProtocol`:

```python
flow = Workflow()
# ... build flow ...
flow.set_exit("answer")

agent = flow.as_agent()                 # AgentProtocol-conformant
result = agent.run("hello world")       # binds to state[task_param]
                                        #  -> AgentResult

# Integration points opt in explicitly:
tool = agent_as_tool(flow.as_agent(), name="research", description="...")
loop = ReflectionLoop(flow.as_agent(), critic, max_attempts=3)  # critic: any AgentProtocol
team = TieredAgentTeam(
    supervisor=supervisor,
    workers=[AgentRole("researcher", flow.as_agent(), "..."), ...],
)
```

The adapter:

- `run(task: str) -> AgentResult` — binds `task` to `state[task_param]` (default `"task"`; configured via `Workflow(task_param=...)` or `flow.as_agent(task_param=...)`), runs the workflow, projects the final state to an `AgentResult`.

- `arun(task)` — async variant.

- `stream(task)` / `astream(task)` — yield the workflow's `AgentEvent`s.

- `metrics` — delegates to the underlying compiled workflow.

`isinstance(flow.as_agent(), AgentProtocol)` returns `True`; `isinstance(flow, AgentProtocol)` is structurally true (workflows have `run`/`stream`/`metrics` members) but the workflow's `run(**kwargs)` shape is *not* protocol-compatible. The adapter exists precisely so the protocol projection is explicit at the call site.

## 6. Layer C specification

The decorator API is sugar over Layer B. Every Layer-C operation desugars to specific Layer-B calls.

### 6.1 `@flow.node`

```python
@flow.node
def search(query: str) -> list[str]:
    return rag.search(query)
```

**Desugars to:**

```python
def _search_layer_b(state: dict) -> dict:
    coerced = coerce_args_from_state(state, search)  # see §6.4
    result = search(**coerced)
    return {"search": result}

flow.add_node("search", _search_layer_b)
for upstream in inferred_dependencies(search):  # see §6.3
    flow.add_edge(upstream, "search")
```

The function's `__name__` becomes the node name. Override:

```python
@flow.node(name="fast_search")
def search(query: str) -> list[str]: ...
```

The return type annotation becomes the state field type (when a state schema is being derived; §4.2).

### 6.2 `@flow.node(timeout=...)`

```python
@flow.node(timeout=10.0)
def slow_fetch(url: str) -> str: ...
```

Forwards to `Workflow.add_node(..., timeout=10.0)`. Enforced with `asyncio.wait_for`; on timeout the node raises `WorkflowExecutionError`, which the workflow converts to an error event and skips downstream nodes.

A timed-out sync node keeps running on its daemon thread. Until it finishes, any new run of the same compiled workflow raises `RuntimeError` naming the node.

### 6.3 Dependency inference

For each parameter of a decorated node:

1. If the parameter name matches a registered node name (resolved at compile time): add a static edge from that node to this one.

2. Otherwise: the parameter is a workflow input — it must be supplied via `run(**initial_state)`.

A parameter that is **neither** a registered node nor in `initial_state` fails the run with `WorkflowExecutionError` ("missing required workflow inputs").

Decoration order does not matter: names resolve at compile time. When a parameter name matches both a node and an `initial_state` key, the node wins: `search(query)` depends on node `query` and receives its return value, not `initial_state["query"]`.

### 6.4 `@flow.route(after=...)`

```python
@flow.route(after="search")
def route_after_search(search: list[str]) -> str:
    return "summarize" if search else "fallback"
```

**Desugars to:**

```python
def _route_layer_b(state: dict) -> str:
    return route_after_search(search=state["search"])

flow.add_conditional_edge("search", _route_layer_b, edge_map=None)
```

The router function's parameter binding follows the same rules as node parameter binding (§6.3): each parameter pulls from state by name.

The router's return value is treated as the target node name directly (equivalent to `edge_map=None`). To use an explicit edge map, drop to Layer B and call `add_conditional_edge` directly.

A routed target must not take the routed-from node as a Layer-C parameter. That parameter adds a static edge, and section 5.3 forbids mixing static and conditional edges. Register such a target as a Layer-B node that reads `state["search"]` (see section 12.3).

### 6.5 `flow.add_node(fn, name=None)` (non-decorator form)

For reusable node functions or programmatic registration:

```python
def search(query: str) -> list[str]: ...

flow.add_node(search)  # name="search", inferred from __name__
flow.add_node(search, name="primary_search")  # explicit name
```

Same desugaring as `@flow.node`.

### 6.6 Mixing layers

Layer B and Layer C calls coexist on the same `Workflow`:

```python
flow = Workflow(State)

@flow.node  # Layer C
def search(query: str) -> list[str]: ...

# Layer B: a node with custom multi-key state output
def merge(state: State) -> dict:
    return {"summary": "...", "metadata": {"sources": len(state["search"])}}

flow.add_node("merge", merge)
flow.add_edge("search", "merge")
flow.set_entry("search")
flow.set_exit("merge")
```

When the decorator can't express the node (multi-key writes, custom state binding, edge maps with non-trivial fanout), drop to Layer B for that specific node.

## 7. Execution model

The runtime that both layers compile to. Sections 7.1-7.5 are the contract every workflow obeys.

### 7.1 Compile

`Workflow.compile()` produces a `CompiledWorkflow` whose internals are:

```python
@dataclass(frozen=True)
class CompiledWorkflow(Generic[StateT]):
    nodes: dict[str, _CompiledNode]
    static_edges: dict[str, list[str]]      # from_node -> [to_node, ...]
    conditional_edges: dict[str, _ConditionalEdge]
    entry: str
    exits: frozenset[str]
    state_schema: type[StateT] | None
    reducers: dict[str, Reducer]
    max_steps: int
    levels: list[list[str]]   # topological levels for static-edge nodes
```

`_CompiledNode` wraps the user function with type-coercion (via `coerce_args`) and timeout enforcement.

`levels` is computed once at compile time via Kahn's algorithm over static edges only. Conditional edges are not in the level structure; they're resolved at runtime.

### 7.2 Run

Execution starts at `entry` and proceeds via a hybrid level-scheduled

- conditional-routed loop:

```python
state = initial_state
active = {entry}
visited = set()
steps = 0

while active:
    if steps >= max_steps:
        raise WorkflowExecutionError("max_steps exceeded")
    steps += 1

    # Group active nodes by their topological level.
    # Nodes at the same level run concurrently.
    batches = group_by_level(active)
    for batch in batches:
        results = await asyncio.gather(*[run_node(n, state) for n in batch])
        state = merge_all(state, results, reducers)
        visited.update(batch)

    # Compute next active set.
    next_active = set()
    for node in batch:
        # Static successors
        for succ in static_edges.get(node, []):
            if all_predecessors_visited(succ, visited):
                next_active.add(succ)
        # Conditional successor
        if node in conditional_edges:
            target = conditional_edges[node].router(state)
            target = conditional_edges[node].edge_map.get(target, target)
            if target == END or target in exits:
                continue
            next_active.add(target)

    active = next_active

# Workflow terminates when active is empty or we hit an exit.
```

In practice the implementation is more careful about fan-in synchronization (a node with multiple predecessors waits for all of them), but the shape above captures it.

A router that routes back to an earlier node re-runs that node and every node downstream of it, static successors included.

### 7.3 Node execution

A single node's execution:

1. Bind args from state (Layer C: by parameter name; Layer B: pass the whole state).

2. Apply `coerce_args` to bind values to declared types (Annotated constraints enforced).

3. If `async def`, await directly; else, run on `asyncio.to_thread`.

4. If a timeout is set, race against an `asyncio.wait_for` with the declared budget; on timeout raise `WorkflowExecutionError`.

5. Emit `EventType.NODE_START` at start (with `metadata={"node": name, "inputs": ...}`) and `EventType.NODE_END` at end (with `metadata={"node": name, "update": ...}`).

6. Capture the return dict and hand back for state merging.

### 7.4 State merging

After a level completes, all node return dicts are merged into the running state:

- For each (key, value) pair in each return dict:

  - If `key` has a registered reducer, call `reducer(state[key], value)` and update state.

  - Else: state[key] = value. A second writer of the same key without a reducer raises `WorkflowExecutionError`.

State merges across levels are sequential. State merges within a level are deterministic (alphabetical by node name).

### 7.5 Termination

Workflow terminates when:

1. The active set is empty (all reachable nodes have run).

2. An active node is in the `exits` set (it runs to completion, then the workflow terminates).

3. A conditional router returns `END` (the path terminates; workflow continues if other paths are still active; if no paths remain, terminate).

4. A node raises (workflow terminates with `success=False`, downstream nodes skipped, error captured on `WorkflowResult`).

5. `max_steps` reached (default 100, configurable via `Workflow(max_steps=...)`). Raises `WorkflowExecutionError`. The cap exists to bound conditional-edge cycles.

## 8. Event model

Every workflow execution emits a stream of `AgentEvent`s. New event type added to `EventType`:

```python
class EventType(Enum):
    ...
    NODE_START = "node_start"
    NODE_END = "node_end"
    WORKFLOW_START = "workflow_start"
    WORKFLOW_END = "workflow_end"
```

(The existing `ACTION` / `OBSERVATION` semantics are tool-centric; workflows are level above that, so dedicated event types are clearer than overloading.)

For each workflow run, the event sequence is:

```text
WORKFLOW_START               metadata={"entry": "...", "initial_state": ...}
  NODE_START (entry)         metadata={"node": "...", "inputs": ...}
  ... (sub-agent events, if the node wraps an agent, with source + parent_event_id)
  NODE_END (entry)           metadata={"node": "...", "update": ...}
  NODE_START (next level)
  ...
WORKFLOW_END                 metadata={"state": ..., "success": bool}
```

`source` on workflow-level events is `None` (they're emitted by the workflow itself). Sub-agent events forwarded into a workflow run carry their `source` (set by `agent_as_tool` or by the node wrapping the agent) and a `parent_event_id` linking to the enclosing `NODE_START` event.

Workflows nested inside workflows (sub-workflow as a node) preserve the hierarchy: inner `NODE_START` events carry `parent_event_id` linking to the outer `NODE_START`, and `source` carries the outer node's name.

## 9. Error handling

Three categories:

### 9.1 Compile-time errors (`WorkflowDefinitionError`)

Raised by `Workflow.compile()`:

- Unknown node name referenced in an edge / router / entry / exit.

- No entry node set.

- Cycle in static-edge graph.

- `edge_map` value that is neither a registered node nor `END`.

- A node has both static outgoing and conditional outgoing edges (mixed routing; ambiguous).

### 9.2 Runtime errors (captured on `WorkflowResult`)

Raised inside a node and caught by the runtime:

- Any exception from a node body.

- `WorkflowExecutionError` from a timed-out node.

- `ToolArgumentError` from `coerce_args` boundary validation.

- Conditional router returns a node name not in `edge_map` (and `edge_map` is non-None) — `WorkflowRoutingError`.

- `max_steps` exceeded — `WorkflowExecutionError`.

- Multiple writers for the same state key without a reducer: `WorkflowExecutionError`.

The workflow terminates, emits `EventType.ERROR` with the exception, and returns `WorkflowResult(success=False, error=<formatted>, ...)`. Downstream nodes are skipped.

### 9.3 Invariant violations (`ContractPolicy`)

Workflow-level invariants (§10) emit `EventType.CONTRACT_VIOLATION` events. Under `ContractPolicy.ENFORCE` the workflow terminates; under `OBSERVE` it continues.

## 10. Contracts integration

`Workflow(invariants=[...])` accepts the same `WorkflowInvariant` shape used by `ContractAgent.iteration_invariants` — but operating over workflow state instead of `IterationState`:

```python
from cyllama.agents.workflow import Workflow, WorkflowInvariant
from cyllama.agents import ContractPolicy

flow = Workflow(
    State,
    invariants=[
        WorkflowInvariant(
            predicate=lambda s: s.elapsed_ms < 60_000,
            message="workflow time < 60s",
        ),
        WorkflowInvariant(
            predicate=lambda s: s.node_count < 50,
            message="no more than 50 nodes executed",
        ),
        WorkflowInvariant(
            predicate=lambda s: s.estimated_cost_usd < 1.00,
            message="cost cap",
        ),
    ],
    policy=ContractPolicy.ENFORCE,
)
```

The `WorkflowInvariant` predicate receives a `WorkflowExecutionState` view of the running state augmented with framework-tracked counters:

```python
@dataclass
class WorkflowExecutionState:
    state: dict           # the user-facing state
    elapsed_ms: float
    node_count: int       # nodes completed so far
    error_count: int
    estimated_cost_usd: float  # sum of per-node costs if tracked
    nodes_run: list[str]  # in execution order
```

Invariants fire after each node completes. Violations follow `ContractPolicy` semantics, reusing the same `_handle_violation` logic as `ContractAgent`.

## 11. Public API surface

Complete list of names exported from `cyllama.agents.workflow`. They are not re-exported from `cyllama.agents`; import them from `cyllama.agents.workflow`.

### Classes

| Name | Description |
|---|---|
| `Workflow[StateT]` | Main entry point. Both Layer B and Layer C APIs. |
| `CompiledWorkflow[StateT]` | Result of `Workflow.compile()`. Immutable, runnable. |
| `WorkflowResult[StateT]` | Result of `compiled.run()`. Has `state`, `events`, `success`, `error`, `metrics`. |
| `WorkflowExecutionState` | State view passed to invariants and routers (when they declare it). |
| `WorkflowInvariant` | Same shape as iteration invariants in ContractAgent. |
| `DryRunPlan` | Result of `Workflow.dry_run()`. Shows execution order without running. `conditional_nodes` lists nodes reached only through a router; for a router without `edge_map`, these are the non-entry nodes with no static predecessor. |

### Exceptions

| Name | When raised |
|---|---|
| `WorkflowDefinitionError` | Compile-time validation failure. |
| `WorkflowExecutionError` | Runtime structural failure (max_steps, etc.). |
| `WorkflowRoutingError` | Router returned an unmapped name. |

### Sentinels and modules

| Name | Purpose |
|---|---|
| `END` | Sentinel router return value; terminates the branch. |
| `cyllama.agents.workflow.reducer` | Built-in reducers: `append`, `extend`, `merge_dict`, `add`, `last`. |

### Free functions

| Name | Purpose |
|---|---|
| `agent_node(agent, name, task_param="task", *, forward_events=True)` | Build a Layer-B node from an `AgentProtocol`. With `forward_events=True` (default), inner agent events stream live into the outer workflow event stream with `source` + `parent_event_id` set. A failed agent run (`success=False`, or a final `ERROR` event) raises `WorkflowExecutionError`. |
| `tool_node(tool, name)` | Build a Layer-B node from a `Tool`. |
| `workflow_node(compiled, name, *, task_param="task", project_state=False)` | Wrap a `CompiledWorkflow` (or `Workflow`, auto-compiled) as a node inside another workflow. Inner events forwarded with source/parent rewriting; inner failures re-raise as `WorkflowExecutionError`. |

### Not supported

The following are not supported. They land as separate proposals when forced by use cases:

- Durable execution across process restarts (would need deterministic re-execution semantics).

- Distributed execution across hosts.

- Automatic checkpointing to a `SessionStore` (in-process state preservation works; the user can call `result.state` themselves).

- Human-approval gate nodes (composable as a regular node that calls `input()` or a UI hook; no special primitive).

- Bounded retry loops on individual nodes (composable by writing a retry wrapper as a node body; no special primitive).

- Dynamic graph extension at runtime (a node deciding to add a new node based on its output).

## 12. Worked examples

Five end-to-end examples that drive the design.

### 12.1 Linear pipeline (Layer C)

```python
from cyllama.agents.workflow import Workflow

flow = Workflow()

@flow.node
def fetch(url: str) -> str:
    return requests.get(url).text

@flow.node
def extract(fetch: str) -> list[str]:
    return re.findall(r"pattern", fetch)

@flow.node
def summarize(extract: list[str]) -> str:
    return llm(f"Summarize: {extract}").text

flow.set_entry("fetch")
flow.set_exit("summarize")

result = flow.run(url="https://example.com")
assert result.success
print(result.state["summarize"])
```

### 12.2 Parallel fan-out + join (Layer C)

```python
flow = Workflow()

@flow.node
def plan(query: str) -> str:
    return query.strip()

@flow.node
def search_wikipedia(plan: str) -> str: ...

@flow.node
def search_local_docs(plan: str) -> str: ...

@flow.node
def calculator(plan: str) -> str: ...

@flow.node
def synthesize(
    search_wikipedia: str,
    search_local_docs: str,
    calculator: str,
) -> str:
    return llm(combine(...)).text

flow.set_entry("plan")
flow.set_exit("synthesize")

result = flow.run(query="...")
```

(A workflow has one entry node, so `plan` precedes the fan-out. The three searches depend only on `plan` and run concurrently; `synthesize` waits for all three.)

### 12.3 Conditional branching (Layer C)

```python
flow = Workflow()

@flow.node
def search(query: str) -> list[str]:
    return rag.search(query)

# Layer-B node: a Layer-C `search` parameter would add a static edge
# from `search`, which cannot coexist with the router below (section 6.4).
def summarize(state: dict) -> dict:
    return {"summarize": llm(f"Summarize: {state['search']}").text}

flow.add_node("summarize", summarize)

@flow.node
def fallback(query: str) -> str:
    return "no results found"

@flow.route(after="search")
def route_after_search(search: list[str]) -> str:
    return "summarize" if search else "fallback"

flow.set_entry("search")
flow.set_exit("summarize")
flow.set_exit("fallback")

result = flow.run(query="...")
```

### 12.4 Explicit StateGraph with reducer (Layer B)

```python
from typing import TypedDict
from cyllama.agents.workflow import Workflow, reducer
from cyllama.agents import ReActAgent

class State(TypedDict):
    task: str
    messages: list[str]   # multi-writer
    final: str

flow = Workflow(State, reducers={"messages": reducer.append})

researcher_agent = ReActAgent(...)
coder_agent = ReActAgent(...)

# agent_node(agent, name) writes the answer to state[name]. Call the
# agents directly so both answers land on the shared `messages` key.
def researcher(state: State) -> dict:
    return {"messages": researcher_agent.run(state["task"]).answer}

def coder(state: State) -> dict:
    return {"messages": coder_agent.run(state["task"]).answer}

def finalize(state: State) -> dict:
    return {"final": "\n".join(state["messages"])}

flow.add_node("start", lambda state: None)  # single entry; fans out below
flow.add_node("researcher", researcher)
flow.add_node("coder", coder)
flow.add_node("finalize", finalize)
flow.add_edge("start", "researcher")
flow.add_edge("start", "coder")
flow.add_edge("researcher", "finalize")
flow.add_edge("coder", "finalize")
flow.set_entry("start")
flow.set_exit("finalize")

result = flow.compile().run({"task": "..."})
```

### 12.5 Workflow as a sub-agent

```python
inner_flow = Workflow()
# ... build inner_flow as in 12.1 ...

# Now use it as a worker in a higher-level multi-agent setup:
from cyllama.agents import TieredAgentTeam, AgentRole, ReActAgent

team = TieredAgentTeam(
    supervisor=ReActAgent(llm=LLM("strong.gguf"), tools=[]),
    workers=[
        AgentRole(
            name="research_workflow",
            agent=inner_flow.as_agent(),  # explicit AgentProtocol adapter
            description="Run the multi-step research pipeline.",
        ),
    ],
)

result = team.run("Compare X and Y in technical depth.")
```

`inner_flow.run(**kwargs)` is the workflow's native API — kwargs map to state. To plug a workflow into the multi-agent layer (`agent_as_tool`, `TieredAgentTeam`, `ReflectionLoop`), call `inner_flow.as_agent()` first; the returned adapter satisfies `AgentProtocol` (`run(task: str) -> AgentResult`) and binds `task` to the inner workflow's `state[task_param]` (default `"task"`, override via `Workflow(task_param="prompt")` or `inner_flow.as_agent(task_param="prompt")`).

For nesting one workflow inside another with full event forwarding, prefer `workflow_node(inner, name="research")` over the `.as_agent()` adapter — it preserves the inner workflow's structured state surface and forwards the inner event stream into the outer workflow's events with `source` / `parent_event_id` set.

## 13. Further reading

- [`../dev/workflow-implementation.md`](../dev/workflow-implementation.md) -- file layout, build phases, validation and cost record.

- [`patterns.md`](patterns.md) §9 — user-facing workflow recipes.

- [`../agents_overview.md`](../agents_overview.md) — the agent layer this workflow composes with.

- [`../dev/contract-agent.md`](../dev/contract-agent.md) — `ContractPolicy` semantics inherited by `WorkflowInvariant`.

- LangGraph's `StateGraph` — closest external precedent for Layer B.
