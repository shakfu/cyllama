"""
ReAct (Reasoning + Acting) agent implementation.

Implements the ReAct pattern where the agent alternates between:
1. Thought: Reasoning about what to do next
2. Action: Invoking a tool
3. Observation: Seeing the result
4. (Repeat until task is complete)

Reference: https://arxiv.org/abs/2210.03629
"""

import json
import logging
import re
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple


def render_observation(raw: Any) -> str:
    """Render a tool's raw return value as a string for the LLM.

    Dicts and lists are JSON-serialised so the model sees something it
    can re-parse rather than Python's ``repr()`` form (single-quoted
    keys, ``None`` instead of ``null``, ``True``/``False`` instead of
    ``true``/``false``). Everything else falls back to ``str()``.

    The string render is what lands on ``OBSERVATION`` event ``content``;
    the typed value is preserved separately in event metadata as
    ``raw_result`` so contracts can see the actual type. See
    ``docs/agents/contracts.md`` recipe 3.
    """
    if isinstance(raw, (dict, list)):
        try:
            return json.dumps(raw, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return str(raw)
    return str(raw)


from ..defaults import DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE
from ..api import LLM, GenerationConfig
from ._loop_detection import detect_loop, format_loop_error
from .tools import AgentTermination, Tool, ToolRegistry, call_tool
from .types import AgentEvent, AgentMetrics, AgentProtocol, AgentResult, EventType

# Module logger
logger = logging.getLogger(__name__)


class ActionParseError(ValueError):
    """
    Error raised when parsing a tool action string fails.

    Provides structured error information including:
    - message: Human-readable error description
    - action_str: The original action string that failed to parse
    - suggestion: Helpful suggestion for fixing the format
    - details: List of detailed error messages from parsing attempts

    Example:
        try:
            tool_name, args = agent._parse_action(action_str)
        except ActionParseError as e:
            print(f"Parse failed: {e.message}")
            print(f"Suggestion: {e.suggestion}")
    """

    def __init__(
        self, message: str, action_str: str, suggestion: Optional[str] = None, details: Optional[List[str]] = None
    ):
        self.message = message
        self.action_str = action_str
        self.suggestion = suggestion
        self.details = details or []

        # Build full error message
        full_msg = f"{message}: {action_str[:100]}{'...' if len(action_str) > 100 else ''}"
        if suggestion:
            full_msg += f". {suggestion}"
        if details:
            full_msg += f" (Tried: {'; '.join(details)})"

        super().__init__(full_msg)

    def __str__(self) -> str:
        return str(self.args[0])


class ReActAgent(AgentProtocol):
    """
    ReAct agent that uses reasoning and tool calling to solve tasks.

    The agent follows this pattern:
        Thought: [reasoning about what to do]
        Action: tool_name(arg1="value1", arg2="value2")
        Observation: [result from tool]
        ... (repeat)
        Thought: I now know the final answer
        Answer: [final answer]

    Example:
        from cyllama import LLM
        from cyllama.agents import ReActAgent, tool

        @tool
        def search(query: str) -> str:
            return "Search results for: " + query

        agent = ReActAgent(
            llm=LLM("models/mistral-7b-instruct.gguf"),
            tools=[search],
        )

        result = agent.run("What is the capital of France?")
        print(result.answer)
    """

    # Default system prompt template
    DEFAULT_SYSTEM_PROMPT = """You are a helpful assistant that uses tools to solve tasks.

You have access to the following tools:

{tools}

Use the following format:

Thought: think about what to do next
Action: tool_name({{"arg1": "value1", "arg2": "value2"}})
Observation: the result of the action
... (repeat Thought/Action/Observation as needed)
Thought: I now know the final answer
Answer: the final answer to the user's question

IMPORTANT RULES:
1. Only call ONE tool at a time - do not nest tool calls
2. For multi-line strings, use escaped newlines: {{"code": "line1\\nline2\\nline3"}}
3. Do NOT use triple quotes (\"\"\" or ''') - they are not valid JSON
4. Wait for the Observation before deciding the next action

Begin!"""

    def __init__(
        self,
        llm: LLM,
        tools: Optional[List[Tool]] = None,
        system_prompt: Optional[str] = None,
        max_iterations: int = 10,
        verbose: bool = False,
        generation_config: Optional[GenerationConfig] = None,
        detect_loops: bool = True,
        max_consecutive_same_action: int = 2,
        max_consecutive_same_tool: int = 4,
        max_context_chars: int = 16000,
    ):
        """
        Initialize ReAct agent.

        Args:
            llm: LLM instance for generation
            tools: List of tools available to the agent
            system_prompt: Custom system prompt (uses default if None)
            max_iterations: Maximum number of thought/action cycles
            verbose: Print agent reasoning to stdout
            generation_config: Custom generation config for LLM
            detect_loops: Enable loop detection to prevent infinite loops (default: True)
            max_consecutive_same_action: Number of times the exact same action can repeat
                                         before considered a loop (default: 2)
            max_consecutive_same_tool: Number of times the same tool can be called
                                       consecutively (with any args) before loop (default: 4)
            max_context_chars: Maximum characters for the prompt context. Older history
                              is truncated to stay within this limit (default: 16000).
                              ~4k tokens; sized to fit the cyllama-bundled DEMO_TOOLS
                              (which total ~6.3k chars of tool descriptions on their own)
                              plus headroom for the system prompt and a few rounds of
                              history. Earlier 6000 default was too tight once tools
                              with rich docstrings (e.g. quarto_render) were added.

        Loop Detection:
            The agent implements two complementary loop detection mechanisms to prevent
            infinite loops that can occur when the LLM gets stuck:

            1. **Exact Action Matching** (max_consecutive_same_action):
               Detects when the model outputs the exact same action string multiple times
               in a row. This catches cases where the model is literally repeating itself,
               often due to prompt overflow or model confusion.

               Example triggering this:
                   Action: search(query="weather")
                   Action: search(query="weather")  # Same exact action -> loop detected

            2. **Same Tool Matching** (max_consecutive_same_tool):
               Detects when the model calls the same tool repeatedly (even with different
               arguments). This catches cases where the model is stuck using one tool
               without making progress, often due to tool output not being helpful.

               Example triggering this:
                   Action: search(query="weather today")
                   Action: search(query="current weather")
                   Action: search(query="weather forecast")
                   Action: search(query="temperature")  # 4th consecutive search -> loop

            3. **Parse Failure Tracking**:
               Failed action parses are tracked as a special "__PARSE_FAILED__" tool.
               If the model repeatedly outputs malformed actions, this is also detected
               as a loop and triggers early termination.

            When a loop is detected:
            - If observations have been collected, a summary answer is generated
            - If no observations exist, an error event is emitted
            - The agent terminates to avoid wasting resources
            - metrics.loop_detected is set to True for inspection

            To disable loop detection entirely, set detect_loops=False (not recommended
            for production use as it can lead to runaway iterations).
        """
        self.llm = llm
        self.registry = ToolRegistry()
        self.max_iterations = max_iterations
        self.verbose = verbose
        self.detect_loops = detect_loops
        self.max_consecutive_same_action = max_consecutive_same_action
        self.max_consecutive_same_tool = max_consecutive_same_tool
        self.max_context_chars = max_context_chars
        self.generation_config = generation_config or GenerationConfig(
            temperature=DEFAULT_TEMPERATURE,
            max_tokens=DEFAULT_MAX_TOKENS,
            stop_sequences=[
                "\nObservation:",  # Most common - newline then Observation:
                "\nObservation :",  # With space before colon
                "\nObservation\n",  # Newline, Observation, newline (no colon)
                "Observation:",  # At start or mid-text
                "Observation :",  # With space before colon
            ],
        )

        # Register tools
        if tools:
            for tool in tools:
                self.registry.register(tool)

        # Set system prompt
        if system_prompt is None:
            tools_description = self.registry.to_prompt_string()
            self.system_prompt = self.DEFAULT_SYSTEM_PROMPT.format(tools=tools_description)
        else:
            self.system_prompt = system_prompt

    def run(self, task: str) -> AgentResult:
        """
        Run the agent on a task.

        Args:
            task: Task description or question

        Returns:
            AgentResult with answer and execution trace
        """
        events = list(self.stream(task))

        # Extract final answer
        answer = ""
        error = None
        success = False

        for event in reversed(events):
            if event.type == EventType.ANSWER:
                answer = event.content
                success = True
                break
            elif event.type == EventType.ERROR:
                error = event.content
                break

        return AgentResult(
            answer=answer,
            steps=events,
            iterations=len([e for e in events if e.type == EventType.THOUGHT]),
            success=success,
            error=error,
            metrics=self.metrics,
        )

    @property
    def metrics(self) -> Optional[AgentMetrics]:
        """Get metrics from the last run."""
        return getattr(self, "_metrics", None)

    def stream(self, task: str) -> Iterator[AgentEvent]:
        """
        Stream agent execution events.

        Args:
            task: Task description or question

        Yields:
            AgentEvent instances as agent executes
        """
        start_time = time.perf_counter()
        self._metrics = AgentMetrics()

        logger.info("Starting ReAct agent task: %s", task[:100] + "..." if len(task) > 100 else task)

        # Build initial prompt
        prompt = f"{self.system_prompt}\n\nQuestion: {task}\n\n"

        # Track recent actions for loop detection
        recent_actions: List[str] = []
        # Track recent tool names for same-tool detection
        recent_tools: List[str] = []
        # Track observations for potential summary on loop detection
        observations: List[str] = []

        for iteration in range(self.max_iterations):
            self._metrics.iterations = iteration + 1
            logger.debug("Iteration %d/%d", iteration + 1, self.max_iterations)

            # Ensure prompt is within limits BEFORE sending to LLM
            old_len = len(prompt)
            prompt = self._truncate_prompt(prompt, task)
            if self.verbose and old_len != len(prompt):
                print(f"[Truncated prompt from {old_len} to {len(prompt)} chars]")
            elif self.verbose:
                print(f"[Prompt size: {len(prompt)} chars]")

            # Generate thought and action
            gen_start = time.perf_counter()
            result = self.llm(prompt, config=self.generation_config, stream=False)
            response = str(result)  # Convert Response to string
            gen_time = (time.perf_counter() - gen_start) * 1000
            self._metrics.generation_time_ms += gen_time
            stats = getattr(result, "stats", None)
            if stats is not None:
                self._metrics.tokens_generated += stats.generated_tokens
            logger.debug("Generation took %.1fms", gen_time)

            # Strip any hallucinated observations - the model should NOT generate these
            response = self._strip_hallucinated_observation(response)

            if self.verbose:
                print(f"\n--- Iteration {iteration + 1} ---")
                print(response)

            # Parse response
            thought = self._extract_thought(response)
            action_str = self._extract_action(response)

            # Emit thought event
            if thought:
                logger.debug("Thought: %s", thought[:100] + "..." if len(thought) > 100 else thought)
                event = AgentEvent(type=EventType.THOUGHT, content=thought)
                yield event

            # Check if agent has final answer
            answer = self._extract_answer(response)
            if answer:
                self._metrics.total_time_ms = (time.perf_counter() - start_time) * 1000
                logger.info(
                    "Agent completed successfully in %.1fms with %d iterations",
                    self._metrics.total_time_ms,
                    self._metrics.iterations,
                )
                event = AgentEvent(type=EventType.ANSWER, content=answer)
                yield event
                return

            # Execute action if present
            if action_str:
                # Models sometimes signal "no tool needed" with `Action: None`
                # (or `Action: none`, `Action: N/A`, bare `Action:`). Treat
                # these as a graceful stop rather than a parse error so the
                # loop detector doesn't trap a model that's effectively
                # already done. If a Thought was emitted this turn, surface
                # it as the answer; otherwise emit a generic explanation.
                if self._is_noop_action(action_str):
                    self._metrics.total_time_ms = (time.perf_counter() - start_time) * 1000
                    final = thought or (
                        "I cannot complete this task because no suitable tool is available and I have no direct answer."
                    )
                    yield AgentEvent(type=EventType.ANSWER, content=final)
                    return

                logger.debug("Action: %s", action_str)

                # Parse tool name early for loop detection
                parse_failed = False
                try:
                    tool_name, tool_args = self._parse_action(action_str)
                except Exception as e:
                    tool_name = None
                    tool_args = {}
                    parse_failed = True
                    logger.debug("Action parse failed: %s", str(e))

                # Loop detection: track both successful and failed actions
                if self.detect_loops:
                    # Always track action strings for exact-match detection
                    recent_actions.append(action_str)

                    # Track tool name if parsed, or a placeholder for failed parses
                    if tool_name:
                        recent_tools.append(tool_name)
                    elif parse_failed:
                        # Track failed parses as a special "tool" to detect parse failure loops
                        recent_tools.append("__PARSE_FAILED__")

                    det = detect_loop(
                        recent_actions,
                        recent_tools,
                        self.max_consecutive_same_action,
                        self.max_consecutive_same_tool,
                    )
                    if det is not None:
                        self._metrics.loop_detected = True
                        self._metrics.total_time_ms = (time.perf_counter() - start_time) * 1000
                        logger.warning(
                            "Loop detected (%s) after %d iterations: %s",
                            det.kind,
                            iteration + 1,
                            det.value,
                        )
                        if observations:
                            summary = self._generate_loop_summary(task, observations)
                            logger.info("Generated summary from %d observations", len(observations))
                            yield AgentEvent(type=EventType.ANSWER, content=summary)
                        else:
                            yield AgentEvent(type=EventType.ERROR, content=format_loop_error(det))
                        return

                self._metrics.tool_calls += 1

                # Emit action event
                event = AgentEvent(
                    type=EventType.ACTION,
                    content=action_str,
                    metadata={"iteration": iteration + 1, "tool_name": tool_name, "tool_args": tool_args},
                )
                yield event

                # Execute tool call (already parsed above)
                raw_result = None
                try:
                    if tool_name is None:
                        # Re-parse if initial parse failed
                        tool_name, tool_args = self._parse_action(action_str)
                    tool_start = time.perf_counter()
                    raw_result = self._execute_tool_raw(tool_name, tool_args)
                    observation = render_observation(raw_result)
                    tool_time = (time.perf_counter() - tool_start) * 1000
                    self._metrics.tool_time_ms += tool_time
                    logger.debug("Tool %s executed in %.1fms", tool_name, tool_time)
                except ActionParseError as e:
                    # Parsing error - provide helpful feedback to the model
                    self._metrics.error_count += 1
                    observation = f"Error: {e.message}"
                    if e.suggestion:
                        observation += f". {e.suggestion}"
                    logger.warning("Action parse failed: %s", str(e))
                    error_event = AgentEvent(
                        type=EventType.ERROR,
                        content=str(e),
                        metadata={"action": action_str, "error_type": "parse_error", "suggestion": e.suggestion},
                    )
                    yield error_event
                except ValueError as e:
                    # Unknown tool or validation error
                    self._metrics.error_count += 1
                    error_msg = str(e)
                    if "Unknown tool" in error_msg:
                        available = [t.name for t in self.registry.list_tools()]
                        observation = f"Error: {error_msg}. Available tools: {', '.join(available)}"
                    else:
                        observation = f"Error: {error_msg}"
                    logger.warning("Tool validation error: %s", error_msg)
                    error_event = AgentEvent(
                        type=EventType.ERROR,
                        content=error_msg,
                        metadata={"action": action_str, "error_type": "validation_error"},
                    )
                    yield error_event
                except TypeError as e:
                    # Wrong argument types
                    self._metrics.error_count += 1
                    observation = f"Error: Invalid arguments - {str(e)}"
                    logger.warning("Tool argument error for %s: %s", tool_name, str(e))
                    error_event = AgentEvent(
                        type=EventType.ERROR,
                        content=str(e),
                        metadata={
                            "action": action_str,
                            "error_type": "argument_error",
                            "tool_name": tool_name,
                            "tool_args": tool_args,
                        },
                    )
                    yield error_event
                except AgentTermination:
                    raise  # a tool asked to stop the run (e.g. contract_assert under ENFORCE)
                except Exception as e:
                    # Unexpected error during tool execution
                    self._metrics.error_count += 1
                    observation = f"Error: Tool execution failed - {str(e)}"
                    logger.error("Tool execution failed for %s: %s", tool_name, str(e), exc_info=True)
                    error_event = AgentEvent(
                        type=EventType.ERROR,
                        content=str(e),
                        metadata={"action": action_str, "error_type": "execution_error", "tool_name": tool_name},
                    )
                    yield error_event

                # Emit observation event
                obs_event = AgentEvent(
                    type=EventType.OBSERVATION,
                    content=observation,
                    metadata={
                        "action": action_str,
                        "tool_name": tool_name,
                        "tool_args": tool_args,
                        "raw_result": raw_result,  # Actual return value for contract checking
                    },
                )
                yield obs_event

                # Track observation for potential summary on loop detection
                if observation and not observation.startswith("Error:"):
                    observations.append(f"{tool_name}: {observation}")

                # Truncate observation if too long to prevent context overflow
                max_obs_len = 1000
                if len(observation) > max_obs_len:
                    observation = observation[:max_obs_len] + "... [truncated]"

                # Truncate response if model hallucinated too much
                max_response_len = 500
                if len(response) > max_response_len:
                    response = response[:max_response_len]
                    logger.debug("Truncated long response from %d chars", len(response))

                # Update prompt with observation
                prompt += response + f"\nObservation: {observation}\n"

                # Truncate prompt if it exceeds max context
                prompt = self._truncate_prompt(prompt, task)
            else:
                # No action found, prompt for next step
                prompt += response + "\n"

                # Truncate prompt if it exceeds max context
                prompt = self._truncate_prompt(prompt, task)

        # Max iterations reached
        self._metrics.total_time_ms = (time.perf_counter() - start_time) * 1000
        logger.warning("Agent reached max iterations (%d) in %.1fms", self.max_iterations, self._metrics.total_time_ms)
        error_event = AgentEvent(
            type=EventType.ERROR,
            content=f"Reached maximum iterations ({self.max_iterations})",
            metadata={"iterations": self.max_iterations},
        )
        yield error_event

    def _strip_hallucinated_observation(self, text: str) -> str:
        """
        Remove any self-generated Observation: content from model response.

        The model should not generate observations - those come from actual
        tool execution. This prevents the model from hallucinating results.
        """
        # Find "Observation" patterns and truncate everything after it
        # Order matters - check longer/more specific patterns first
        patterns = [
            "\nObservation:",
            "\nObservation :",
            "\nObservation\n",
            "\nObservation",  # Observation at end after newline
            "Observation:",
            "Observation :",
        ]
        for pattern in patterns:
            if pattern in text:
                text = text[: text.index(pattern)]
                break  # Stop after first match

        # Also strip trailing "Observation" at end of text (no newline before)
        text = text.strip()
        if text.endswith("Observation"):
            text = text[: -len("Observation")].strip()

        return text

    def _extract_thought(self, text: str) -> Optional[str]:
        """Extract thought from agent response.

        Captures multi-line Thought blocks up to the next ReAct keyword
        (Action / Answer / Observation) or end-of-string. The previous
        single-line regex truncated chain-of-thought reasoning at the first
        newline.
        """
        match = re.search(
            r"Thought:\s*(.+?)(?=\n\s*(?:Action|Answer|Observation)\s*:|\Z)",
            text,
            re.IGNORECASE | re.DOTALL,
        )
        if match:
            return match.group(1).strip()
        return None

    _NOOP_ACTION_TOKENS = frozenset({"none", "n/a", "na", "null", "nil", "skip", ""})

    @classmethod
    def _is_noop_action(cls, action_str: str) -> bool:
        """Return True if ``action_str`` is the model's way of saying 'no tool'.

        Treats ``None`` / ``none`` / ``N/A`` / empty (and variants without
        parentheses) as a no-op. A string with parentheses is always
        treated as a real tool call and routed to the parser, even if the
        identifier itself is e.g. ``none()`` -- the user may genuinely have
        a tool named ``none``.
        """
        s = action_str.strip()
        if "(" in s:
            return False
        # Strip a trailing period the model sometimes appends.
        s = s.rstrip(".").strip().lower()
        return s in cls._NOOP_ACTION_TOKENS

    def _extract_action(self, text: str) -> Optional[str]:
        """Extract action from agent response."""
        # At the start of a line: "Action:" inside a thought is not an action.
        match = re.search(r"^\s*Action:\s*(.+?)$", text, re.IGNORECASE | re.MULTILINE)
        if match:
            action = self._balanced_call(text, match.start(1)) or match.group(1).strip()
            # Handle double Action: prefix (model sometimes outputs "Action: Action: tool(...)")
            while action.lower().startswith("action:"):
                action = action[7:].strip()
            return action
        return None

    @staticmethod
    def _balanced_call(text: str, start: int) -> Optional[str]:
        """Return ``text[start:]`` up to the ``)`` closing its first ``(``, or None.

        Spans lines so a multi-line ``tool({...})`` call is kept whole. Brackets
        inside quoted strings do not count. None if the first line has no ``(``
        or the call never closes.
        """
        line_end = text.find("\n", start)
        if "(" not in text[start : line_end if line_end != -1 else len(text)]:
            return None
        depth = 0
        quote = None
        i = text.index("(", start)
        while i < len(text):
            c = text[i]
            if quote:
                if c == "\\":
                    i += 1
                elif c == quote:
                    quote = None
            elif c in "\"'":
                quote = c
            elif c in "([{":
                depth += 1
            elif c in ")]}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1].strip()
            i += 1
        return None

    def _extract_answer(self, text: str) -> Optional[str]:
        """Extract final answer from agent response."""
        # At the start of a line: "the answer: is unclear" inside a thought is not
        # a final answer, and used to end the run before its Action ran.
        # The last one: a model that answers, keeps reasoning and answers again (seen with Qwen3) means the last.
        markers = re.finditer(r"^[ \t]*(?:Final\s+)?Answer:\s*", text, re.IGNORECASE | re.MULTILINE)
        blocks = [b for b in (text[m.end() :].strip() for m in markers) if b]
        if blocks:
            answer = blocks[-1]
            # Truncate at common continuation markers that indicate hallucination
            # These patterns suggest the model is generating new questions/content
            stop_patterns = [
                "\n\nQuestion:",
                "\nQuestion:",
                "\n\nThought:",
                "\nThought:",
                "\n\n```",  # Code block start
                "\n```",  # Code block with single newline
                "```python",  # Direct code block
                "```",  # Any code block marker
                "\n\nNote:",
                "\nNote:",
                "\n\nLet's",  # "Let's try another example"
                "\nLet's",
                "\n\nThis is",  # "This is a basic example..."
                "\nThis is a basic",
                "\n\nIn a real",  # "In a real-world scenario..."
                "\n\n#",  # Hashtags
                "\n#",
                "\n\nI will",  # "I will provide the output..."
                "\nI will",
                "\n\nHere is",  # "Here is the code..."
                "\nHere is the code",
                "\n\nclass ",  # Direct class definition
                "\ndef ",  # Direct function definition
            ]
            for pattern in stop_patterns:
                if pattern in answer:
                    answer = answer[: answer.index(pattern)]
            return answer.strip()
        return None

    def _parse_action(self, action_str: str) -> Tuple[str, Dict[str, Any]]:
        """
        Parse action string into tool name and arguments.

        Supports formats:
            tool_name(arg1="value1", arg2="value2")
            tool_name(arg1='value1', arg2='value2')
            tool_name({"arg1": "value1", "arg2": "value2"})
            tool_name("positional_value")
            tool_name()  # no arguments

        The parser handles common LLM output variations:
            - Nested quotes and escaped characters
            - Multi-line argument values
            - Mixed quote styles
            - Trailing commas in JSON
            - Whitespace variations

        Args:
            action_str: Action string to parse

        Returns:
            Tuple of (tool_name, arguments_dict)

        Raises:
            ActionParseError: If action string is malformed (with helpful message)
        """

        action_str = action_str.strip()

        if not action_str:
            raise ActionParseError(
                "Empty action string", action_str, suggestion="Provide an action in format: tool_name(arguments)"
            )

        # Try function call format: tool_name(arg1="val", arg2="val")
        # Use DOTALL to handle multi-line arguments
        # Tool names allow `_`, `.`, `-`, `/` to support namespaced sources
        # (e.g. MCP wraps remote tools as `server/tool`).
        match = re.match(r"([\w./\-]+)\s*\((.*)\)\s*$", action_str, re.DOTALL)
        if not match:
            # Try to provide helpful error for common mistakes
            if "(" not in action_str:
                raise ActionParseError(
                    "Missing parentheses in action",
                    action_str,
                    suggestion=f'Use format: {action_str}() or {action_str}(arg="value")',
                )
            if not action_str.rstrip().endswith(")"):
                raise ActionParseError(
                    "Missing closing parenthesis",
                    action_str,
                    suggestion="Ensure action ends with ). Long arguments may have been cut off by the output limit; "
                    "pass less per call",
                )
            raise ActionParseError(
                "Invalid action format",
                action_str,
                suggestion='Use format: tool_name(arg="value") or tool_name({"arg": "value"})',
            )

        tool_name = match.group(1)
        args_str = match.group(2).strip()

        # Validate tool name: each `.`/`/`/`-` separated segment must be a
        # non-empty valid identifier. Permits namespaced names (e.g.
        # `server/tool`, `module.helper`) while rejecting garbage like
        # `123abc`, `()`, or `server//tool` (empty middle segment).
        segments = re.split(r"[./\-]", tool_name)
        if not tool_name or not all(seg.isidentifier() for seg in segments):
            raise ActionParseError(
                f"Invalid tool name: '{tool_name}'",
                action_str,
                suggestion="Tool name segments must be non-empty valid identifiers (letters, numbers, underscores); separators `.`, `/`, `-` allowed",
            )

        if not args_str:
            return tool_name, {}

        # Parse arguments using multiple strategies
        args = self._try_parse_arguments(tool_name, args_str, action_str)
        return tool_name, args

    def _try_parse_arguments(self, tool_name: str, args_str: str, original_action: str) -> Dict[str, Any]:
        """
        Try multiple strategies to parse arguments.

        Args:
            tool_name: Name of the tool being called
            args_str: The argument string inside parentheses
            original_action: Full original action for error messages

        Returns:
            Parsed arguments dictionary

        Raises:
            ActionParseError: If no parsing strategy succeeds
        """

        errors = []

        # Early check for triple-quoted strings - these are never valid
        # and should fail with a helpful message before fallback strategies
        if '"""' in args_str or "'''" in args_str:
            raise ActionParseError(
                "Triple-quoted strings are not supported",
                original_action,
                suggestion='Use escaped newlines: {"code": "line1\\nline2"}',
            )

        # Strategy 0: Python AST parse of the full call expression.
        # The regex strategies below were designed around simple key="value"
        # forms and silently drop kwargs whose value starts with anything
        # other than a quote (e.g. ``content=("...")`` -- a single-element
        # parenthesised string, which Python evaluates as just the string).
        # AST handles parens, nested quoting, numeric/bool literals, lists,
        # dicts, etc. uniformly and rejects non-literal values via
        # ``ast.literal_eval``, so it's strictly safer than ``eval``.
        try:
            args = self._parse_ast_call(original_action)
            if args:
                return args
        except Exception as e:
            errors.append(f"AST parse: {str(e)}")

        # Strategy 1: JSON object format
        if args_str.startswith("{"):
            try:
                return self._parse_json_args(args_str)
            except ActionParseError as e:
                errors.append(f"JSON parse: {e.message}")

        # Strategy 2: Key=value pairs with quotes
        try:
            args = self._parse_kwargs(args_str)
            if args:
                return args
        except Exception as e:
            errors.append(f"Key=value parse: {str(e)}")

        # Strategy 3: Positional argument (single quoted value)
        try:
            args = self._parse_positional_arg(tool_name, args_str)
            if args:
                return args
        except Exception as e:
            errors.append(f"Positional parse: {str(e)}")

        # Strategy 4: Try to extract any quoted strings as values
        try:
            args = self._parse_quoted_values(tool_name, args_str)
            if args:
                return args
        except Exception as e:
            errors.append(f"Quoted values parse: {str(e)}")

        # All strategies failed
        raise ActionParseError(
            "Could not parse tool arguments",
            original_action,
            suggestion='Use format: tool({"arg": "value"}) or tool(arg="value")',
            details=errors,
        )

    def _parse_json_args(self, args_str: str) -> Dict[str, Any]:
        """Parse JSON object format arguments."""
        import json

        # Handle triple-quoted strings - these aren't valid JSON
        if '"""' in args_str or "'''" in args_str:
            raise ActionParseError(
                "Triple-quoted strings are not valid JSON",
                args_str,
                suggestion='Use escaped newlines: {"code": "line1\\nline2"}',
            )

        # Try to fix common JSON issues
        fixed_str = args_str

        # Remove trailing commas before closing braces/brackets
        fixed_str = re.sub(r",\s*}", "}", fixed_str)
        fixed_str = re.sub(r",\s*]", "]", fixed_str)

        # Try parsing
        try:
            # json.loads already decoded the escapes; a second pass would turn "C:\\new" into a newline.
            parsed: Dict[str, Any] = json.loads(fixed_str)
            return parsed
        except json.JSONDecodeError as e:
            # Try single-quote to double-quote conversion
            try:
                # Only convert quotes that are likely string delimiters
                converted = self._convert_single_to_double_quotes(fixed_str)
                args = json.loads(converted)
                return self._convert_escape_sequences(args)
            except json.JSONDecodeError:
                pass

            # Heal the "dict-followed-by-stray-kwargs" pattern small models
            # sometimes emit: ``{"a": 1}, "b": 2`` -- meant as one dict but
            # the model closed it early. Splice the trailing pairs back
            # inside if the leading ``{...}`` is balanced.
            healed = self._heal_partial_json(fixed_str)
            if healed != fixed_str:
                try:
                    args = json.loads(healed)
                    return self._convert_escape_sequences(args)
                except json.JSONDecodeError:
                    pass

            raise ActionParseError(
                f"Invalid JSON syntax: {str(e)}", args_str, suggestion='Use valid JSON: {"key": "value"}'
            )

    def _heal_partial_json(self, args_str: str) -> str:
        """Splice ``{"a": 1}, "b": 2`` -> ``{"a": 1, "b": 2}``.

        Small models occasionally emit a JSON object followed by what
        looks like additional kwargs, as if the dict had stayed open.
        This rewrites that into a single well-formed dict so the
        existing JSON parser can finish the job. Returns ``args_str``
        unchanged when the input doesn't match the pattern.
        """
        if not args_str.startswith("{"):
            return args_str
        # Walk to the first balanced closing }, honouring string literals.
        depth = 0
        in_string = False
        escape = False
        for i, c in enumerate(args_str):
            if escape:
                escape = False
                continue
            if in_string:
                if c == "\\":
                    escape = True
                elif c == '"':
                    in_string = False
                continue
            if c == '"':
                in_string = True
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    rest = args_str[i + 1 :].lstrip()
                    if rest.startswith(","):
                        # ``}, "key": ...`` -> ``, "key": ...}``
                        return args_str[:i] + "," + rest[1:].rstrip() + "}"
                    return args_str
        return args_str

    def _convert_single_to_double_quotes(self, s: str) -> str:
        """
        Convert single-quoted JSON strings to double-quoted.

        This is a best-effort conversion for common cases.
        """
        result = []
        i = 0
        in_string = False
        string_char = None

        while i < len(s):
            char = s[i]

            if not in_string:
                if char == "'":
                    result.append('"')
                    in_string = True
                    string_char = "'"
                elif char == '"':
                    result.append(char)
                    in_string = True
                    string_char = '"'
                else:
                    result.append(char)
            else:
                if char == "\\" and i + 1 < len(s):
                    # Handle escape sequences
                    result.append(char)
                    result.append(s[i + 1])
                    i += 1
                elif char == string_char:
                    result.append('"' if string_char == "'" else char)
                    in_string = False
                    string_char = None
                else:
                    result.append(char)
            i += 1

        return "".join(result)

    def _parse_ast_call(self, original_action: str) -> Dict[str, Any]:
        """Parse the action via Python's AST as ``tool_name(<args>)``.

        Uses ``ast.literal_eval`` for each keyword value so only literal
        constants (str/int/float/bool/None) and literal containers
        (tuple/list/dict/set) are accepted -- function calls, name lookups
        and arbitrary expressions are rejected. This handles cases the
        regex strategies miss, notably parenthesised string values like
        ``content=("text")`` which a small model may emit when echoing a
        multi-line example.
        """
        import ast as _ast

        # Parse "_f(<args>)": a namespaced name such as server/tool is not a
        # Python name, and parsed as a division it made this strategy fail.
        src = original_action.strip()
        cut = src.index("(")
        if "\n" in src[:cut]:
            raise ValueError("tool name and its arguments are on different lines")
        tree = _ast.parse("_f" + src[cut:], mode="eval")
        if not isinstance(tree.body, _ast.Call):
            raise ValueError("not a call expression")

        result: Dict[str, Any] = {}
        for kw in tree.body.keywords:
            if kw.arg is None:
                # ``**dict_unpack`` -- not supported, skip
                continue
            if kw.arg in result:
                # Python silently accepts duplicate kwargs at AST level
                # (the SyntaxError happens at compile time), but tool
                # dispatch shouldn't paper over the model emitting
                # ``tool(arg=1, arg=2)``. Raise so the agent surfaces it.
                raise ValueError(f"duplicate keyword argument: {kw.arg!r}")
            value = _ast.literal_eval(kw.value)
            # Unwrap one-element tuples that arose from
            # ``content=("string",)``; the model meant the string.
            if isinstance(value, tuple) and len(value) == 1:
                value = value[0]
            result[kw.arg] = value
        # Positional args (rare in tool calls) -- map to the function's
        # signature only if we have a single one, mirroring the regex
        # strategy's positional-arg path. Otherwise leave for the caller.
        if not result and len(tree.body.args) == 1:
            try:
                value = _ast.literal_eval(tree.body.args[0])
                # Caller will key this on the tool's first param name --
                # but we don't have that here, so signal "no kwargs found"
                # by returning {} and let later strategies handle it.
                return {}
            except Exception:
                pass
        return result

    def _parse_kwargs(self, args_str: str) -> Dict[str, Any]:
        """Parse key=value pairs with proper quote handling."""
        # Check for triple-quoted strings which aren't supported
        if '"""' in args_str or "'''" in args_str:
            raise ActionParseError(
                "Triple-quoted strings are not supported",
                args_str,
                suggestion='Use escaped newlines: code="line1\\nline2"',
            )

        args = {}

        # Pattern for key="value" or key='value'
        # Handles escaped quotes within the value
        patterns = [
            # key="value" with escaped quotes
            r'(\w+)\s*=\s*"((?:[^"\\]|\\.)*)"\s*(?:,|$)',
            # key='value' with escaped quotes
            r"(\w+)\s*=\s*'((?:[^'\\]|\\.)*)'\s*(?:,|$)",
            # Simple patterns as fallback
            r'(\w+)\s*=\s*"([^"]*)"\s*(?:,|$)',
            r"(\w+)\s*=\s*'([^']*)'\s*(?:,|$)",
        ]

        for pattern in patterns:
            matches = re.findall(pattern, args_str)
            if matches:
                for key, value in matches:
                    args[key] = value
                if args:
                    return self._convert_escape_sequences(args)

        return {}

    def _parse_positional_arg(self, tool_name: str, args_str: str) -> Dict[str, Any]:
        """Parse a single positional argument."""
        # Only try if there's a single quoted value (not multiple comma-separated)
        # Check for comma between quotes which would indicate multiple values
        if re.search(r'["\'][,\s]+["\']', args_str):
            return {}  # Let _parse_quoted_values handle multiple values

        # Try to extract a quoted value
        match = re.match(r'^["\'](.+)["\']$', args_str.strip(), re.DOTALL)
        if match:
            value = match.group(1)
            # Get first parameter name from tool
            tool = self.registry.get(tool_name)
            if tool:
                param_names = list(tool.parameters.get("properties", {}).keys())
                if param_names:
                    return self._convert_escape_sequences({param_names[0]: value})
            # No tool info, use generic key
            return self._convert_escape_sequences({"value": value})
        return {}

    def _parse_quoted_values(self, tool_name: str, args_str: str) -> Dict[str, Any]:
        """Extract any quoted strings as argument values."""
        # Find all quoted strings
        quoted = re.findall(r'["\']([^"\']+)["\']', args_str)
        if not quoted:
            return {}

        # Get parameter names from tool
        tool = self.registry.get(tool_name)
        if tool:
            param_names = list(tool.parameters.get("properties", {}).keys())
            args = {}
            for i, value in enumerate(quoted):
                if i < len(param_names):
                    args[param_names[i]] = value
                else:
                    args[f"arg{i}"] = value
            return self._convert_escape_sequences(args)

        # No tool info, use positional keys
        return self._convert_escape_sequences({f"arg{i}": v for i, v in enumerate(quoted)})

    def _convert_escape_sequences(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """
        Convert literal escape sequences in string values to actual characters.

        This handles cases where the model outputs strings like "line1\\nline2"
        where the \\n should be interpreted as a newline character.

        Args:
            args: Dictionary of arguments

        Returns:
            Dictionary with escape sequences converted in string values
        """
        result = {}
        for key, value in args.items():
            if isinstance(value, str):
                # Convert common escape sequences that may be literal
                # Only convert if the string contains literal backslash-n patterns
                value = value.replace("\\n", "\n")
                value = value.replace("\\t", "\t")
                value = value.replace("\\r", "\r")
                value = value.replace('\\"', '"')
                value = value.replace("\\'", "'")
            elif isinstance(value, dict):
                value = self._convert_escape_sequences(value)
            elif isinstance(value, list):
                value = [
                    self._convert_escape_sequences({"_": v})["_"] if isinstance(v, (str, dict, list)) else v
                    for v in value
                ]
            result[key] = value
        return result

    def _execute_tool_raw(self, tool_name: str, args: Dict[str, Any]) -> Any:
        """
        Execute a tool and return the raw result.

        Args are validated and coerced against the tool's JSON-schema before
        dispatch (when ``tool.coerce`` is True, the default). This catches
        common LLM mistakes — string ints, unknown kwargs, enum violations
        — before they reach the tool function. See ``coerce_args``.

        Args:
            tool_name: Name of tool to execute
            args: Arguments to pass to tool

        Returns:
            Raw tool result (not converted to string)

        Raises:
            ValueError: If tool not found
            ToolArgumentError: If args fail schema validation/coercion
            Exception: If tool execution fails
        """
        tool = self.registry.get(tool_name)
        if not tool:
            raise ValueError(f"Unknown tool: {tool_name}")
        return call_tool(tool, args)

    def _execute_tool(self, tool_name: str, args: Dict[str, Any]) -> str:
        """
        Execute a tool with given arguments.

        Args:
            tool_name: Name of tool to execute
            args: Arguments to pass to tool

        Returns:
            String representation of tool result

        Raises:
            ValueError: If tool not found
        """
        # Check if tool exists first (raises ValueError if not)
        tool = self.registry.get(tool_name)
        if not tool:
            raise ValueError(f"Unknown tool: {tool_name}")

        try:
            result = self._execute_tool_raw(tool_name, args)
            return render_observation(result)
        except Exception as e:
            return f"Tool execution error: {str(e)}"

    def _truncate_prompt(self, prompt: str, task: str) -> str:
        """
        Truncate prompt to stay within max_context_chars limit.

        Preserves the system prompt and question, removes older conversation
        history from the middle.

        Args:
            prompt: Current full prompt
            task: Original task (to preserve in truncation)

        Returns:
            Truncated prompt if needed, otherwise unchanged
        """
        if len(prompt) <= self.max_context_chars:
            return prompt

        logger.debug("Truncating prompt from %d to %d chars", len(prompt), self.max_context_chars)

        # Find the start of conversation history (after "Question: ...")
        question_marker = f"Question: {task}"
        question_idx = prompt.find(question_marker)
        if question_idx == -1:
            # Fallback: just truncate from the end (not ideal)
            return prompt[: self.max_context_chars]

        # Split into header (system prompt + question) and history
        header_end = question_idx + len(question_marker)
        header = prompt[:header_end]
        history = prompt[header_end:]

        # Calculate how much history we can keep
        available_for_history = self.max_context_chars - len(header) - 100  # 100 char buffer

        if available_for_history <= 0:
            logger.warning("System prompt and question exceed max_context_chars")
            return prompt[: self.max_context_chars]

        # Keep the most recent history (from the end)
        if len(history) > available_for_history:
            # Add a truncation marker
            truncation_notice = "\n\n[...earlier conversation truncated...]\n\n"
            truncated_history = truncation_notice + history[-(available_for_history - len(truncation_notice)) :]
            return header + truncated_history

        return prompt

    def _generate_loop_summary(self, task: str, observations: List[str]) -> str:
        """
        Generate a summary answer from collected observations when a loop is detected.

        Args:
            task: The original task
            observations: List of tool observations collected during execution

        Returns:
            A summary answer based on the observations
        """
        summary_parts = []
        for obs in observations:
            if ": " in obs:
                tool, result = obs.split(": ", 1)
                # Truncate long results
                if len(result) > 200:
                    result = result[:200] + "..."
                summary_parts.append(result)
            else:
                summary_parts.append(obs)

        if summary_parts:
            # Combine first few observations into a summary
            return "Based on available information: " + " ".join(summary_parts[:5])

        return "Unable to complete task due to loop detection."

    def add_tool(self, tool: Tool) -> None:
        """
        Add a tool to the agent's registry.

        Args:
            tool: Tool to add
        """
        self.registry.register(tool)

    def list_tools(self) -> List[Tool]:
        """Get list of available tools."""
        return self.registry.list_tools()
