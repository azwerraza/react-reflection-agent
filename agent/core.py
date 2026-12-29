"""The ReAct control loop Thought -> Action -> Observation with reflection."""
import json
import logging
import re
from dataclasses import dataclass, field

from .tools import ToolError

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an agent that solves tasks step by step using tools.

Tools:
{tools}

Reply in exactly ONE of these two formats.

Format 1, to use a tool:
Thought: <your reasoning>
Action: <tool name>
Action Input: <JSON object>

Format 2, when you are done:
Thought: <your reasoning>
Final Answer: <answer>

Rules: one action per reply. Never write the Observation yourself. Use the
calculator for all arithmetic. Never invent live data. If something cannot be
obtained, say so clearly in the Final Answer."""

REFLECT_SYSTEM = """A tool call made by an agent failed. In at most three sentences,
say why it failed and what the agent should do next: fix the input, retry the same
call if the error looks temporary, use another tool, or give up and tell the user."""

VERIFY_SYSTEM = """You check an agent's final answer against the question and the tool
observations. Reply with exactly 'OK' if it is supported and complete. Honestly saying
that data is unavailable is OK after a real failure. Otherwise reply 'RETRY: <what is wrong>'."""


class ParseError(Exception):
    pass


@dataclass
class Result:
    answer: str | None = None
    status: str = "running"  # success | max_iterations | retry_limit
    steps: list = field(default_factory=list)  # (kind, text) pairs
    llm_calls: int = 0
    tool_errors: int = 0
    reflections: int = 0


def parse(text: str):
    """Return ('action', name, args) or ('final', answer)."""
    text = text.split("\nObservation:")[0].strip()
    action = re.search(r"^Action:[ \t]*(.+)$", text, re.M)
    final = re.search(r"^Final Answer:\s*(.*)", text, re.M | re.S)
    if final and (not action or final.start() < action.start()):
        if not final.group(1).strip():
            raise ParseError("Final Answer is empty")
        return ("final", final.group(1).strip())
    if not action:
        raise ParseError("No 'Action:' or 'Final Answer:' line found")
    marker = re.search(r"^Action Input:\s*", text[action.end():], re.M)
    if not marker:
        raise ParseError("Missing 'Action Input:' line")
    raw = text[action.end() + marker.end():]
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    try:
        arguments, _ = json.JSONDecoder().raw_decode(raw)
    except json.JSONDecodeError as exc:
        raise ParseError(f"Action Input is not valid JSON: {exc.msg}")
    return ("action", action.group(1).strip(), arguments)


class ReActAgent:
    def __init__(self, llm, registry, reflection=True, max_iterations=8, max_retries=3):
        self.llm, self.registry = llm, registry
        self.reflection = reflection
        self.max_iterations, self.max_retries = max_iterations, max_retries

    def _ask(self, result, system, prompt):
        result.llm_calls += 1
        return self.llm.generate(system, prompt)

    def run(self, question: str) -> Result:
        result = Result()
        system = SYSTEM_PROMPT.format(tools=self.registry.describe())
        history = [f"Question: {question}"]
        retries = 0

        def record(kind, text):
            result.steps.append((kind, text))
            history.append(f"{kind}: {text}")
            log.info("%s: %s", kind, text)

        for _ in range(self.max_iterations):
            reply = self._ask(result, system, "\n".join(history))
            try:
                parsed = parse(reply)
            except ParseError as exc:
                history.append(reply)
                record("Observation", f"ERROR: {exc}. Follow the required format.")
                continue

            result.steps.append(("Model", reply.strip()))
            history.append(reply.strip())
            log.info("Model: %s", reply.strip())

            if parsed[0] == "final":
                answer = parsed[1]
                if self.reflection and retries < self.max_retries:
                    verdict = self._ask(result, VERIFY_SYSTEM,
                                        "\n".join(history)).strip()
                    if verdict.upper().startswith("RETRY"):
                        retries += 1
                        result.reflections += 1
                        record("Reflection", verdict)
                        continue
                result.answer, result.status = answer, "success"
                return result

            _, name, arguments = parsed
            try:
                record("Observation", self.registry.run(name, arguments))
            except ToolError as exc:
                result.tool_errors += 1
                record("Observation", f"ERROR: {exc}")
                if self.reflection:
                    if retries >= self.max_retries:
                        result.status = "retry_limit"
                        result.answer = f"I could not complete this. Last error: {exc}"
                        return result
                    retries += 1
                    result.reflections += 1
                    record("Reflection", self._ask(
                        result, REFLECT_SYSTEM, "\n".join(history)).strip())

        result.status = "max_iterations"
        result.answer = "Stopped: maximum number of iterations reached."
        return result
