"""Offline tests: a scripted fake LLM, so no API key or network is needed."""
from types import SimpleNamespace

import pytest
from google.genai import errors

from agent.core import ParseError, ReActAgent, parse
from agent.llm import GeminiLLM, LLMError
from agent.tools import ToolError, build_registry, calculator, flaky
from evaluate import CASES, fixed_fetch, is_correct


class FakeLLM:
    def __init__(self, *replies):
        self.replies = list(replies)

    def generate(self, system, prompt):
        return self.replies.pop(0)


def action(tool, args):
    return f"Thought: use it\nAction: {tool}\nAction Input: {args}"


FINAL = "Thought: done\nFinal Answer: 42"
RATE = action("exchange_rate", '{"base": "USD", "target": "PKR"}')


def test_calculator():
    assert calculator("2 + 3 * 4") == "14"


@pytest.mark.parametrize("bad", ["__import__('os')", "1/0", "2**100000", "abc", "(-8)**0.5", "2+"])
def test_calculator_rejects_bad_input(bad):
    with pytest.raises(ToolError):
        calculator(bad)


@pytest.mark.parametrize("name,args", [
    ("nope", {}), ("calculator", {"wrong": "1"}), ("calculator", {"expression": 5}),
    ("exchange_rate", {"base": "dollar", "target": "PKR"}),
    ("weather", {"city": "Atlantis"}),
])
def test_registry_validation(name, args):
    with pytest.raises(ToolError):
        build_registry(fixed_fetch).run(name, args)


def test_parse():
    assert parse(FINAL) == ("final", "42")
    assert parse(action("calculator", '{"expression": "1+1"}'))[1] == "calculator"
    with pytest.raises(ParseError):
        parse("Action: calculator\nAction Input: {oops")


def test_normal_run():
    llm = FakeLLM(action("calculator", '{"expression": "6*7"}'), FINAL, "OK")
    result = ReActAgent(llm, build_registry(fixed_fetch)).run("q")
    assert (result.status, result.answer) == ("success", "42")
    assert ("Observation", "42") in result.steps


def test_reflection_recovers_from_api_error():
    llm = FakeLLM(RATE, "Temporary error, retry.", RATE, FINAL, "OK")
    result = ReActAgent(llm, build_registry(flaky(fixed_fetch, 1))).run("q")
    assert result.status == "success"
    assert (result.tool_errors, result.reflections) == (1, 1)


def test_no_reflection_makes_no_extra_calls():
    llm = FakeLLM(RATE, FINAL)
    result = ReActAgent(llm, build_registry(flaky(fixed_fetch, 1)), reflection=False).run("q")
    assert (result.llm_calls, result.reflections) == (2, 0)


def test_verifier_can_reject_answer():
    llm = FakeLLM(FINAL, "RETRY: no evidence", FINAL, "OK")
    result = ReActAgent(llm, build_registry(fixed_fetch)).run("q")
    assert result.reflections == 1 and result.status == "success"


def test_retry_limit():
    llm = FakeLLM(RATE, "retry", RATE, "retry", RATE)
    agent = ReActAgent(llm, build_registry(flaky(fixed_fetch, 99)), max_retries=2)
    assert agent.run("q").status == "retry_limit"


def test_max_iterations():
    llm = FakeLLM(*["nonsense"] * 3)
    agent = ReActAgent(llm, build_registry(fixed_fetch), max_iterations=3)
    assert agent.run("q").status == "max_iterations"


def fake_client(codes):
    def generate_content(**kwargs):
        if codes:
            code = codes.pop(0)
            raise errors.APIError(code, {"error": {"message": "x"}})
        return SimpleNamespace(text="hi")
    return SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))


def test_rate_limit_retry():
    waits = []
    llm = GeminiLLM(client=fake_client([429, 429]), sleep=waits.append)
    assert llm.generate("s", "p") == "hi"
    assert waits == [5, 10]


def test_non_retryable_error():
    with pytest.raises(LLMError):
        GeminiLLM(client=fake_client([400]), sleep=lambda s: None).generate("s", "p")


def test_evaluation_checker():
    assert len(CASES) == 10
    assert is_correct("It is 70,000 PKR.", 70000, [])
    assert not is_correct("It is 7 PKR.", 70000, [])




def test_calculator_functions():
    assert calculator("sqrt(16)") == "4.0"
    assert calculator("abs(-5)") == "5"
    assert calculator("10 % 3") == "1"
def test_agent_recovers_from_invalid_model_response():
    llm = FakeLLM("Invalid response", FINAL, "OK")

    result = ReActAgent(
        llm,
        build_registry(fixed_fetch)
    ).run("q")

    assert result.status == "success"
    assert result.answer == "42"
    assert result.llm_calls == 3
    assert any(
        kind == "Observation" and "ERROR:" in message
        for kind, message in result.steps
    )