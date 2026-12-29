"""Command line entry point for the ReAct + Reflection agent."""
import argparse
import logging
from agent.core import ReActAgent
from agent.llm import GeminiLLM, LLMError
from agent.tools import build_registry, fetch_json, flaky

def main():
    args = argparse.ArgumentParser(description="ReAct + Reflection agent")
    args.add_argument("question")
    args.add_argument("--no-reflection", action="store_true")
    args.add_argument("--fail-api", type=int, default=0, help="simulate N API failures")
    options = args.parse_args()
    logging.basicConfig(level=logging.INFO, filename="agent.log",
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        agent = ReActAgent(GeminiLLM(), build_registry(flaky(fetch_json, options.fail_api)),
                           reflection=not options.no_reflection)
        result = agent.run(options.question)
    except LLMError as exc:
        raise SystemExit(str(exc))
    for kind, text in result.steps:
        print(f"[{kind}] {text}\n")
    print(f"ANSWER ({result.status}): {result.answer}")

if __name__ == "__main__":
    main()