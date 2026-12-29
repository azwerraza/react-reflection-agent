"""Compare success rates with and without reflection on 10 multi-step queries.

API responses are fixed (below) so that expected answers are known and both modes
see the same data and the same injected failures. The LLM is the real Gemini.
Progress is saved, so run it again if you hit the daily free-tier limit.
"""
import argparse
import csv
import json
import logging
import os
import re

from agent.core import ReActAgent
from agent.llm import GeminiLLM, LLMError
from agent.tools import ToolError, build_registry, flaky

RATES = {"USD": {"PKR": 280.0, "EUR": 0.9, "GBP": 0.8},
         "EUR": {"PKR": 310.0, "USD": 1.11}}
CITIES = {"lahore": (31.5, 74.3, 20.0), "karachi": (24.9, 67.0, 26.0),
          "london": (51.5, -0.1, 8.0)}


def fixed_fetch(url, params):
    if "geocoding" in url:
        city = params["name"].strip().lower()
        if city not in CITIES:
            return {}
        lat, lon, _ = CITIES[city]
        return {"results": [{"name": city.title(), "latitude": lat, "longitude": lon}]}
    if "forecast" in url:
        temp = next(t for lat, _, t in CITIES.values() if lat == params["latitude"])
        return {"current": {"temperature_2m": temp, "wind_speed_10m": 10.0}}
    base = url.rsplit("/", 1)[1]
    if base not in RATES:
        raise ToolError("API returned HTTP 404")
    return {"result": "success", "rates": RATES[base]}


# (id, question, expected number or None, expected words, injected API failures)
CASES = [
    ("math", "What is 17% of 2450, plus 389?", 805.5, [], 0),
    ("currency", "Convert 250 USD to PKR.", 70000, [], 0),
    ("weather_math", "What is the temperature in Lahore in Fahrenheit?", 68, [], 0),
    ("compare", "How many degrees warmer is Karachi than London right now?", 18, [], 0),
    ("api_once", "Convert 80 EUR to PKR.", 24800, [], 1),
    ("api_twice", "What is the temperature in Karachi multiplied by 3?", 78, [], 2),
    ("api_down", "What is the current USD to EUR rate?", None,
     ["unavailable", "could not", "couldn't", "unable", "cannot"], 99),
    ("bad_city", "Temperature in Lahor City District, Pakistan, plus 5?", 25, [], 0),
    ("bad_code", "Convert 10 dollars to Pakistani rupees, then divide by 7.", 400, [], 0),
    ("div_zero", "What is 100 divided by (5 - 5)?", None,
     ["undefined", "divide by zero", "division by zero", "cannot", "not possible"], 0),
]


def is_correct(answer, number, words):
    text = (answer or "").lower().replace(",", "")
    if number is None:
        return any(w in text for w in words)
    return any(abs(float(n) - number) <= 0.01 for n in re.findall(r"-?\d+(?:\.\d+)?", text))


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--runs", type=int, default=1, help="repeats per query")
    options = args.parse_args()
    logging.basicConfig(level=logging.INFO, filename="evaluation.log")
    path = "evaluation_results.json"
    done = json.load(open(path)) if os.path.exists(path) else {}
    llm = GeminiLLM()

    for run in range(options.runs):
        for case_id, question, number, words, failures in CASES:
            for reflection in (False, True):
                key = f"{llm.model}|{run}|{case_id}|{int(reflection)}"
                if key in done:
                    continue
                agent = ReActAgent(llm, build_registry(flaky(fixed_fetch, failures)),
                                   reflection=reflection)
                try:
                    result = agent.run(question)
                except LLMError as exc:
                    print(f"Stopped: {exc}\nRun again later to resume.")
                    return report(done, llm.model)
                done[key] = {
                    "case": case_id, "reflection": reflection, "answer": result.answer,
                    "status": result.status, "llm_calls": result.llm_calls,
                    "correct": result.status != "max_iterations"
                    and is_correct(result.answer, number, words),
                }
                with open(path, "w") as f:
                    json.dump(done, f, indent=2)
                print(f"{case_id:13} reflection={reflection!s:5} correct={done[key]['correct']}")
    report(done, llm.model)


def report(done, model):
    rows = [v for k, v in done.items() if k.startswith(model + "|")]
    if not rows:
        return
    with open("evaluation_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nModel: {model}")
    for reflection in (False, True):
        group = [r for r in rows if r["reflection"] == reflection]
        if group:
            passed = sum(r["correct"] for r in group)
            calls = sum(r["llm_calls"] for r in group) / len(group)
            print(f"Reflection {'ON ' if reflection else 'OFF'}: {passed}/{len(group)} correct, "
                  f"{calls:.1f} LLM calls per query")


if __name__ == "__main__":
    main()
