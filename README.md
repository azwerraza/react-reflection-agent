# Custom ReAct & Reflection Engine

A ReAct agent written in pure Python (no agent framework), using Google Gemini
through the `google-genai` SDK. Flask is used only for the web page.

## Setup (Windows PowerShell)
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements-dev.txt
    $env:GEMINI_API_KEY="your-key"     # from https://aistudio.google.com

## Run
    pytest                                   # offline, no key needed
    python main.py "Convert 250 USD to PKR"  # command line, logs to agent.log
    python main.py "Weather in Lahore?" --fail-api 1
    python app.py                            # web app at http://127.0.0.1:5000
    python evaluate.py                       # with vs without reflection

The model defaults to `gemini-3.8-flash`; change it with the `GEMINI_MODEL` variable.

## Deploy on Vercel
1. Push this folder to a GitHub repository.
2. On vercel.com: Add New Project, import the repository.
3. Add the environment variable `GEMINI_API_KEY`, then Deploy.

Anyone with the link uses your free quota. Never commit the key.

## Calculator
Supports + - * / // % **, sqrt, log, log10, abs and round.

## How it works
    question -> LLM -> parse -> tool -> Observation -> LLM -> ... -> Final Answer
                                 | error                          |
                                 +-> Reflection (diagnose)        +-> Verify answer

| File | Role |
|---|---|
| `agent/core.py` | Control loop, parser, reflection, iteration and retry limits |
| `agent/tools.py` | Registry, input validation, safe calculator, APIs, fault injection |
| `agent/llm.py` | Gemini client and rate-limit retry |
| `evaluate.py` | 10 queries, both modes |

**Reflection** does two things: after a failed tool call a second prompt diagnoses
the error, and before accepting a final answer a verifier checks it against the
observations. Both share a limit of 3 retries. Without reflection, the agent still
sees error messages, so the comparison measures only the extra reflection step.

**APIs:** Open-Meteo (weather) and open.er-api.com (exchange rates), no keys needed.

## Evaluation
Fixed API data and injected failures make both modes face the same conditions.
Results are written to `evaluation_results.csv`. Use `--runs 3` (after deleting
`evaluation_results.json`, or to add repeats) since LLM outputs vary.

Limitations: 10 queries is a small sample; answers are checked by matching the
expected number or keywords; the verifier is the same model as the agent, so it
can miss its own mistakes; reflection costs extra API calls.

### Results (`gemini-3.5-flash-lite`, 1 run per query)

| Mode | Correct | LLM calls per query |
|---|---|---|
| Without reflection | 8/10 | 2.6 |
| With reflection | 9/10 | 4.9 |

Reflection fixed one case, `api_once` (one injected API failure): without it the
agent gave up, with it the agent retried and answered correctly. `api_twice` (two
injected failures) failed in both modes. The other 8 queries were correct in both
modes. The cost was about 1.9 times as many LLM calls (49 against 26 in total).
With one run per query, a one-case difference is weak evidence, not proof that
reflection is generally better.

## Team Members
- azwerraza: Initial implementation; agent core, LLM and tools
- Mahnoor237: Tests; improvements to web app, UI and CLI; README
- muniza332: Evaluation and documentation updates

