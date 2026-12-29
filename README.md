# Custom ReAct & Reflection Engine

A ReAct agent written in pure Python (no agent framework), using Google Gemini
through the `google-genai` SDK. Flask is used only for the web page.

## Setup (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
$env:GEMINI_API_KEY="your-key"  # from https://aistudio.google.com
```

## Run
```powershell
pytest
python main.py "Convert 250 USD to PKR"
python main.py "Weather in Lahore?" --fail-api 1
python app.py
python evaluate.py
```
The web app runs at http://127.0.0.1:5000. The model defaults to `gemini-3.8-flash`; change it with `GEMINI_MODEL`.

## Deploy on Vercel
1. Import this GitHub repository into Vercel.
2. Add `GEMINI_API_KEY` as an environment variable.
3. Deploy. Never commit the API key. Anyone using the public app will consume the configured API quota.

## Architecture
```
question -> LLM -> parse -> tool -> Observation -> LLM -> ... -> Final Answer
                            | error                          |
                            +-> Reflection (diagnose)        +-> Verify answer
```
- `agent/core.py`: ReAct loop, parser, reflection, iteration and retry limits.
- `agent/tools.py`: Tool registry, input validation, safe calculator, live APIs and fault injection.
- `agent/llm.py`: Gemini client and rate-limit retry.
- `app.py` and `templates/index.html`: Flask web interface.
- `evaluate.py`: comparison of 10 test questions with reflection enabled and disabled.

Reflection diagnoses tool-call failures and verifies final answers against the question and tool observations. The retry limit is shared.

**APIs:** Open-Meteo for weather and open.er-api.com for exchange rates; no API keys are needed for these APIs.

## Evaluation
The evaluation uses fixed API responses and injected failures so both modes face the same conditions. Results are saved to CSV and JSON. Use `python evaluate.py --runs 3` for repeated trials (remove or back up the existing results JSON first if you want a fresh run).

The included one-run sample reported 8/10 correct without reflection and 9/10 with reflection, while average LLM calls rose from 2.6 to 4.9 per query. This is a small sample: answer checking uses expected numbers or keywords, the verifier is the same model as the agent, and the observed one-case difference is not proof that reflection is generally better.

## Security
Set `GEMINI_API_KEY` in your environment or a local `.env` file. The `.env`, virtual environment, Python caches and logs are excluded by `.gitignore`. Do not publish credentials.
