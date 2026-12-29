"""Small web interface (Flask), deployable on Vercel."""
import logging
import os

from flask import Flask, render_template, request

from agent.core import ReActAgent
from agent.llm import GeminiLLM, LLMError
from agent.tools import build_registry, fetch_json, flaky

logging.basicConfig(level=logging.INFO)
app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def index():
    question, reflection, fail, result, error = "", True, False, None, None
    if request.method == "POST":
        question = request.form.get("question", "").strip()
        reflection = "reflection" in request.form
        fail = "fail" in request.form
        if not question or len(question) > 300:
            error = "Enter a question of 1 to 300 characters."
        else:
            try:
                agent = ReActAgent(GeminiLLM(max_retries=2, max_delay=10),
                                   build_registry(flaky(fetch_json, int(fail))),
                                   reflection=reflection, max_iterations=6)
                result = agent.run(question)
            except LLMError as exc:
                logging.error(exc)
                error = str(exc)
    return render_template("index.html", question=question, reflection=reflection,
                           fail=fail, result=result, error=error)


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
