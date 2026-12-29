"""Gemini client with retry and delay for free-tier rate limits."""
import logging
import os
import re
import time

from google import genai
from google.genai import errors, types

log = logging.getLogger(__name__)
DEFAULT_MODEL = "gemini-3.8-flash"
RETRYABLE = {429, 500, 503}


class LLMError(Exception):
    pass


class GeminiLLM:
    def __init__(self, client=None, model=None, max_retries=4, max_delay=60, sleep=time.sleep):
        if client is None:
            key = os.environ.get("GEMINI_API_KEY")
            if not key:
                raise LLMError("GEMINI_API_KEY is not set")
            client = genai.Client(api_key=key)
        self.client = client
        self.model = model or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
        self.max_retries, self.max_delay, self.sleep = max_retries, max_delay, sleep

    def generate(self, system: str, prompt: str) -> str:
        config = types.GenerateContentConfig(
            system_instruction=system,
            # Stop the model from inventing its own observations.
            stop_sequences=["\nObservation:"])
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model, contents=prompt, config=config)
                return response.text or ""
            except errors.APIError as exc:
                if exc.code not in RETRYABLE or attempt == self.max_retries:
                    raise LLMError(f"Gemini error {exc.code}: {exc.message}")
                suggested = re.search(r"retryDelay\W+(\d+)", str(exc))
                delay = int(suggested.group(1)) + 1 if suggested else 5 * 2 ** attempt
                delay = min(delay, self.max_delay)
                log.warning("Gemini %s, retrying in %ss", exc.code, delay)
                self.sleep(delay)
