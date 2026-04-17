"""
llm_client.py - OpenAI-compatible LLM interaction with rate-limit handling.
"""

import os
import time
import logging
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a helpful assistant that analyses product reviews. "
    "When given a review or product description, respond with a concise JSON object "
    "containing exactly these keys:\n"
    "  - sentiment: one of 'positive', 'negative', 'neutral', or 'mixed'\n"
    "  - score: a sentiment confidence score from 0.0 to 1.0\n"
    "  - summary: a 1-3 sentence summary of the key points\n"
    "  - keywords: a list of up to 5 important keywords or phrases\n"
    "Return ONLY the JSON object, no markdown fences, no extra text."
)

USER_TEMPLATE = "Review text:\n\n{text}"


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class LLMClient:
    """
    Thin wrapper around the OpenAI Python client.
    Handles:
    - Configurable model and API base URL (works with OpenAI, Together, Ollama, etc.)
    - Automatic retries with exponential back-off on rate-limit / transient errors
    - Per-request timeout
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: str = "gpt-3.5-turbo",
        max_retries: int = 4,
        initial_backoff: float = 1.0,
        request_timeout: float = 30.0,
    ):
        try:
            from openai import OpenAI, RateLimitError, APIStatusError, APIConnectionError, APITimeoutError
            self._RateLimitError = RateLimitError
            self._APIStatusError = APIStatusError
            self._APIConnectionError = APIConnectionError
            self._APITimeoutError = APITimeoutError
        except ImportError as e:
            raise ImportError("openai package is required. Install it with: pip install openai") from e

        self.model = model
        self.max_retries = max_retries
        self.initial_backoff = initial_backoff
        self.request_timeout = request_timeout

        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ValueError(
                "No API key found. Set the OPENAI_API_KEY environment variable "
                "or pass api_key= to LLMClient()."
            )

        kwargs = {"api_key": key, "timeout": request_timeout}
        if base_url:
            kwargs["base_url"] = base_url
        elif os.environ.get("OPENAI_BASE_URL"):
            kwargs["base_url"] = os.environ["OPENAI_BASE_URL"]

        self._client = OpenAI(**kwargs)
        logger.info(f"LLMClient initialised (model={self.model})")

    def analyse(self, text: str) -> dict:
        """
        Send a review chunk to the LLM and return a parsed dict with:
        sentiment, score, summary, keywords.
        Falls back gracefully on parse error.
        """
        import json

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(text=text[:4000])},
        ]

        raw = self._chat_with_retry(messages)
        return self._parse_response(raw)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _chat_with_retry(self, messages: list) -> str:
        backoff = self.initial_backoff
        last_exc = None

        for attempt in range(1, self.max_retries + 1):
            try:
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.2,
                    max_tokens=300,
                )
                return response.choices[0].message.content or ""

            except self._RateLimitError as e:
                logger.warning(f"Rate limit hit (attempt {attempt}/{self.max_retries}). Sleeping {backoff:.1f}s.")
                last_exc = e
                # Honour Retry-After header when present
                retry_after = getattr(e, "retry_after", None) or backoff
                time.sleep(float(retry_after))
                backoff = min(backoff * 2 + 1, 60)

            except self._APITimeoutError as e:
                logger.warning(f"Request timeout (attempt {attempt}/{self.max_retries}).")
                last_exc = e
                time.sleep(backoff)
                backoff = min(backoff * 2, 30)

            except self._APIConnectionError as e:
                logger.warning(f"Connection error (attempt {attempt}/{self.max_retries}): {e}")
                last_exc = e
                time.sleep(backoff)
                backoff = min(backoff * 2, 30)

            except self._APIStatusError as e:
                if e.status_code in (500, 502, 503, 529):
                    logger.warning(f"Server error {e.status_code} (attempt {attempt}/{self.max_retries}).")
                    last_exc = e
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 30)
                else:
                    raise  # 400/401/404 etc. – don't retry

        raise RuntimeError(f"LLM request failed after {self.max_retries} attempts.") from last_exc

    def _parse_response(self, raw: str) -> dict:
        import json
        import re

        # Strip markdown fences if model ignored instructions
        clean = re.sub(r"```(?:json)?|```", "", raw).strip()

        try:
            data = json.loads(clean)
            # Ensure all expected keys exist with defaults
            return {
                "sentiment": str(data.get("sentiment", "unknown")),
                "score": float(data.get("score", 0.0)),
                "summary": str(data.get("summary", "")),
                "keywords": list(data.get("keywords", [])),
                "raw_response": raw,
                "parse_error": None,
            }
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"Could not parse LLM JSON response: {e}")
            return {
                "sentiment": "unknown",
                "score": 0.0,
                "summary": raw[:500],
                "keywords": [],
                "raw_response": raw,
                "parse_error": str(e),
            }
