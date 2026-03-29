from __future__ import annotations

import json
import logging
import re

from core.config import GEMINI_API_KEY


LOGGER = logging.getLogger(__name__)


class GeminiLLM:
    def __init__(self, model: str = "gemini-2.5-flash-lite"):
        try:
            from google import genai  # type: ignore
        except Exception as exc:
            raise ImportError("google-genai is required for GeminiLLM.") from exc

        if not GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY not found")

        self.client = genai.Client(api_key=GEMINI_API_KEY)
        self.model = model
        LOGGER.info("Gemini LLM initialized model=%s", model)

    def __call__(self, prompt: str) -> str:
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
            )
            text = getattr(response, "text", "") or ""
            cleaned = self._clean_output(text)
            return cleaned.strip()
        except Exception as exc:
            LOGGER.warning("Gemini LLM call failed: %s", exc)
            return json.dumps({"error": "LLM failed"})

    @staticmethod
    def _clean_output(text: str) -> str:
        if not text:
            return ""
        cleaned = text.strip()
        fenced_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL)
        if fenced_match:
            cleaned = fenced_match.group(1).strip()
        return cleaned
