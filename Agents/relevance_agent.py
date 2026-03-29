from __future__ import annotations

import json
import logging
from typing import Any


LOGGER = logging.getLogger(__name__)


DEFAULT_RELEVANCE = {
    "is_relevant": False,
    "impact_level": "low",
    "impact_type": "other",
    "confidence": 0.0,
    "reason": "LLM relevance unavailable.",
}

ALLOWED_IMPACT_LEVELS = {"low", "medium", "high"}
ALLOWED_IMPACT_TYPES = {"earnings", "regulation", "management", "macro", "product", "other"}


class SimpleLLM:
    """
    Lightweight callable LLM wrapper over chat completion clients.
    """

    def __init__(self, client: Any, temperature: float = 0.2):
        self.client = client
        self.temperature = temperature

    def __call__(self, prompt: str) -> str:
        """
        Returns model text output as a string.
        Supports OpenAI-style clients and generic callable clients.
        """
        if hasattr(self.client, "chat") and hasattr(self.client.chat, "completions"):
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                temperature=self.temperature,
                messages=[
                    {"role": "system", "content": "You are a financial relevance classifier."},
                    {"role": "user", "content": prompt},
                ],
            )
            return response.choices[0].message.content or ""

        if callable(self.client):
            return str(self.client(prompt))

        raise TypeError("Unsupported LLM client. Provide OpenAI-like client or callable client.")


class RelevanceAgent:
    def __init__(self, llm, max_retries: int = 1, confidence_cap: float = 0.9):
        self.llm = llm
        self.max_retries = max(0, max_retries)
        self.confidence_cap = max(0.0, min(1.0, confidence_cap))

    def analyze(self, article, ticker: str) -> dict:
        title = getattr(article, "title", "")
        summary = getattr(article, "summary", "")
        LOGGER.debug(
            "Running relevance analysis for ticker=%s title=%s",
            ticker,
            (title or "")[:60],
        )
        prompt = self._build_prompt(
            ticker=ticker,
            title=title,
            summary=summary,
        )
        last_exception: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                raw_output = self.llm(prompt)
                return self._parse_response(raw_output)
            except Exception as exc:
                last_exception = exc
                LOGGER.warning(
                    "RelevanceAgent failed ticker=%s attempt=%s error=%s",
                    ticker,
                    attempt + 1,
                    exc,
                )
        fallback = dict(DEFAULT_RELEVANCE)
        fallback["reason"] = f"LLM call failed: {last_exception}"
        return fallback

    def _build_prompt(self, ticker: str, title: str, summary: str) -> str:
        return f"""
You are a professional financial analyst.

Determine whether the following news is relevant to the stock {ticker}.

IMPORTANT:
- Focus on financial impact, not just mention
- Consider earnings, regulation, management changes, macroeconomic factors, demand changes
- Ignore generic mentions or unrelated usage of the company name
- Would this news influence a reasonable investor's buy/sell decision?

News:
Title: {title}
Summary: {summary}

Return ONLY valid JSON:
{{
  "is_relevant": true/false,
  "impact_level": "low" | "medium" | "high",
  "impact_type": "earnings" | "regulation" | "management" | "macro" | "product" | "other",
  "confidence": float (0 to 1),
  "reason": "short explanation"
}}
"""

    def _parse_response(self, raw_output: str) -> dict:
        if not raw_output:
            fallback = dict(DEFAULT_RELEVANCE)
            fallback["reason"] = "Empty LLM response."
            return fallback

        payload: dict[str, Any] | None = None
        try:
            payload = json.loads(raw_output)
        except json.JSONDecodeError:
            start = raw_output.find("{")
            end = raw_output.rfind("}")
            if start >= 0 and end > start:
                try:
                    payload = json.loads(raw_output[start : end + 1])
                except json.JSONDecodeError:
                    payload = None

        if payload is None:
            LOGGER.warning("Failed to parse LLM relevance JSON: %s", raw_output)
            fallback = dict(DEFAULT_RELEVANCE)
            fallback["reason"] = "Failed to parse LLM JSON."
            return fallback

        is_relevant = bool(payload.get("is_relevant", False))
        impact_level = str(payload.get("impact_level", "low")).lower()
        impact_type = str(payload.get("impact_type", "other")).lower()
        reason = str(payload.get("reason", "")).strip() or "No reason provided."
        confidence_raw = payload.get("confidence", 0.0)
        try:
            confidence = float(confidence_raw)
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = max(0.0, min(self.confidence_cap, confidence))

        if impact_level not in ALLOWED_IMPACT_LEVELS:
            impact_level = "low"
        if impact_type not in ALLOWED_IMPACT_TYPES:
            impact_type = "other"

        return {
            "is_relevant": is_relevant,
            "impact_level": impact_level,
            "impact_type": impact_type,
            "confidence": confidence,
            "reason": reason,
        }
