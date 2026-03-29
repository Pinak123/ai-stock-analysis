from __future__ import annotations

from datetime import datetime, timezone
import logging
from typing import Any

from Agents.fundamental_agent import FundamentalAgent
from Agents.news_fetch_agent import NewsFetchAgent, NewsFetchRequest, NewsArticle
from Agents.relevance_agent import RelevanceAgent
from Agents.signal_agent import SignalAgent
from Agents.synthesis_agent import SynthesisAgent
from Agents.technical_agent import TechnicalAgent
from core.llm import GeminiLLM


LOGGER = logging.getLogger(__name__)

MAX_LLM_CALLS = 3
LLM_MIN_RELEVANCE_TRIGGER = 1.5


def run_full_pipeline(ticker: str) -> dict:
    ticker = (ticker or "").strip().upper()
    LOGGER.info("Pipeline started ticker=%s", ticker)

    ranked_articles: list[NewsArticle] = []
    raw_articles: list[NewsArticle] = []
    synthesis_articles: list[NewsArticle] = []
    fundamental_result = _neutral_result("fundamental", "Fundamental stage not run.")
    technical_result = _neutral_result("technical", "Technical stage not run.")
    final_decision = {
        "final_signal": "hold",
        "confidence": 0.0,
        "reasoning": "Pipeline did not complete synthesis.",
    }
    llm_calls_used = 0
    llm_calls_skipped = 0
    errors: list[dict[str, str]] = []

    # STEP 1: News fetch
    try:
        news_agent = NewsFetchAgent()
        news_output = news_agent.run(
            NewsFetchRequest(
                tickers=[ticker],
                max_articles_per_ticker=20,
                use_llm_relevance=False,  # dedicated relevance pass is done below
            )
        )
        ticker_output = news_output.ticker_news.get(ticker)
        if ticker_output is not None:
            ranked_articles = list(ticker_output.ranked_articles)
            raw_articles = list(ticker_output.raw_articles)
        LOGGER.info(
            "News stage done ticker=%s raw_articles=%s ranked_articles=%s",
            ticker,
            len(raw_articles),
            len(ranked_articles),
        )
    except Exception as exc:
        LOGGER.exception("News stage failed ticker=%s error=%s", ticker, exc)
        errors.append({"stage": "news", "error": str(exc)})

    # STEP 2: Relevance + Signal pass on top-N ranked articles
    try:
        relevance_agent = _build_relevance_agent()
        signal_agent = SignalAgent()
        top_articles_for_llm = _select_articles_for_llm(
            ranked_articles, limit=MAX_LLM_CALLS
        )
        llm_target_ids = {id(article) for article in top_articles_for_llm}
        LOGGER.info(
            "Relevance/signal stage ticker=%s llm_candidates=%s total_ranked=%s",
            ticker,
            len(top_articles_for_llm),
            len(ranked_articles),
        )

        processed = 0
        for article in ranked_articles:
            should_call_llm = relevance_agent is not None and id(article) in llm_target_ids
            if should_call_llm:
                relevance = relevance_agent.analyze(article, ticker)
                article.is_relevant = bool(relevance.get("is_relevant", article.is_relevant))
                article.impact_level = str(relevance.get("impact_level", article.impact_level))
                article.impact_type = str(relevance.get("impact_type", article.impact_type))
                article.relevance_confidence = float(
                    relevance.get("confidence", article.relevance_confidence)
                )
                article.relevance_reason = str(
                    relevance.get("reason", article.relevance_reason)
                )
                llm_calls_used += 1
            else:
                article.is_relevant = False
                article.impact_level = "low"
                article.relevance_confidence = 0.0
                article.relevance_reason = "Skipped LLM (cost optimization)"
                llm_calls_skipped += 1

            signal = signal_agent.analyze(article)
            article.signal = str(signal.get("signal", article.signal))
            article.signal_strength = float(signal.get("strength", article.signal_strength))
            article.signal_reason = str(signal.get("reason", article.signal_reason))
            processed += 1

        # Future optimization: batch multiple articles in a single LLM call.
        LOGGER.info(
            "Relevance/signal stage completed ticker=%s processed_articles=%s llm_calls_used=%s llm_calls_skipped=%s",
            ticker,
            processed,
            llm_calls_used,
            llm_calls_skipped,
        )
        synthesis_articles = _filter_news_articles_for_synthesis(ranked_articles)
    except Exception as exc:
        LOGGER.exception("Relevance/signal stage failed ticker=%s error=%s", ticker, exc)
        errors.append({"stage": "relevance_signal", "error": str(exc)})
        llm_calls_skipped = len(ranked_articles)
        synthesis_articles = _filter_news_articles_for_synthesis(ranked_articles)

    # STEP 3: Fundamentals
    try:
        fundamental_agent = FundamentalAgent()
        fundamental_result = fundamental_agent.analyze(ticker)
        LOGGER.info("Fundamental stage done ticker=%s", ticker)
    except Exception as exc:
        LOGGER.exception("Fundamental stage failed ticker=%s error=%s", ticker, exc)
        errors.append({"stage": "fundamental", "error": str(exc)})
        fundamental_result = _neutral_result("fundamental", f"Fundamental failed: {exc}")

    # STEP 4: Technicals
    try:
        technical_agent = TechnicalAgent()
        technical_result = technical_agent.analyze(ticker)
        LOGGER.info("Technical stage done ticker=%s", ticker)
    except Exception as exc:
        LOGGER.exception("Technical stage failed ticker=%s error=%s", ticker, exc)
        errors.append({"stage": "technical", "error": str(exc)})
        technical_result = _neutral_result("technical", f"Technical failed: {exc}")

    # STEP 5: Synthesis
    try:
        synthesis_agent = SynthesisAgent()
        final_decision = synthesis_agent.analyze(
            news_articles=synthesis_articles,
            fundamental_result=fundamental_result,
            technical_result=technical_result,
        )
        LOGGER.info(
            "Synthesis stage done ticker=%s signal=%s confidence=%.4f",
            ticker,
            final_decision.get("final_signal", "hold"),
            float(final_decision.get("confidence", 0.0)),
        )
    except Exception as exc:
        LOGGER.exception("Synthesis stage failed ticker=%s error=%s", ticker, exc)
        errors.append({"stage": "synthesis", "error": str(exc)})

    result = {
        "ticker": ticker,
        "news": [article.to_dict() for article in ranked_articles],
        "news_debug": {
            "total_articles": len(ranked_articles),
            "used_articles": len(synthesis_articles),
            "dropped_articles": max(0, len(ranked_articles) - len(synthesis_articles)),
        },
        "llm_debug": {
            "llm_calls_used": llm_calls_used,
            "llm_calls_skipped": llm_calls_skipped,
        },
        "fundamental": fundamental_result,
        "technical": technical_result,
        "final_decision": final_decision,
    }
    if errors:
        result["errors"] = errors
    LOGGER.info("Pipeline finished ticker=%s errors=%s", ticker, len(errors))
    return result


def _top_n_articles_for_relevance(articles: list[NewsArticle], limit: int) -> list[NewsArticle]:
    limit = max(0, limit)
    ranked = sorted(
        articles,
        key=lambda a: (
            a.relevance_score,
            a.published_at or datetime.min.replace(tzinfo=timezone.utc),
        ),
        reverse=True,
    )
    return ranked[:limit]


def _select_articles_for_llm(articles: list[NewsArticle], limit: int) -> list[NewsArticle]:
    ranked = _top_n_articles_for_relevance(articles, limit=max(0, len(articles)))
    triggered = [
        article
        for article in ranked
        if article.relevance_score >= LLM_MIN_RELEVANCE_TRIGGER or bool(article.matched_terms)
    ]
    selected = triggered[: max(0, limit)]
    if selected:
        return selected
    return ranked[: max(0, limit)]


def _filter_news_articles_for_synthesis(articles: list[NewsArticle]) -> list[NewsArticle]:
    filtered_articles = [
        article
        for article in articles
        if bool(getattr(article, "is_relevant", False))
        and str(getattr(article, "impact_level", "low")).lower() in {"medium", "high"}
    ]
    if filtered_articles:
        return filtered_articles

    # Fallback: use top 2 by relevance confidence.
    ranked_fallback = sorted(
        articles,
        key=lambda article: (
            float(getattr(article, "relevance_confidence", 0.0) or 0.0),
            float(getattr(article, "relevance_score", 0.0) or 0.0),
            article.published_at or datetime.min.replace(tzinfo=timezone.utc),
        ),
        reverse=True,
    )
    return ranked_fallback[:2]


def _build_relevance_agent() -> RelevanceAgent | None:
    """
    Best-effort relevance agent initialization.
    Returns None when LLM client is not configured.
    """
    try:
        llm = GeminiLLM()
        return RelevanceAgent(llm)
    except ValueError as exc:
        LOGGER.info("Gemini config unavailable; skipping RelevanceAgent. reason=%s", exc)
        return None
    except Exception as exc:
        LOGGER.warning("Could not initialize Gemini RelevanceAgent: %s", exc)
        return None


def _neutral_result(kind: str, reason: str) -> dict[str, Any]:
    if kind == "fundamental":
        return {
            "signal": "neutral",
            "strength": 0.0,
            "metrics": {
                "pe_ratio": None,
                "revenue_growth": None,
                "profit_margin": None,
                "eps": None,
            },
            "reason": reason,
        }
    return {
        "signal": "neutral",
        "strength": 0.0,
        "indicators": {
            "rsi_14": None,
            "ma_50": None,
            "latest_close": None,
            "trend_direction": "neutral",
        },
        "reason": reason,
    }
