from __future__ import annotations

import logging
from typing import Any


LOGGER = logging.getLogger(__name__)


SIGNAL_TO_NUMERIC = {
    "bullish": 1.0,
    "neutral": 0.0,
    "bearish": -1.0,
}

WEIGHTS = {
    "news": 0.2,
    "fundamental": 0.4,
    "technical": 0.4,
}


class SynthesisAgent:
    """
    Combines news, fundamentals, and technicals into final investment decision.
    """

    def analyze(
        self,
        news_articles: list[Any],
        fundamental_result: dict,
        technical_result: dict,
    ) -> dict:
        news_agg = self._aggregate_news_signals(news_articles)
        news_direction = str(news_agg["direction"])
        news_strength = self._clamp01(self._safe_float(news_agg["strength"]))
        news_score = self._safe_float(news_agg["score"])
        used_news_count = int(news_agg["used_articles"])
        fundamental_signal = self._normalize_signal(fundamental_result.get("signal"))
        technical_signal = self._normalize_signal(technical_result.get("signal"))

        fundamental_strength = self._clamp01(
            self._safe_float(fundamental_result.get("strength", 0.0))
        )
        technical_strength = self._clamp01(
            self._safe_float(technical_result.get("strength", 0.0))
        )

        fundamental_score = SIGNAL_TO_NUMERIC[fundamental_signal] * fundamental_strength
        technical_score = SIGNAL_TO_NUMERIC[technical_signal] * technical_strength

        final_score = (
            news_score * WEIGHTS["news"]
            + fundamental_score * WEIGHTS["fundamental"]
            + technical_score * WEIGHTS["technical"]
        )
        counts = self._direction_counts(
            news_direction=news_direction,
            fundamental_signal=fundamental_signal,
            technical_signal=technical_signal,
        )
        signal_alignment = self._alignment_label(counts)

        if final_score > 0.3:
            final_signal = "buy"
        elif final_score < -0.3:
            final_signal = "sell"
        else:
            final_signal = "hold"

        confidence = self._compute_confidence(
            news_strength=news_strength,
            fundamental_strength=fundamental_strength,
            technical_strength=technical_strength,
            signal_alignment=signal_alignment,
            final_signal=final_signal,
        )
        dominant_factor = self._dominant_factor(
            news_score=news_score,
            fundamental_score=fundamental_score,
            technical_score=technical_score,
        )
        reasoning = self._build_reasoning(
            news_direction=news_direction,
            news_score=news_score,
            news_strength=news_strength,
            fundamental_signal=fundamental_signal,
            fundamental_strength=fundamental_strength,
            technical_signal=technical_signal,
            technical_strength=technical_strength,
            final_signal=final_signal,
            signal_alignment=signal_alignment,
            dominant_factor=dominant_factor,
        )
        factors = self._build_factors(
            news_articles=news_articles,
            fundamental_result=fundamental_result,
            technical_result=technical_result,
        )
        key_insight = self.generate_insight(
            fundamental=fundamental_result,
            technical=technical_result,
            news=news_articles,
            final_decision={
                "signal": final_signal,
                "alignment": signal_alignment,
                "dominant_factor": dominant_factor,
            },
        )
        signal_color = self._signal_color(final_signal)

        LOGGER.info(
            "Synthesis intermediate scores news=%.4f fundamental=%.4f technical=%.4f weighted=%.4f",
            news_score,
            fundamental_score,
            technical_score,
            final_score,
        )
        LOGGER.info(
            "Synthesis final decision signal=%s confidence=%.4f alignment=%s dominant=%s",
            final_signal,
            confidence,
            signal_alignment,
            dominant_factor,
        )

        return {
            "signal": final_signal,
            "final_signal": final_signal,
            "confidence": confidence,
            "reasoning": reasoning,
            "signal_alignment": signal_alignment,
            "dominant_factor": dominant_factor,
            "signal_color": signal_color,
            "summary": {
                "decision": self._decision_label(final_signal),
                "confidence": confidence,
                "key_insight": key_insight,
            },
            "factors": factors,
            "scores": {
                "news": news_score,
                "fundamental": fundamental_score,
                "technical": technical_score,
            },
            "components": {
                "news": {
                    "direction": news_direction,
                    "avg_strength": news_strength,
                    "score": news_score,
                    "used_articles": used_news_count,
                },
                "fundamental": {
                    "signal": fundamental_signal,
                    "strength": fundamental_strength,
                    "score": fundamental_score,
                },
                "technical": {
                    "signal": technical_signal,
                    "strength": technical_strength,
                    "score": technical_score,
                },
                "final_score": final_score,
                "signal_counts": counts,
                "weights": dict(WEIGHTS),
            },
        }

    def _aggregate_news_signals(self, articles: list[Any]) -> dict[str, Any]:
        direction_map = {
            "bullish": 1.0,
            "neutral": 0.0,
            "bearish": -1.0,
        }
        total_weight = 0.0
        weighted_score = 0.0

        for article in articles:
            direction = direction_map.get(
                self._normalize_signal(getattr(article, "signal", "neutral")), 0.0
            )
            signal_strength = self._clamp01(
                self._safe_float(getattr(article, "signal_strength", 0.0))
            )
            relevance_confidence = self._clamp01(
                self._safe_float(getattr(article, "relevance_confidence", 0.0))
            )
            weight = signal_strength * max(relevance_confidence, 0.1)

            weighted_score += direction * weight
            total_weight += weight

        if total_weight == 0:
            return {
                "score": 0.0,
                "strength": 0.0,
                "direction": "neutral",
                "used_articles": len(articles),
            }

        final_score = weighted_score / total_weight
        if final_score > 0.2:
            direction = "bullish"
        elif final_score < -0.2:
            direction = "bearish"
        else:
            direction = "neutral"

        return {
            "score": final_score,
            "strength": total_weight,
            "direction": direction,
            "used_articles": len(articles),
        }

    def _decide_signal(
        self,
        news_direction: str,
        news_score: float,
        news_strength: float,
        fundamental_signal: str,
        fundamental_strength: float,
        technical_signal: str,
        technical_strength: float,
    ) -> str:
        fundamentals_strong = fundamental_signal == "bullish" and fundamental_strength >= 0.6
        technical_strong_bear = technical_signal == "bearish" and technical_strength >= 0.55
        news_strong_negative = news_direction == "bearish" and news_strength >= 0.6

        # CASE 1: strong bullish alignment
        if (
            fundamental_signal == "bullish"
            and technical_signal == "bullish"
            and news_score >= -0.05
        ):
            return "buy"

        # CASE 2: strong bearish alignment
        if fundamental_signal == "bearish" and technical_signal == "bearish":
            return "sell"

        # CASE 3: fundamentals bullish but technical bearish
        if fundamental_signal == "bullish" and technical_signal == "bearish":
            return "hold"

        # CASE 4: technical bullish but fundamentals weak
        if technical_signal == "bullish" and fundamental_signal in {"neutral", "bearish"}:
            return "speculative_buy"

        # CASE 5: strongly negative news vs strong fundamentals
        if fundamentals_strong and news_strong_negative:
            return "hold"

        # CASE 6: neutral/weak setup
        if (
            fundamental_signal == "neutral"
            and technical_signal == "neutral"
            and news_direction == "neutral"
        ):
            return "hold"

        # Fallback to weighted tendency
        fallback_score = (
            news_score * WEIGHTS["news"]
            + SIGNAL_TO_NUMERIC[fundamental_signal] * fundamental_strength * WEIGHTS["fundamental"]
            + SIGNAL_TO_NUMERIC[technical_signal] * technical_strength * WEIGHTS["technical"]
        )
        if fallback_score > 0.3:
            return "buy"
        if fallback_score < -0.3:
            return "sell"
        if technical_signal == "bullish" and not technical_strong_bear:
            return "speculative_buy"
        return "hold"

    def _compute_confidence(
        self,
        news_strength: float,
        fundamental_strength: float,
        technical_strength: float,
        signal_alignment: str,
        final_signal: str,
    ) -> float:
        confidence = (
            fundamental_strength * 0.4
            + technical_strength * 0.3
            + news_strength * 0.3
        )
        if signal_alignment == "aligned":
            confidence += 0.12
        elif signal_alignment == "conflicting":
            confidence -= 0.15
        if final_signal == "speculative_buy":
            confidence = min(confidence, 0.62)
        if final_signal == "hold":
            confidence *= 0.88
        return self._clamp01(confidence)

    def _dominant_factor(
        self,
        news_score: float,
        fundamental_score: float,
        technical_score: float,
    ) -> str:
        contributions = {
            "news": abs(news_score) * WEIGHTS["news"],
            "fundamental": abs(fundamental_score) * WEIGHTS["fundamental"],
            "technical": abs(technical_score) * WEIGHTS["technical"],
        }
        return max(contributions, key=contributions.get)

    @staticmethod
    def _direction_counts(
        news_direction: str, fundamental_signal: str, technical_signal: str
    ) -> dict[str, int]:
        counts = {"bullish": 0, "bearish": 0, "neutral": 0}
        for signal in (news_direction, fundamental_signal, technical_signal):
            counts[signal] = counts.get(signal, 0) + 1
        return counts

    @staticmethod
    def _alignment_label(counts: dict[str, int]) -> str:
        bullish_count = counts.get("bullish", 0)
        bearish_count = counts.get("bearish", 0)
        neutral_count = counts.get("neutral", 0)
        if bullish_count == 3 or bearish_count == 3 or (bullish_count == 2 and bearish_count == 0) or (bearish_count == 2 and bullish_count == 0):
            return "aligned"
        if bullish_count > 0 and bearish_count > 0:
            return "conflicting"
        if neutral_count >= 2:
            return "mixed"
        return "mixed"

    def _build_reasoning(
        self,
        news_direction: str,
        news_score: float,
        news_strength: float,
        fundamental_signal: str,
        fundamental_strength: float,
        technical_signal: str,
        technical_strength: float,
        final_signal: str,
        signal_alignment: str,
        dominant_factor: str,
    ) -> str:
        if final_signal == "buy":
            return (
                "Fundamental and technical trends align positively, with supportive or neutral "
                f"news flow. Dominant factor is {dominant_factor}; alignment={signal_alignment}."
            )
        if final_signal == "sell":
            return (
                "Fundamental weakness and technical downside align, while news does not offset "
                f"the risk. Dominant factor is {dominant_factor}; alignment={signal_alignment}."
            )
        if final_signal == "speculative_buy":
            return (
                "Technical momentum is positive but fundamentals are not fully supportive. "
                "This is a speculative setup with lower conviction."
            )
        if fundamental_signal == "bullish" and technical_signal == "bearish":
            return (
                "Strong fundamentals but weak trend; wait for confirmation before taking "
                "directional exposure."
            )
        if fundamental_signal == "bullish" and news_direction == "bearish" and news_strength >= 0.6:
            return (
                "Temporary negative sentiment in news conflicts with stronger long-term "
                "fundamental picture; holding until clarity improves."
            )
        return (
            f"Signals are mixed: news={news_direction} (score={news_score:.2f}, strength={news_strength:.2f}), "
            f"fundamentals={fundamental_signal} ({fundamental_strength:.2f}), "
            f"technicals={technical_signal} ({technical_strength:.2f})."
        )

    def _build_factors(
        self,
        news_articles: list[Any],
        fundamental_result: dict,
        technical_result: dict,
    ) -> dict[str, list[str]]:
        factors = {"bullish": [], "bearish": [], "neutral": []}

        metrics = (
            fundamental_result.get("metrics", {})
            if isinstance(fundamental_result, dict)
            else {}
        )
        pe_ratio = self._safe_float(metrics.get("pe_ratio"))
        profit_margin = self._safe_float(metrics.get("profit_margin"))
        revenue_growth = self._safe_float(metrics.get("revenue_growth"))
        eps = self._safe_float(metrics.get("eps"))

        if pe_ratio > 0:
            if pe_ratio >= 40:
                factors["bearish"].append(f"High P/E ({pe_ratio:.1f})")
            elif pe_ratio <= 25:
                factors["bullish"].append(f"Reasonable P/E ({pe_ratio:.1f})")
            else:
                factors["neutral"].append(f"P/E is mid-range ({pe_ratio:.1f})")

        if profit_margin > 0:
            if profit_margin >= 0.12:
                factors["bullish"].append(
                    f"Healthy profit margin ({profit_margin * 100:.1f}%)"
                )
            elif profit_margin <= 0.05:
                factors["bearish"].append(
                    f"Weak profit margin ({profit_margin * 100:.1f}%)"
                )

        if revenue_growth > 0:
            if revenue_growth >= 0.12:
                factors["bullish"].append(
                    f"Strong revenue growth ({revenue_growth * 100:.1f}%)"
                )
            elif revenue_growth <= 0.05:
                factors["bearish"].append(
                    f"Slow revenue growth ({revenue_growth * 100:.1f}%)"
                )

        if eps != 0:
            if eps > 0:
                factors["bullish"].append("Positive EPS")
            else:
                factors["bearish"].append("Negative EPS")

        indicators = (
            technical_result.get("indicators", {})
            if isinstance(technical_result, dict)
            else {}
        )
        trend = str(indicators.get("trend_direction", "neutral")).lower()
        rsi_14 = self._safe_float(indicators.get("rsi_14"))

        if trend == "uptrend":
            factors["bullish"].append("Technical uptrend")
        elif trend == "downtrend":
            factors["bearish"].append("Technical downtrend")
        else:
            factors["neutral"].append("No clear trend")

        if rsi_14 > 0:
            if rsi_14 < 30:
                factors["bullish"].append(f"RSI oversold ({rsi_14:.1f})")
            elif rsi_14 > 70:
                factors["bearish"].append(f"RSI overbought ({rsi_14:.1f})")
            else:
                factors["neutral"].append(f"RSI neutral ({rsi_14:.1f})")

        for article in news_articles:
            signal = self._normalize_signal(getattr(article, "signal", "neutral"))
            title = str(getattr(article, "title", "News item")).strip() or "News item"
            label = f"News: {title[:80]}"
            if signal == "bullish":
                factors["bullish"].append(label)
            elif signal == "bearish":
                factors["bearish"].append(label)
            else:
                factors["neutral"].append(label)

        return factors

    def generate_insight(
        self,
        fundamental: dict,
        technical: dict,
        news: list[Any],
        final_decision: dict,
    ) -> str:
        fundamental_signal = self._normalize_signal(fundamental.get("signal"))
        technical_signal = self._normalize_signal(technical.get("signal"))
        final_signal = str(final_decision.get("signal", "hold")).lower()

        bullish_news = sum(
            self._normalize_signal(getattr(article, "signal", "neutral")) == "bullish"
            for article in news
        )
        bearish_news = sum(
            self._normalize_signal(getattr(article, "signal", "neutral")) == "bearish"
            for article in news
        )

        if fundamental_signal == "bullish" and technical_signal == "bearish":
            return "Strong fundamentals but weak short-term trend; waiting for confirmation."
        if (
            final_signal in {"buy", "speculative_buy"}
            and fundamental_signal == "bullish"
            and technical_signal == "bullish"
            and bullish_news >= bearish_news
        ):
            return "Strong buy signal across all factors."
        if bullish_news > 0 and bearish_news > 0:
            return "Conflicting signals; caution advised."
        return "Mixed factors with no decisive edge; holding until setup improves."

    @staticmethod
    def _signal_color(signal: str) -> str:
        value = str(signal or "").lower()
        if value in {"buy", "speculative_buy", "bullish"}:
            return "green"
        if value in {"sell", "bearish"}:
            return "red"
        return "yellow"

    @staticmethod
    def _decision_label(signal: str) -> str:
        value = str(signal or "").lower()
        if value in {"buy", "speculative_buy"}:
            return "BUY"
        if value == "sell":
            return "SELL"
        return "HOLD"

    @staticmethod
    def _normalize_signal(value: Any) -> str:
        signal = str(value or "neutral").strip().lower()
        if signal not in SIGNAL_TO_NUMERIC:
            return "neutral"
        return signal

    @staticmethod
    def _safe_float(value: Any) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _clamp01(value: float) -> float:
        return max(0.0, min(1.0, value))
