from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any

try:
    import yfinance as yf
except Exception:  # pragma: no cover - handled at runtime
    yf = None


LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class FundamentalMetrics:
    pe_ratio: float | None = None
    revenue_growth: float | None = None
    profit_margin: float | None = None
    eps: float | None = None

    def to_dict(self) -> dict[str, float | None]:
        return {
            "pe_ratio": self.pe_ratio,
            "revenue_growth": self.revenue_growth,
            "profit_margin": self.profit_margin,
            "eps": self.eps,
        }


class FundamentalAgent:
    """
    Fundamental analysis agent for directional stock signal.
    """

    def analyze(self, ticker: str) -> dict:
        ticker = ticker.strip().upper()
        if not ticker:
            return {
                "signal": "neutral",
                "strength": 0.0,
                "metrics": FundamentalMetrics().to_dict(),
                "reason": "Ticker is empty.",
            }

        if yf is None:
            return {
                "signal": "neutral",
                "strength": 0.0,
                "metrics": FundamentalMetrics().to_dict(),
                "reason": "yfinance is not installed.",
            }

        try:
            stock = yf.Ticker(ticker)
            info = stock.info or {}
            income_stmt = stock.income_stmt
        except Exception as exc:
            LOGGER.warning("Fundamental fetch failed ticker=%s error=%s", ticker, exc)
            return {
                "signal": "neutral",
                "strength": 0.0,
                "metrics": FundamentalMetrics().to_dict(),
                "reason": f"Failed to fetch fundamentals: {exc}",
            }

        metrics = FundamentalMetrics(
            pe_ratio=self._safe_float(info.get("trailingPE")) or self._safe_float(info.get("forwardPE")),
            revenue_growth=self._extract_revenue_growth(income_stmt),
            profit_margin=self._safe_float(info.get("profitMargins")),
            eps=self._safe_float(info.get("trailingEps")) or self._safe_float(info.get("forwardEps")),
        )

        signal, strength, reason = self._signal_from_metrics(metrics)
        return {
            "signal": signal,
            "strength": strength,
            "metrics": metrics.to_dict(),
            "reason": reason,
        }

    def _signal_from_metrics(
        self, metrics: FundamentalMetrics
    ) -> tuple[str, float, str]:
        pe = metrics.pe_ratio
        growth = metrics.revenue_growth
        margin = metrics.profit_margin
        eps = metrics.eps

        score = 0.0
        reasons: list[str] = []
        known_fields = 0

        if growth is not None:
            known_fields += 1
            if growth >= 0.12:
                score += 1.2
                reasons.append("strong revenue growth")
            elif growth <= 0.05:
                score -= 0.8
                reasons.append("weak revenue growth")

        if pe is not None:
            known_fields += 1
            if 0 < pe <= 30:
                score += 0.8
                reasons.append("reasonable valuation")
            elif pe >= 45:
                score -= 1.0
                reasons.append("expensive valuation")

        if margin is not None:
            known_fields += 1
            if margin >= 0.12:
                score += 0.8
                reasons.append("healthy profit margin")
            elif margin <= 0.04:
                score -= 0.8
                reasons.append("thin profit margin")

        if eps is not None:
            known_fields += 1
            if eps > 0:
                score += 0.4
                reasons.append("positive EPS")
            else:
                score -= 1.0
                reasons.append("negative EPS")

        # Rule emphasis from requirement:
        # high growth + reasonable PE => bullish
        if growth is not None and pe is not None and growth >= 0.12 and 0 < pe <= 35:
            score += 0.8
            reasons.append("growth + valuation supports upside")

        # high PE + low growth => bearish
        if growth is not None and pe is not None and growth <= 0.06 and pe >= 40:
            score -= 1.2
            reasons.append("high PE with low growth risk")

        if known_fields == 0:
            return "neutral", 0.0, "No usable fundamentals available."

        if score >= 1.2:
            signal = "bullish"
        elif score <= -1.2:
            signal = "bearish"
        else:
            signal = "neutral"

        # Normalize score to 0..1 strength.
        strength = min(1.0, max(0.0, abs(score) / 3.0))
        reason = "; ".join(reasons[:4]) if reasons else "Mixed fundamental signals."
        return signal, round(strength, 4), reason

    @staticmethod
    def _extract_revenue_growth(income_stmt: Any) -> float | None:
        """
        Approximate YoY revenue growth using latest two annual revenue values.
        """
        if income_stmt is None:
            return None
        try:
            for row_name in ("Total Revenue", "Revenue", "Operating Revenue"):
                if row_name not in income_stmt.index:
                    continue
                revenue_series = income_stmt.loc[row_name].dropna()
                if len(revenue_series) < 2:
                    return None
                latest = float(revenue_series.iloc[0])
                previous = float(revenue_series.iloc[1])
                if previous == 0:
                    return None
                return (latest - previous) / abs(previous)
        except Exception:
            return None
        return None

    @staticmethod
    def _safe_float(value: Any) -> float | None:
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
