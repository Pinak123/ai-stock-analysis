from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from email.utils import parsedate_to_datetime
from html import unescape
import json
import logging
from pathlib import Path
import re
import sys
from typing import Iterable
from urllib.parse import parse_qsl, quote_plus, urlencode, urlsplit, urlunsplit
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from Agents.relevance_agent import RelevanceAgent, SimpleLLM
from Agents.signal_agent import SignalAgent


LOGGER = logging.getLogger(__name__)

IMPACT_WEIGHT = {
    "high": 3.0,
    "medium": 2.0,
    "low": 1.0,
}

INDIAN_MARKET_KEYWORDS = (
    "RBI",
    "SEBI",
    "budget",
    "repo rate",
    "inflation India",
    "GST",
    "fii",
    "dii",
    "nifty",
    "sensex",
)

INDIAN_FINANCE_BONUS_KEYWORDS = (
    "earnings",
    "results",
    "guidance",
    "quarter",
    "profit",
    "loss",
    "revenue",
    "order book",
    "buyback",
    "dividend",
    "block deal",
    "sebi",
    "rbi",
)

NOISE_EXCLUDE_TERMS = (
    "jobs",
    "career fair",
    "sports",
    "movie",
    "festival",
    "concert",
    "wedding",
    "recipe",
    "travel",
    "weather",
)

DEFAULT_COMPANY_ALIASES: dict[str, list[str]] = {
    "RELIANCE.NS": ["Reliance Industries", "Reliance", "RIL", "RELIANCE.NS", "RELIANCE"],
    "TCS.NS": ["Tata Consultancy Services", "TCS", "TCS.NS"],
    "INFY.NS": ["Infosys", "Infosys Ltd", "INFY", "INFY.NS"],
}


@dataclass(slots=True)
class NewsFetchRequest:
    tickers: list[str]
    company_names: dict[str, str] = field(default_factory=dict)
    company_aliases: dict[str, list[str]] = field(default_factory=dict)
    lookback_hours: int = 72
    max_articles_per_ticker: int = 12
    min_relevance_score: float = 0.0
    keep_low_relevance_articles: bool = True
    collection_debug: bool = True
    use_llm_relevance: bool = True
    max_llm_articles_per_ticker: int = 10
    include_market_news: bool = True
    market_news_limit: int = 15
    language: str = "en"
    region: str = "IN"


@dataclass(slots=True)
class NewsArticle:
    ticker: str
    title: str
    url: str
    canonical_url: str
    source: str
    published_at: datetime | None
    summary: str = ""
    relevance_score: float = 0.0
    matched_terms: list[str] = field(default_factory=list)
    relevance_explanation: str = ""
    is_relevant: bool = True
    impact_level: str = "low"
    impact_type: str = "other"
    relevance_confidence: float = 0.0
    relevance_reason: str = ""
    sentiment: str = "neutral"
    actionability: float = 0.0
    why_it_matters: str = ""
    signal: str = "neutral"
    signal_strength: float = 0.0
    signal_reason: str = ""

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["published_at"] = (
            self.published_at.isoformat() if self.published_at else None
        )
        return payload


@dataclass(slots=True)
class FeedDiagnostics:
    feed_url: str
    success: bool
    item_count: int = 0
    parsed_count: int = 0
    accepted_count: int = 0
    filtered_count: int = 0
    rejected_missing_fields: int = 0
    rejected_old_timestamp: int = 0
    rejected_relevance_threshold: int = 0
    error_stage: str = ""
    error_message: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class TickerNewsOutput:
    ticker: str
    raw_articles: list[NewsArticle] = field(default_factory=list)
    ranked_articles: list[NewsArticle] = field(default_factory=list)
    source_item_count: int = 0
    source_parsed_count: int = 0
    rejected_missing_fields: int = 0
    rejected_old_timestamp: int = 0
    rejected_relevance_threshold: int = 0
    llm_relevance_processed: int = 0
    summary: str = "No strong signal"
    confidence: float = 0.0

    def to_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "raw_articles": [a.to_dict() for a in self.raw_articles],
            "ranked_articles": [a.to_dict() for a in self.ranked_articles],
            "articles": [a.to_dict() for a in self.ranked_articles],
            "source_item_count": self.source_item_count,
            "source_parsed_count": self.source_parsed_count,
            "rejected_missing_fields": self.rejected_missing_fields,
            "rejected_old_timestamp": self.rejected_old_timestamp,
            "rejected_relevance_threshold": self.rejected_relevance_threshold,
            "llm_relevance_processed": self.llm_relevance_processed,
            "summary": self.summary,
            "confidence": round(self.confidence, 4),
        }


@dataclass(slots=True)
class AgentOutput:
    ticker_news: dict[str, TickerNewsOutput]
    raw_articles: dict[str, list[NewsArticle]]
    market_news: list[NewsArticle]
    diagnostics: list[FeedDiagnostics]

    def to_dict(self) -> dict:
        by_ticker = [output.to_dict() for output in self.ticker_news.values()]
        return {
            "ticker_news": {
                ticker: output.to_dict() for ticker, output in self.ticker_news.items()
            },
            "raw_articles": {
                ticker: [article.to_dict() for article in articles]
                for ticker, articles in self.raw_articles.items()
            },
            "market_news": [a.to_dict() for a in self.market_news],
            "diagnostics": [d.to_dict() for d in self.diagnostics],
            # Backward-compatible aliases for previous integrations.
            "by_ticker": by_ticker,
            "market_context": [a.to_dict() for a in self.market_news],
        }


class NewsFetcher:
    def __init__(self, timeout_sec: int, user_agent: str) -> None:
        self.timeout_sec = timeout_sec
        self.user_agent = user_agent

    def fetch_rss_items(self, feed_url: str) -> tuple[list[dict], FeedDiagnostics]:
        request = Request(feed_url, headers={"User-Agent": self.user_agent})
        try:
            with urlopen(request, timeout=self.timeout_sec) as response:
                xml_data = response.read()
        except Exception as exc:
            LOGGER.warning("Feed request failed url=%s error=%s", feed_url, exc)
            return [], FeedDiagnostics(
                feed_url=feed_url,
                success=False,
                error_stage="network",
                error_message=str(exc),
            )

        try:
            root = ET.fromstring(xml_data)
        except ET.ParseError as exc:
            LOGGER.warning("Feed parse failed url=%s error=%s", feed_url, exc)
            return [], FeedDiagnostics(
                feed_url=feed_url,
                success=False,
                error_stage="xml_parse",
                error_message=str(exc),
            )

        items: list[dict] = []
        for item in root.findall(".//item"):
            items.append(
                {
                    "title": self._node_text(item, "title"),
                    "link": self._node_text(item, "link"),
                    "description": self._node_text(item, "description"),
                    "pubDate": self._node_text(item, "pubDate"),
                    "source": self._node_text(item, "source"),
                }
            )

        LOGGER.info("Feed fetched url=%s items=%s", feed_url, len(items))
        return items, FeedDiagnostics(feed_url=feed_url, success=True, item_count=len(items))

    @staticmethod
    def _node_text(parent: ET.Element, tag: str) -> str:
        node = parent.find(tag)
        return node.text.strip() if node is not None and node.text else ""


class ArticleParser:
    def parse_raw(self, item: dict, ticker: str) -> tuple[NewsArticle | None, str]:
        title = self._normalize_text(item.get("title", ""))
        raw_url = self._normalize_text(item.get("link", ""))
        if not title or not raw_url or not self._looks_like_url(raw_url):
            return None, "missing_fields"

        summary = self._normalize_text(item.get("description", ""))
        published_at = self._parse_pub_date(item.get("pubDate", ""))
        canonical_url = self._canonicalize_url(raw_url)
        if not canonical_url:
            canonical_url = raw_url
        source = item.get("source", "").strip() or self._extract_host(canonical_url)

        return NewsArticle(
            ticker=ticker,
            title=title,
            url=raw_url,
            canonical_url=canonical_url,
            source=source,
            published_at=published_at,
            summary=summary,
        ), ""

    @staticmethod
    def _parse_pub_date(value: str) -> datetime | None:
        if not value:
            return None
        try:
            dt = parsedate_to_datetime(value)
            if dt.tzinfo is None:
                return dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except Exception:
            return None

    @staticmethod
    def _extract_host(url: str) -> str:
        try:
            return urlsplit(url).netloc.lower()
        except Exception:
            return ""

    @staticmethod
    def _canonicalize_url(url: str) -> str:
        try:
            parts = urlsplit(url)
            allowed_query: list[tuple[str, str]] = []
            for key, value in parse_qsl(parts.query, keep_blank_values=True):
                key_l = key.lower()
                if key_l.startswith("utm_") or key_l in {"gclid", "fbclid"}:
                    continue
                allowed_query.append((key, value))
            query = urlencode(allowed_query)
            return urlunsplit((parts.scheme, parts.netloc, parts.path, query, ""))
        except Exception:
            return url

    @staticmethod
    def _normalize_text(value: str) -> str:
        return re.sub(r"\s+", " ", unescape(value or "")).strip()

    @staticmethod
    def _looks_like_url(url: str) -> bool:
        parts = urlsplit(url)
        return parts.scheme in {"http", "https"} and bool(parts.netloc)


class RelevanceScorer:
    def __init__(
        self,
        ticker: str,
        terms: Iterable[str],
        finance_keywords: Iterable[str] = INDIAN_FINANCE_BONUS_KEYWORDS,
        negative_filters: Iterable[str] = NOISE_EXCLUDE_TERMS,
    ) -> None:
        self.ticker = ticker.upper()
        self.terms = [term.strip() for term in terms if term and term.strip()]
        self.finance_keywords = tuple(keyword.lower() for keyword in finance_keywords)
        self.negative_filters = tuple(word.lower() for word in negative_filters)

    def score(self, title: str, summary: str) -> tuple[float, list[str], str]:
        title_l = title.lower()
        summary_l = summary.lower()
        full_text = f"{title_l} {summary_l}"

        score = 0.0
        matched_terms: list[str] = []
        explanation_bits: list[str] = []
        strong_match = False
        ticker_tokens = {self.ticker, self.ticker.replace(".NS", ""), self.ticker.replace(".BO", "")}

        for token in ticker_tokens:
            if token and re.search(rf"\b{re.escape(token.lower())}\b", title_l):
                score += 3.2
                strong_match = True
                matched_terms.append(token)
                explanation_bits.append(f"strong ticker title match:{token}")
            if token and re.search(rf"\b{re.escape(token.lower())}\b", summary_l):
                score += 1.6
                matched_terms.append(token)
                explanation_bits.append(f"ticker summary match:{token}")

        alias_terms = [term.lower() for term in self.terms]
        for term in alias_terms:
            if len(term) < 2:
                continue
            if term in title_l:
                score += 2.4
                strong_match = True
                matched_terms.append(term)
                explanation_bits.append(f"company title match:{term}")
            if term in summary_l:
                score += 1.0
                matched_terms.append(term)
                explanation_bits.append(f"company summary match:{term}")

        for keyword in self.finance_keywords:
            if keyword in title_l:
                score += 0.8
                explanation_bits.append(f"finance-title:{keyword}")
            elif keyword in summary_l:
                score += 0.4
                explanation_bits.append(f"finance-summary:{keyword}")

        for blocked in self.negative_filters:
            if blocked in full_text:
                score -= 1.5
                explanation_bits.append(f"noise-penalty:{blocked}")

        if not strong_match and score > 0:
            score -= 1.2
            explanation_bits.append("generic-mention-penalty")

        deduped_terms = []
        for term in matched_terms:
            if term not in deduped_terms:
                deduped_terms.append(term)
        explanation = "; ".join(explanation_bits[:8])
        return max(0.0, score), deduped_terms, explanation


class SentimentAnalyzer:
    POSITIVE = ("beat", "surge", "growth", "upside", "raised", "outperform", "rally")
    NEGATIVE = (
        "miss",
        "drop",
        "cuts",
        "downside",
        "downgrade",
        "lawsuit",
        "investigation",
    )
    ACTIONABLE_HINTS = (
        "guidance",
        "earnings",
        "merger",
        "acquisition",
        "sec filing",
        "buyback",
        "dividend",
        "price target",
    )

    def analyze(self, article: NewsArticle) -> None:
        text = f"{article.title.lower()} {article.summary.lower()}"
        pos_hits = sum(token in text for token in self.POSITIVE)
        neg_hits = sum(token in text for token in self.NEGATIVE)

        if pos_hits > neg_hits:
            article.sentiment = "positive"
        elif neg_hits > pos_hits:
            article.sentiment = "negative"
        else:
            article.sentiment = "neutral"

        actionable_hits = sum(token in text for token in self.ACTIONABLE_HINTS)
        article.actionability = min(1.0, 0.2 * actionable_hits + 0.08 * article.relevance_score)
        article.why_it_matters = self._reason(article, actionable_hits)

    @staticmethod
    def _reason(article: NewsArticle, actionable_hits: int) -> str:
        if actionable_hits > 0:
            return "Contains event-driven finance signals likely to impact near-term pricing."
        if article.relevance_score >= 3:
            return "Strong ticker mention with moderate finance relevance."
        return "Weak or contextual relevance; useful as background signal."


class Deduper:
    def dedupe(self, articles: list[NewsArticle]) -> list[NewsArticle]:
        by_url: dict[str, NewsArticle] = {}
        for article in articles:
            current = by_url.get(article.canonical_url)
            if current is None or self._is_better(article, current):
                by_url[article.canonical_url] = article

        deduped = list(by_url.values())
        unique: list[NewsArticle] = []
        for candidate in deduped:
            duplicate_idx = self._find_semantic_duplicate(unique, candidate)
            if duplicate_idx is None:
                unique.append(candidate)
                continue

            if self._is_better(candidate, unique[duplicate_idx]):
                unique[duplicate_idx] = candidate
        return unique

    def _find_semantic_duplicate(
        self, selected: list[NewsArticle], article: NewsArticle
    ) -> int | None:
        candidate_title = self._title_fingerprint(article.title)
        for idx, existing in enumerate(selected):
            if existing.ticker != article.ticker:
                continue
            existing_title = self._title_fingerprint(existing.title)
            similarity = SequenceMatcher(None, existing_title, candidate_title).ratio()
            if similarity >= 0.92:
                return idx
            if similarity >= 0.86 and self._within_hours(existing.published_at, article.published_at, 12):
                return idx
        return None

    @staticmethod
    def _is_better(a: NewsArticle, b: NewsArticle) -> bool:
        a_dt = a.published_at or datetime.min.replace(tzinfo=timezone.utc)
        b_dt = b.published_at or datetime.min.replace(tzinfo=timezone.utc)
        return (a.relevance_score, a_dt) > (b.relevance_score, b_dt)

    @staticmethod
    def _within_hours(a: datetime | None, b: datetime | None, hours: int) -> bool:
        if not a or not b:
            return False
        return abs((a - b).total_seconds()) <= hours * 3600

    @staticmethod
    def _title_fingerprint(title: str) -> str:
        cleaned = re.sub(r"[^a-zA-Z0-9 ]+", " ", title.lower())
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        stopwords = {
            "the",
            "a",
            "an",
            "to",
            "for",
            "in",
            "on",
            "at",
            "of",
            "and",
            "with",
            "from",
            "after",
            "before",
            "today",
        }
        tokens = [token for token in cleaned.split() if token and token not in stopwords]
        return " ".join(tokens[:14])


class CompanyMapper:
    def __init__(self, default_aliases: dict[str, list[str]] | None = None) -> None:
        self.default_aliases = default_aliases or DEFAULT_COMPANY_ALIASES

    def get_search_terms(
        self,
        ticker: str,
        company_name: str | None = None,
        request_aliases: dict[str, list[str]] | None = None,
    ) -> list[str]:
        ticker_u = ticker.upper().strip()
        aliases = set()

        for value in self.default_aliases.get(ticker_u, []):
            aliases.add(value.strip())
        if request_aliases:
            for value in request_aliases.get(ticker_u, []):
                aliases.add(value.strip())
        if company_name:
            aliases.add(company_name.strip())

        base_ticker = ticker_u.replace(".NS", "").replace(".BO", "")
        aliases.add(ticker_u)
        aliases.add(base_ticker)
        aliases.add(f"{base_ticker} stock")

        return [term for term in aliases if term]


class QueryBuilder:
    def __init__(self, exclude_terms: Iterable[str] = NOISE_EXCLUDE_TERMS) -> None:
        self.exclude_terms = tuple(exclude_terms)

    def build_collection_query(self, terms: list[str]) -> str:
        prioritized = sorted(set(terms), key=lambda s: (-len(s), s))
        core = " OR ".join(prioritized[:8]) if prioritized else ""
        discovery_tail = "stock OR shares OR company OR market OR news OR announcement"
        excluded = " ".join(f"-{term}" for term in self.exclude_terms[:6])
        return f"({core}) ({discovery_tail}) {excluded}".strip()

    def build_news_query(self, terms: list[str]) -> str:
        # Keep old helper name for compatibility; now routes to broader collection query.
        return self.build_collection_query(terms)


class TickerNewsAgent:
    """
    Orchestrates fetch -> parse -> relevance -> sentiment -> dedupe -> summarize.
    """

    def __init__(
        self,
        timeout_sec: int = 8,
        user_agent: str = "stock-multi-agent/0.2",
        llm_client=None,
    ):
        self.fetcher = NewsFetcher(timeout_sec=timeout_sec, user_agent=user_agent)
        self.parser = ArticleParser()
        self.sentiment = SentimentAnalyzer()
        self.deduper = Deduper()
        self.company_mapper = CompanyMapper()
        self.query_builder = QueryBuilder()
        self.signal_agent = SignalAgent()
        self.relevance_agent = None
        if llm_client is not None:
            self.relevance_agent = RelevanceAgent(SimpleLLM(llm_client))

    def run(self, request: NewsFetchRequest) -> AgentOutput:
        lookback_cutoff = datetime.now(timezone.utc) - timedelta(hours=request.lookback_hours)
        diagnostics: list[FeedDiagnostics] = []
        ticker_news: dict[str, TickerNewsOutput] = {}
        raw_articles_by_ticker: dict[str, list[NewsArticle]] = {}

        for ticker in request.tickers:
            terms = self.get_search_terms(ticker=ticker, request=request)
            scorer = RelevanceScorer(ticker=ticker, terms=terms)
            collected: list[NewsArticle] = []
            ticker_diags: list[FeedDiagnostics] = []

            ticker_item_count = 0
            ticker_parsed_count = 0
            ticker_rejected_missing = 0
            ticker_rejected_old = 0

            for feed_url in self._ticker_feed_urls(ticker, terms, request.language, request.region):
                items, feed_diag = self.fetcher.fetch_rss_items(feed_url)
                ticker_item_count += len(items)
                accepted_count = 0
                filtered_count = 0
                parsed_count = 0
                rejected_missing_fields = 0
                rejected_old_timestamp = 0
                for item in items:
                    article, reject_reason = self.parser.parse_raw(item=item, ticker=ticker)
                    if not article:
                        if reject_reason == "missing_fields":
                            rejected_missing_fields += 1
                        filtered_count += 1
                        continue
                    parsed_count += 1
                    if article.published_at and article.published_at < lookback_cutoff:
                        rejected_old_timestamp += 1
                        filtered_count += 1
                        continue
                    score, matched_terms, explanation = scorer.score(article.title, article.summary)
                    article.relevance_score = score
                    article.matched_terms = matched_terms
                    article.relevance_explanation = explanation
                    article.is_relevant = score > 0
                    article.impact_level = self._impact_level_from_score(score)
                    article.impact_type = "other"
                    article.relevance_confidence = min(1.0, max(0.0, score / 10.0))
                    article.relevance_reason = explanation or "Rule-based relevance."
                    self.sentiment.analyze(article)
                    collected.append(article)
                    accepted_count += 1

                feed_diag.accepted_count = accepted_count
                feed_diag.filtered_count = filtered_count
                feed_diag.parsed_count = parsed_count
                feed_diag.rejected_missing_fields = rejected_missing_fields
                feed_diag.rejected_old_timestamp = rejected_old_timestamp
                ticker_diags.append(feed_diag)
                LOGGER.info(
                    "Ticker feed processed ticker=%s url=%s items=%s parsed=%s accepted=%s filtered=%s",
                    ticker,
                    feed_url,
                    len(items),
                    parsed_count,
                    accepted_count,
                    filtered_count,
                )
                if not feed_diag.success:
                    LOGGER.info(
                        "Non-fatal feed failure ticker=%s url=%s stage=%s message=%s",
                        ticker,
                        feed_url,
                        feed_diag.error_stage,
                        feed_diag.error_message,
                    )
                elif feed_diag.item_count == 0:
                    LOGGER.info("Feed returned zero items ticker=%s url=%s", ticker, feed_url)

                ticker_parsed_count += parsed_count
                ticker_rejected_missing += rejected_missing_fields
                ticker_rejected_old += rejected_old_timestamp

            diagnostics.extend(ticker_diags)

            raw_articles_by_ticker[ticker] = list(collected)
            deduped_for_ranking = self.deduper.dedupe(collected)
            llm_processed = self._apply_llm_relevance(
                articles=deduped_for_ranking,
                ticker=ticker,
                request=request,
            )
            signal_counts, strongest_signal = self._apply_signal_analysis(deduped_for_ranking)

            rejected_relevance_threshold = 0
            ranked_candidates: list[NewsArticle] = []
            for article in deduped_for_ranking:
                if request.keep_low_relevance_articles:
                    ranked_candidates.append(article)
                    continue
                if article.relevance_score >= request.min_relevance_score:
                    ranked_candidates.append(article)
                else:
                    rejected_relevance_threshold += 1

            ranked = sorted(
                ranked_candidates,
                key=lambda a: (
                    self._compute_final_score(a),
                    a.published_at or datetime.min.replace(tzinfo=timezone.utc),
                ),
                reverse=True,
            )[: request.max_articles_per_ticker]
            ticker_news[ticker] = TickerNewsOutput(
                ticker=ticker,
                raw_articles=raw_articles_by_ticker[ticker],
                ranked_articles=ranked,
                source_item_count=ticker_item_count,
                source_parsed_count=ticker_parsed_count,
                rejected_missing_fields=ticker_rejected_missing,
                rejected_old_timestamp=ticker_rejected_old,
                rejected_relevance_threshold=rejected_relevance_threshold,
                llm_relevance_processed=llm_processed,
                summary=self._ticker_summary(ranked),
                confidence=self._ticker_confidence(ranked),
            )
            LOGGER.info(
                "Ticker aggregation completed ticker=%s raw=%s ranked=%s threshold_rejected=%s llm_processed=%s signal_counts=%s strongest_signal=%s",
                ticker,
                len(raw_articles_by_ticker[ticker]),
                len(ranked),
                rejected_relevance_threshold,
                llm_processed,
                signal_counts,
                strongest_signal,
            )
            if request.collection_debug:
                LOGGER.debug(
                    "Collection debug ticker=%s item_count=%s parsed=%s missing=%s old=%s",
                    ticker,
                    ticker_item_count,
                    ticker_parsed_count,
                    ticker_rejected_missing,
                    ticker_rejected_old,
                )
            diagnostics.append(
                FeedDiagnostics(
                    feed_url=f"ticker:{ticker}:final_filter",
                    success=True,
                    item_count=len(deduped_for_ranking),
                    parsed_count=len(deduped_for_ranking),
                    accepted_count=len(ranked),
                    filtered_count=rejected_relevance_threshold,
                    rejected_relevance_threshold=rejected_relevance_threshold,
                )
            )

        market_news = self._fetch_market_context(
            request=request, lookback_cutoff=lookback_cutoff, diagnostics=diagnostics
        )

        return AgentOutput(
            ticker_news=ticker_news,
            raw_articles=raw_articles_by_ticker,
            market_news=market_news,
            diagnostics=diagnostics,
        )

    def fetch(self, request: NewsFetchRequest) -> list[NewsArticle]:
        output = self.run(request)
        flattened: list[NewsArticle] = []
        for ticker_output in output.ticker_news.values():
            flattened.extend(ticker_output.ranked_articles)
        return flattened

    def get_search_terms(self, ticker: str, request: NewsFetchRequest | None = None) -> list[str]:
        request_company_name = request.company_names.get(ticker) if request else None
        request_aliases = request.company_aliases if request else None
        return self.company_mapper.get_search_terms(
            ticker=ticker,
            company_name=request_company_name,
            request_aliases=request_aliases,
        )

    def build_news_query(self, terms: list[str]) -> str:
        return self.query_builder.build_news_query(terms)

    def _apply_llm_relevance(
        self,
        articles: list[NewsArticle],
        ticker: str,
        request: NewsFetchRequest,
    ) -> int:
        if not request.use_llm_relevance:
            return 0
        if self.relevance_agent is None:
            LOGGER.info("LLM relevance disabled: no llm client configured ticker=%s", ticker)
            return 0
        if not articles:
            return 0

        selected = self._select_llm_candidates(
            articles=articles,
            max_items=request.max_llm_articles_per_ticker,
        )
        LOGGER.info("Calling LLM relevance ticker=%s articles=%s", ticker, len(selected))

        processed = 0
        total_impact_weight = 0.0
        impact_counts = {"low": 0, "medium": 0, "high": 0}
        for article in selected:
            try:
                relevance = self.relevance_agent.analyze(article=article, ticker=ticker)
                article.is_relevant = bool(relevance.get("is_relevant", False))
                article.impact_level = str(relevance.get("impact_level", "low")).lower()
                article.impact_type = str(relevance.get("impact_type", "other")).lower()
                article.relevance_confidence = float(relevance.get("confidence", 0.0))
                article.relevance_reason = str(relevance.get("reason", ""))
                total_impact_weight += IMPACT_WEIGHT.get(article.impact_level, 1.0)
                if article.impact_level in impact_counts:
                    impact_counts[article.impact_level] += 1
                processed += 1
            except Exception as exc:
                LOGGER.warning("Failed LLM relevance assignment ticker=%s error=%s", ticker, exc)
        avg_impact_weight = (total_impact_weight / processed) if processed > 0 else 0.0
        avg_impact_level = (
            "high" if avg_impact_weight >= 2.5 else "medium" if avg_impact_weight >= 1.5 else "low"
        )
        LOGGER.info(
            "LLM relevance processed ticker=%s count=%s avg_impact_level=%s impact_counts=%s",
            ticker,
            processed,
            avg_impact_level,
            impact_counts,
        )
        return processed

    def _apply_signal_analysis(
        self, articles: list[NewsArticle]
    ) -> tuple[dict[str, int], str]:
        signal_counts = {"bullish": 0, "bearish": 0, "neutral": 0}
        strongest_signal = "none"
        strongest_strength = -1.0

        for article in articles:
            signal_payload = self.signal_agent.analyze(article)
            article.signal = str(signal_payload.get("signal", "neutral"))
            article.signal_strength = float(signal_payload.get("strength", 0.0))
            article.signal_reason = str(signal_payload.get("reason", ""))

            if article.signal in signal_counts:
                signal_counts[article.signal] += 1
            else:
                signal_counts["neutral"] += 1

            if article.signal_strength > strongest_strength:
                strongest_strength = article.signal_strength
                strongest_signal = f"{article.signal}:{article.signal_strength:.3f}"

        return signal_counts, strongest_signal

    @staticmethod
    def _select_llm_candidates(articles: list[NewsArticle], max_items: int) -> list[NewsArticle]:
        if max_items <= 0:
            return []
        sorted_candidates = sorted(
            articles,
            key=lambda a: (
                a.relevance_score,
                a.published_at or datetime.min.replace(tzinfo=timezone.utc),
            ),
            reverse=True,
        )
        return sorted_candidates[:max_items]

    @staticmethod
    def _compute_final_score(article: NewsArticle) -> float:
        level_weight = IMPACT_WEIGHT.get(article.impact_level, 1.0)
        confidence = max(0.0, min(1.0, article.relevance_confidence))
        return (
            level_weight * 2.5
            + confidence * 1.5
            + article.actionability * 1.2
            + (article.relevance_score * 0.3)
            + (article.signal_strength * 2.0)
        )

    @staticmethod
    def _impact_level_from_score(score: float) -> str:
        if score >= 8:
            return "high"
        if score >= 4:
            return "medium"
        return "low"

    def _fetch_market_context(
        self,
        request: NewsFetchRequest,
        lookback_cutoff: datetime,
        diagnostics: list[FeedDiagnostics],
    ) -> list[NewsArticle]:
        if not request.include_market_news:
            return []

        market_url = self._market_feed_url(request.language, request.region)
        items, feed_diag = self.fetcher.fetch_rss_items(market_url)
        scorer = RelevanceScorer(
            ticker="MARKET",
            terms=[
                "stock market india",
                "RBI",
                "SEBI",
                "budget",
                "repo rate",
                "inflation India",
                "GST",
                "earnings",
            ],
        )
        market_articles: list[NewsArticle] = []
        accepted_count = 0
        filtered_count = 0
        parsed_count = 0
        rejected_missing_fields = 0
        rejected_old_timestamp = 0
        rejected_relevance_threshold = 0
        for item in items:
            article, reject_reason = self.parser.parse_raw(item=item, ticker="MARKET")
            if not article:
                if reject_reason == "missing_fields":
                    rejected_missing_fields += 1
                filtered_count += 1
                continue
            parsed_count += 1
            if article.published_at and article.published_at < lookback_cutoff:
                rejected_old_timestamp += 1
                filtered_count += 1
                continue
            score, matched_terms, explanation = scorer.score(article.title, article.summary)
            article.relevance_score = score
            article.matched_terms = matched_terms
            article.relevance_explanation = explanation
            article.is_relevant = score > 0
            article.impact_level = self._impact_level_from_score(score)
            article.impact_type = "macro"
            article.relevance_confidence = min(1.0, max(0.0, score / 10.0))
            article.relevance_reason = explanation or "Rule-based relevance."
            self.sentiment.analyze(article)
            signal_payload = self.signal_agent.analyze(article)
            article.signal = str(signal_payload.get("signal", "neutral"))
            article.signal_strength = float(signal_payload.get("strength", 0.0))
            article.signal_reason = str(signal_payload.get("reason", ""))
            if not request.keep_low_relevance_articles and article.relevance_score < request.min_relevance_score:
                rejected_relevance_threshold += 1
                continue
            market_articles.append(article)
            accepted_count += 1

        feed_diag.accepted_count = accepted_count
        feed_diag.filtered_count = filtered_count
        feed_diag.parsed_count = parsed_count
        feed_diag.rejected_missing_fields = rejected_missing_fields
        feed_diag.rejected_old_timestamp = rejected_old_timestamp
        feed_diag.rejected_relevance_threshold = rejected_relevance_threshold
        diagnostics.append(feed_diag)
        LOGGER.info(
            "Market feed processed url=%s items=%s parsed=%s accepted=%s filtered=%s",
            market_url,
            len(items),
            parsed_count,
            accepted_count,
            filtered_count,
        )
        if not feed_diag.success:
            LOGGER.info(
                "Non-fatal market feed failure url=%s stage=%s message=%s",
                market_url,
                feed_diag.error_stage,
                feed_diag.error_message,
            )
        elif feed_diag.item_count == 0:
            LOGGER.info("Market feed returned zero items url=%s", market_url)

        ranked = sorted(
            self.deduper.dedupe(market_articles),
            key=lambda a: (
                self._compute_final_score(a),
                a.published_at or datetime.min.replace(tzinfo=timezone.utc),
            ),
            reverse=True,
        )
        return ranked[: request.market_news_limit]

    def _ticker_feed_urls(
        self, ticker: str, terms: Iterable[str], language: str, region: str
    ) -> list[str]:
        query = self.query_builder.build_collection_query(list(terms))
        yahoo = (
            f"https://feeds.finance.yahoo.com/rss/2.0/headline?"
            f"s={quote_plus(ticker.upper())}&region={region}&lang={language}-{region}"
        )
        google = (
            f"https://news.google.com/rss/search?"
            f"q={quote_plus(query)}&hl={language}-{region}&gl={region}&ceid={region}:{language}"
        )
        indian_feeds = self._indian_feed_urls(list(terms), language, region)
        return [yahoo, google, *indian_feeds]

    def _indian_feed_urls(self, terms: list[str], language: str, region: str) -> list[str]:
        query = self.query_builder.build_collection_query(terms)
        source_filtered_google = [
            (
                f"https://news.google.com/rss/search?"
                f"q={quote_plus(query + ' site:moneycontrol.com')}&hl={language}-{region}"
                f"&gl={region}&ceid={region}:{language}"
            ),
            (
                f"https://news.google.com/rss/search?"
                f"q={quote_plus(query + ' site:economictimes.indiatimes.com')}&hl={language}-{region}"
                f"&gl={region}&ceid={region}:{language}"
            ),
            (
                f"https://news.google.com/rss/search?"
                f"q={quote_plus(query + ' site:business-standard.com')}&hl={language}-{region}"
                f"&gl={region}&ceid={region}:{language}"
            ),
            (
                f"https://news.google.com/rss/search?"
                f"q={quote_plus(query + ' site:livemint.com')}&hl={language}-{region}"
                f"&gl={region}&ceid={region}:{language}"
            ),
        ]
        direct_rss = [
            "https://www.moneycontrol.com/rss/business.xml",
            "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
            "https://www.business-standard.com/rss/markets-106.rss",
            "https://www.livemint.com/rss/markets",
        ]
        return [*source_filtered_google, *direct_rss]

    def _market_feed_url(self, language: str, region: str) -> str:
        market_query = " OR ".join(INDIAN_MARKET_KEYWORDS)
        query = quote_plus(
            f"({market_query}) (indian stock market OR nifty OR sensex)"
        )
        return (
            f"https://news.google.com/rss/search?"
            f"q={query}&hl={language}-{region}&gl={region}&ceid={region}:{language}"
        )

    @staticmethod
    def _ticker_summary(articles: list[NewsArticle]) -> str:
        if not articles:
            return "No high-relevance recent coverage."
        positive = sum(a.sentiment == "positive" for a in articles)
        negative = sum(a.sentiment == "negative" for a in articles)
        if positive > negative:
            return "Coverage tilt is positive with event-driven catalysts."
        if negative > positive:
            return "Coverage tilt is negative with potential risk events."
        return "Coverage is mixed or neutral with no dominant direction."

    @staticmethod
    def _ticker_confidence(articles: list[NewsArticle]) -> float:
        if not articles:
            return 0.0
        relevance = sum(a.relevance_score for a in articles) / len(articles)
        actionability = sum(a.actionability for a in articles) / len(articles)
        capped = min(1.0, 0.12 * relevance + 0.55 * actionability)
        return max(0.0, round(capped, 4))


class NewsFetchAgent(TickerNewsAgent):
    """
    Backward-compatible class name for existing integrations.
    """


def get_search_terms(ticker: str) -> list[str]:
    """
    Module-level helper for quick alias lookup.
    """
    return CompanyMapper().get_search_terms(ticker=ticker)


def build_news_query(terms: list[str]) -> str:
    """
    Module-level helper for constructing Google News queries.
    """
    return QueryBuilder().build_news_query(terms)


def _parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _parse_key_value(items: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected KEY=VALUE, got: {item}")
        key, value = item.split("=", 1)
        key = key.strip().upper()
        value = value.strip()
        if not key or not value:
            raise ValueError(f"Invalid KEY=VALUE pair: {item}")
        result[key] = value
    return result


def _parse_alias_pairs(items: list[str]) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected TICKER=alias1|alias2, got: {item}")
        key, value = item.split("=", 1)
        key = key.strip().upper()
        aliases = [alias.strip() for alias in value.split("|") if alias.strip()]
        if not key or not aliases:
            raise ValueError(f"Invalid alias format: {item}")
        result[key] = aliases
    return result


def _default_company_names(tickers: list[str]) -> dict[str, str]:
    names: dict[str, str] = {}
    for ticker in tickers:
        aliases = DEFAULT_COMPANY_ALIASES.get(ticker.upper(), [])
        if aliases:
            names[ticker.upper()] = aliases[0]
    return names


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch ticker-specific and market news for Indian stocks."
    )
    parser.add_argument(
        "--tickers",
        default="RELIANCE.NS,TCS.NS,INFY.NS",
        help="Comma-separated tickers. Example: RELIANCE.NS,TCS.NS,INFY.NS",
    )
    parser.add_argument(
        "--company-name",
        action="append",
        default=[],
        help="Override company name as TICKER=Name. Can repeat.",
    )
    parser.add_argument(
        "--company-alias",
        action="append",
        default=[],
        help="Add aliases as TICKER=alias1|alias2. Can repeat.",
    )
    parser.add_argument("--lookback-hours", type=int, default=48)
    parser.add_argument("--max-articles-per-ticker", type=int, default=5)
    parser.add_argument("--max-llm-articles-per-ticker", type=int, default=10)
    parser.add_argument("--min-relevance-score", type=float, default=0.0)
    parser.add_argument("--market-news-limit", type=int, default=15)
    parser.add_argument("--language", default="en")
    parser.add_argument("--region", default="IN")
    parser.add_argument("--timeout-sec", type=int, default=8)
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument(
        "--output",
        default="json",
        choices=["json", "pretty"],
        help="Output format. pretty is indented JSON.",
    )
    parser.add_argument(
        "--output-file",
        default="",
        help="Optional file path to save output JSON.",
    )
    parser.add_argument(
        "--keep-low-relevance-articles",
        dest="keep_low_relevance_articles",
        action="store_true",
        help="Keep low-score articles in ranked pool (default).",
    )
    parser.add_argument(
        "--strict-relevance-filter",
        dest="keep_low_relevance_articles",
        action="store_false",
        help="Apply min relevance threshold before ranking.",
    )
    parser.add_argument(
        "--collection-debug",
        dest="collection_debug",
        action="store_true",
        help="Enable collection debug counters (default).",
    )
    parser.add_argument(
        "--no-collection-debug",
        dest="collection_debug",
        action="store_false",
        help="Disable extra collection debug counters.",
    )
    parser.add_argument(
        "--use-llm-relevance",
        dest="use_llm_relevance",
        action="store_true",
        help="Enable LLM relevance augmentation (default).",
    )
    parser.add_argument(
        "--no-llm-relevance",
        dest="use_llm_relevance",
        action="store_false",
        help="Disable LLM relevance augmentation.",
    )
    parser.add_argument(
        "--include-market-news",
        dest="include_market_news",
        action="store_true",
        help="Include market-wide context news (default).",
    )
    parser.add_argument(
        "--no-market-news",
        dest="include_market_news",
        action="store_false",
        help="Disable market-wide context news.",
    )
    parser.set_defaults(
        include_market_news=True,
        keep_low_relevance_articles=True,
        collection_debug=True,
        use_llm_relevance=True,
    )
    return parser


if __name__ == "__main__":
    parser = _build_cli_parser()
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(message)s",
    )

    try:
        tickers = [ticker.upper() for ticker in _parse_csv(args.tickers)]
        if not tickers:
            raise ValueError("At least one ticker is required via --tickers.")
        company_name_overrides = _parse_key_value(args.company_name)
        alias_overrides = _parse_alias_pairs(args.company_alias)
    except ValueError as exc:
        parser.error(str(exc))

    company_names = _default_company_names(tickers)
    company_names.update(company_name_overrides)

    agent = TickerNewsAgent(timeout_sec=args.timeout_sec)
    request = NewsFetchRequest(
        tickers=tickers,
        company_names=company_names,
        company_aliases=alias_overrides,
        lookback_hours=args.lookback_hours,
        max_articles_per_ticker=args.max_articles_per_ticker,
        max_llm_articles_per_ticker=args.max_llm_articles_per_ticker,
        min_relevance_score=args.min_relevance_score,
        keep_low_relevance_articles=args.keep_low_relevance_articles,
        collection_debug=args.collection_debug,
        use_llm_relevance=args.use_llm_relevance,
        include_market_news=args.include_market_news,
        market_news_limit=args.market_news_limit,
        language=args.language,
        region=args.region,
    )
    results = agent.run(request).to_dict()
    as_pretty = args.output == "pretty"
    payload = json.dumps(results, indent=2 if as_pretty else None, ensure_ascii=False)

    if args.output_file:
        with open(args.output_file, "w", encoding="utf-8") as handle:
            handle.write(payload)
        LOGGER.info("Saved output to %s", args.output_file)
    else:
        print(payload)
