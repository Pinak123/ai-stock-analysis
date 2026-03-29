from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

from core.pipeline import run_full_pipeline


LOGGER = logging.getLogger(__name__)

# Basic performance safety: prevent indefinite request execution.
ANALYZE_TIMEOUT_SECONDS = 60
WATCHLIST_FILE = Path(__file__).resolve().parent.parent / "data" / "watchlist.json"


app = FastAPI(
    title="Financial AI System",
    description="Multi-agent stock analysis system",
    version="1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    ticker: str = Field(..., min_length=1, description="Stock ticker symbol")

    @field_validator("ticker")
    @classmethod
    def validate_ticker(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not cleaned:
            raise ValueError("ticker cannot be empty")
        return cleaned


class AnalyzeResponse(BaseModel):
    ticker: str
    summary: dict[str, Any] = Field(default_factory=dict)
    final_decision: dict[str, Any] = Field(default_factory=dict)
    # Keep room for full pipeline payload without breaking schema validation.
    news: list[dict[str, Any]] = Field(default_factory=list)
    news_debug: dict[str, Any] = Field(default_factory=dict)
    fundamental: dict[str, Any] = Field(default_factory=dict)
    technical: dict[str, Any] = Field(default_factory=dict)
    llm_debug: dict[str, Any] = Field(default_factory=dict)
    errors: list[dict[str, Any]] = Field(default_factory=list)


class WatchlistRequest(BaseModel):
    ticker: str = Field(..., min_length=1, description="Stock ticker symbol")

    @field_validator("ticker")
    @classmethod
    def validate_ticker(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not cleaned:
            raise ValueError("ticker cannot be empty")
        return cleaned


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "API running"}


@app.get("/watchlist")
def get_watchlist() -> dict[str, list[str]]:
    return {"watchlist": load_watchlist()}


@app.post("/watchlist/add")
def add_watchlist(request: WatchlistRequest) -> dict[str, list[str]]:
    watchlist = load_watchlist()
    ticker = request.ticker
    if ticker not in watchlist:
        watchlist.append(ticker)
        save_watchlist(watchlist)
    return {"watchlist": watchlist}


@app.post("/watchlist/remove")
def remove_watchlist(request: WatchlistRequest) -> dict[str, list[str]]:
    watchlist = load_watchlist()
    ticker = request.ticker
    if ticker in watchlist:
        watchlist = [item for item in watchlist if item != ticker]
        save_watchlist(watchlist)
    return {"watchlist": watchlist}


@app.post("/watchlist/analyze-all")
async def analyze_all_watchlist() -> dict[str, Any]:
    watchlist = load_watchlist()
    results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    for ticker in watchlist:
        try:
            result = await asyncio.wait_for(
                run_in_threadpool(run_full_pipeline, ticker),
                timeout=ANALYZE_TIMEOUT_SECONDS,
            )
            results.append(result)
        except Exception as exc:
            LOGGER.exception("Watchlist analyze failed ticker=%s error=%s", ticker, exc)
            errors.append({"ticker": ticker, "error": str(exc)})

    return {
        "watchlist": watchlist,
        "results": results,
        "errors": errors,
    }


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(request: AnalyzeRequest) -> dict[str, Any]:
    ticker = request.ticker
    LOGGER.info("Analyze request received ticker=%s", ticker)
    try:
        result = await asyncio.wait_for(
            run_in_threadpool(run_full_pipeline, ticker),
            timeout=ANALYZE_TIMEOUT_SECONDS,
        )
        LOGGER.info("Analyze request completed ticker=%s", ticker)
        return result
    except asyncio.TimeoutError:
        LOGGER.warning("Analyze request timeout ticker=%s", ticker)
        raise HTTPException(
            status_code=504,
            detail={
                "error": "analysis_timeout",
                "message": f"Analysis exceeded {ANALYZE_TIMEOUT_SECONDS}s timeout.",
            },
        )
    except HTTPException:
        raise
    except Exception as exc:
        LOGGER.exception("Analyze request failed ticker=%s error=%s", ticker, exc)
        raise HTTPException(
            status_code=500,
            detail={
                "error": "analysis_failed",
                "message": str(exc),
            },
        )


def _ensure_watchlist_file() -> None:
    WATCHLIST_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not WATCHLIST_FILE.exists():
        WATCHLIST_FILE.write_text(
            json.dumps({"watchlist": []}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def load_watchlist() -> list[str]:
    _ensure_watchlist_file()
    try:
        payload = json.loads(WATCHLIST_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []

    raw_items = payload.get("watchlist", [])
    if not isinstance(raw_items, list):
        return []

    deduped: list[str] = []
    for item in raw_items:
        ticker = str(item).strip().upper()
        if ticker and ticker not in deduped:
            deduped.append(ticker)
    return deduped


def save_watchlist(watchlist: list[str]) -> None:
    deduped: list[str] = []
    for item in watchlist:
        ticker = str(item).strip().upper()
        if ticker and ticker not in deduped:
            deduped.append(ticker)
    _ensure_watchlist_file()
    WATCHLIST_FILE.write_text(
        json.dumps({"watchlist": deduped}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
