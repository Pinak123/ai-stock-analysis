from __future__ import annotations

import os

from dotenv import load_dotenv


load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")


def require_gemini_api_key() -> str:
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY not found")
    return GEMINI_API_KEY
