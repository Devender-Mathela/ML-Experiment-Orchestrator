"""LLM (Gemini) and Web Search (Tavily) helpers with safe offline fallbacks."""
from typing import Any
from app import config


def get_llm():
    """Return a configured Gemini chat model when GEMINI_API_KEY is set, else None."""
    api_key = config.gemini_api_key()
    if not api_key:
        return None
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(
        model=config.gemini_model(),
        google_api_key=api_key,
        max_retries=1,
        timeout=15,
    )


def search_web_tavily(query: str, max_results: int = 3) -> list[dict[str, str]]:
    """Query Tavily for cited web results when TAVILY_API_KEY is set, else return []."""
    api_key = config.tavily_api_key()
    if not api_key or not query.strip():
        return []
    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=api_key)
        resp = client.search(query=query.strip(), search_depth="basic", max_results=max_results)
        results: list[dict[str, Any]] = resp.get("results", []) if isinstance(resp, dict) else []
        return [
            {
                "title": str(r.get("title", "")),
                "url": str(r.get("url", "")),
                "content": str(r.get("content", ""))[:400],
            }
            for r in results
        ]
    except Exception:
        return []
