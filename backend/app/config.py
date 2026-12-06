"""Environment configuration loaded from root .env."""
import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env", override=False)


def gemini_api_key() -> str:
    return os.getenv("GEMINI_API_KEY", "").strip()


def gemini_model() -> str:
    return os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"


def tavily_api_key() -> str:
    return os.getenv("TAVILY_API_KEY", "").strip()


def database_url() -> str:
    """Return raw DATABASE_URL, normalizing legacy postgres:// scheme to postgresql://."""
    raw = os.getenv("DATABASE_URL", "").strip()
    if raw.startswith("postgres://"):
        return "postgresql://" + raw[len("postgres://"):]
    return raw


def sqlalchemy_database_url(url: str | None = None) -> str:
    """Normalize postgres(ql):// URLs to postgresql+psycopg:// for SQLAlchemy + psycopg3."""
    raw = (url if url is not None else database_url()).strip()
    if raw.startswith("postgres://"):
        raw = "postgresql://" + raw[len("postgres://"):]
    if raw.startswith("postgresql://"):
        return "postgresql+psycopg://" + raw[len("postgresql://"):]
    return raw
