"""Configuration loading, paths, and sanitized database URL parsing."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import yaml
from dotenv import load_dotenv

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parents[1]
CONFIG_DIR = PROJECT_ROOT / "config"
SQL_DIR = PROJECT_ROOT / "sql"
EVAL_DIR = PROJECT_ROOT / "eval"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PORTAL_DIR = PROJECT_ROOT / "portal"


@dataclass(frozen=True)
class DbConnectionConfig:
    """Structured PostgreSQL connection config without logging secrets."""

    scheme: str
    host: str
    port: int
    user: str
    password: str
    database: str

    def to_psycopg2_kwargs(self) -> dict[str, Any]:
        return {
            "host": self.host,
            "port": self.port,
            "dbname": self.database,
            "user": self.user,
            "password": self.password,
        }


@dataclass(frozen=True)
class AppConfig:
    """Runtime settings for the application."""

    project_root: Path
    config_dir: Path
    sql_dir: Path
    eval_dir: Path
    outputs_dir: Path
    portal_dir: Path
    storage_mode: str
    default_mode: str
    database_url: str | None
    database_query_url: str | None
    database_train_url: str | None
    database_attribution_url: str | None
    olist_raw_dir: Path | None
    openai_api_key: str | None
    openai_base_url: str
    openai_model: str
    openai_timeout_seconds: float


def parse_db_url(url: str, default_port: int = 5432) -> DbConnectionConfig:
    """Parse a PostgreSQL URL into structured connection fields."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"postgresql", "postgres", "postgresql+psycopg", "postgresql+psycopg2"}:
        raise ValueError(f"Unsupported database scheme: {parsed.scheme!r}")
    if not parsed.hostname or not parsed.path.lstrip("/"):
        raise ValueError("Database URL must include hostname and database name.")
    return DbConnectionConfig(
        scheme="postgresql",
        host=parsed.hostname,
        port=parsed.port or default_port,
        user=unquote(parsed.username or ""),
        password=unquote(parsed.password or ""),
        database=parsed.path.lstrip("/"),
    )


def load_config(project_root: Path | None = None) -> AppConfig:
    """Load environment-backed configuration without hardcoding credentials."""
    root = (project_root or PROJECT_ROOT).resolve()
    load_dotenv(dotenv_path=root / ".env", override=False)

    raw_dir_env = os.getenv("OLIST_RAW_DIR", "").strip()
    olist_raw_dir = Path(raw_dir_env).resolve() if raw_dir_env else None

    db_url = os.getenv("DATABASE_URL", "").strip() or None
    query_url = os.getenv("DATABASE_QUERY_URL", "").strip() or db_url
    train_url = os.getenv("DATABASE_TRAIN_URL", "").strip() or db_url
    attr_url = os.getenv("DATABASE_ATTRIBUTION_URL", "").strip() or db_url

    return AppConfig(
        project_root=root,
        config_dir=root / "config",
        sql_dir=root / "sql",
        eval_dir=root / "eval",
        outputs_dir=root / "outputs",
        portal_dir=root / "portal",
        storage_mode=os.getenv("COPILOT_STORAGE_MODE", "demo").strip().lower(),
        default_mode=os.getenv("COPILOT_DEFAULT_MODE", "offline").strip().lower(),
        database_url=db_url,
        database_query_url=query_url,
        database_train_url=train_url,
        database_attribution_url=attr_url,
        olist_raw_dir=olist_raw_dir,
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip() or None,
        openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip(),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(),
        openai_timeout_seconds=float(os.getenv("OPENAI_TIMEOUT_SECONDS", "20")),
    )


def load_metrics_config(config_dir: Path | None = None) -> dict[str, Any]:
    """Load config/metrics.yaml."""
    path = (config_dir or CONFIG_DIR) / "metrics.yaml"
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict) or "metrics" not in data:
        raise ValueError(f"Invalid metrics dictionary at {path}")
    return data


def load_model_config(config_dir: Path | None = None) -> dict[str, Any]:
    """Load config/model.yaml."""
    path = (config_dir or CONFIG_DIR) / "model.yaml"
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict) or "features" not in data:
        raise ValueError(f"Invalid model config at {path}")
    return data
