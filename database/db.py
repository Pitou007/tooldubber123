"""SQLite database engine and session management via SQLAlchemy."""

from __future__ import annotations

import os
from pathlib import Path

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from database.models import Base

APP_DIR_NAME = "HakzTool"
DB_FILE_NAME = "hakz_tool.db"


def get_default_db_path() -> Path:
    """Return the default per-user SQLite database path."""
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming"))
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
    return base / APP_DIR_NAME / DB_FILE_NAME


def get_default_workspaces_root() -> Path:
    """Return the default folder for persistent per-project intermediate checkpoints."""
    return get_default_db_path().parent / "workspaces"


def create_db_engine(db_path: Path | str | None = None) -> Engine:
    """Create a SQLite SQLAlchemy engine with foreign keys and WAL enabled."""
    path = Path(db_path) if db_path is not None else get_default_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(
        f"sqlite:///{path.as_posix()}",
        connect_args={"check_same_thread": False},
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragmas(dbapi_conn, _connection_record) -> None:
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON;")
        cursor.execute("PRAGMA journal_mode=WAL;")
        cursor.close()

    return engine


def _ensure_sqlite_schema_migrations(engine: Engine) -> None:
    """Add backward-compatible columns to existing SQLite databases."""
    with engine.begin() as conn:
        rows = conn.exec_driver_sql("PRAGMA table_info(segments);").fetchall()
        columns = {row[1] for row in rows}
        if "confidence" not in columns:
            conn.exec_driver_sql("ALTER TABLE segments ADD COLUMN confidence FLOAT;")
        if "words_json" not in columns:
            conn.exec_driver_sql(
                "ALTER TABLE segments ADD COLUMN words_json TEXT NOT NULL DEFAULT '[]';"
            )
        if "source_segment_id" not in columns:
            conn.exec_driver_sql(
                "ALTER TABLE segments ADD COLUMN source_segment_id INTEGER;"
            )


def init_database(db_path: Path | str | None = None) -> sessionmaker[Session]:
    """Initialize SQLite schema and return a thread-safe sessionmaker."""
    engine = create_db_engine(db_path)
    Base.metadata.create_all(engine)
    _ensure_sqlite_schema_migrations(engine)
    return sessionmaker(bind=engine, expire_on_commit=False, future=True)
