"""Database engine, session factory, and schema initialization helpers."""

from __future__ import annotations

from collections.abc import Generator
from functools import lru_cache

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from clinex_ai.core.config import get_settings
from clinex_ai.db.base import Base


def get_database_url() -> str:
    """Return the configured relational database connection string."""
    return get_settings().database_url


def create_db_engine(
    database_url: str | None = None,
    *,
    echo: bool | None = None,
) -> Engine:
    """Create a SQLAlchemy Engine configured for PostgreSQL, SQL Server, or SQLite."""
    settings = get_settings() if (database_url is None or echo is None) else None
    url = database_url if database_url is not None else settings.database_url  # type: ignore[union-attr]
    use_echo = echo if echo is not None else settings.db_echo  # type: ignore[union-attr]

    if url.startswith("sqlite"):
        if ":memory:" in url:
            engine = create_engine(
                url,
                echo=use_echo,
                connect_args={"check_same_thread": False},
                poolclass=StaticPool,
            )
        else:
            engine = create_engine(
                url,
                echo=use_echo,
                connect_args={"check_same_thread": False},
            )

        @event.listens_for(engine, "connect")
        def _enable_sqlite_foreign_keys(
            dbapi_connection: object, _connection_record: object
        ) -> None:
            cursor = dbapi_connection.cursor()  # type: ignore[attr-defined]
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        return engine

    return create_engine(
        url,
        echo=use_echo,
        pool_pre_ping=True,
    )


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Return cached default SQLAlchemy Engine."""
    return create_db_engine()


@lru_cache(maxsize=1)
def _default_session_factory() -> sessionmaker[Session]:
    return sessionmaker(
        bind=get_engine(),
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )


def reset_db_caches() -> None:
    """Clear cached default engine and session factory (useful in tests or config reloads)."""
    if get_engine.cache_info().currsize:
        get_engine().dispose()
    _default_session_factory.cache_clear()
    get_engine.cache_clear()


def get_session_factory(engine: Engine | None = None) -> sessionmaker[Session]:
    """Build or return a sessionmaker bound to the provided or default engine."""
    if engine is None:
        return _default_session_factory()
    return sessionmaker(
        bind=engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )


def get_db_for_factory(
    session_factory: sessionmaker[Session],
) -> Generator[Session, None, None]:
    """Yield a transactional SQLAlchemy Session from an explicit sessionmaker."""
    db = session_factory()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a transactional SQLAlchemy Session."""
    yield from get_db_for_factory(get_session_factory())


def init_db(engine: Engine | None = None) -> None:
    """Create all relational tables and indexes defined on Base.metadata."""
    import clinex_ai.db.models  # noqa: F401 — ensure all models are registered

    target_engine = engine or get_engine()
    Base.metadata.create_all(bind=target_engine)
