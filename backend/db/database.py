from collections.abc import AsyncGenerator
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from db.models import Base
from dotenv import load_dotenv
from pathlib import Path
import os

load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)
load_dotenv()


def _replace_scheme(url: str, target_scheme: str) -> str:
    """Replace any postgres/postgresql(+driver):// scheme with target_scheme."""
    if "://" in url:
        scheme, rest = url.split("://", 1)
        if scheme.startswith("postgres"):
            return f"{target_scheme}://{rest}"
    return url


def get_async_database_url(raw_url: str | None = None) -> str:
    """Normalize a Postgres URL for SQLAlchemy's asyncpg driver."""
    url = (raw_url or os.environ["DATABASE_URL"]).strip()
    url = _replace_scheme(url, "postgresql+asyncpg")
    return url.replace("sslmode=require", "ssl=require")


def get_sync_database_url(raw_url: str | None = None) -> str:
    """Normalize a Postgres URL for SQLAlchemy's synchronous psycopg2 driver."""
    url = (raw_url or os.environ["DATABASE_URL"]).strip()
    url = _replace_scheme(url, "postgresql+psycopg2")
    return url.replace("ssl=require", "sslmode=require")


DATABASE_URL = get_async_database_url()
# Supavisor transaction pooler (port 6543) does not support asyncpg prepared statements.
_connect_args = {"statement_cache_size": 0} if ":6543/" in DATABASE_URL else {}

engine = create_async_engine(
    DATABASE_URL,
    pool_size=6, # number of connections in pool
    max_overflow=10, # extra connections allowed beyond pool_size if all 6 are busy,
    pool_pre_ping=True,
    pool_recycle=300,
    connect_args=_connect_args,
)
session_maker = async_sessionmaker(engine, expire_on_commit=False)

# To get session to interact with the DB when needed
async def get_async_session() -> AsyncGenerator[AsyncSession, None]:
    async with session_maker() as session:
        yield session
    '''
        get_async_session() runs
            ↓
        hits yield → pauses, hands session to FastAPI
            ↓
        FastAPI runs the route using the session
            ↓
        route finishes
            ↓
        FastAPI signals back → function resumes
            ↓
        async with closes the session → function done
    '''

# Creates the table according to the schema defined in : models.py
async def create_all_tables():
    async with engine.begin() as e:
        await e.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await e.run_sync(Base.metadata.create_all)
    '''
    engine : a connection pool. By default it has 5 connections
    engine.begin() : picks up a connection to use it 
    await : it works same as async as making connection takes time. App can handle other things while waiting for it.
    '''
    