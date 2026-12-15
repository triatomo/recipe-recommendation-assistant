import os
from pathlib import Path

import psycopg
import pytest
from pydantic import SecretStr

from whats_for_dinner.config import Settings

# Same database as docker-compose.yml, so database tests run without a .env
LOCAL_DATABASE_URL = "postgresql://pipeline:pipeline-pass@localhost:5432/challenge"
REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def anyio_backend() -> str:
    # anyio would otherwise also run every async test on trio, which is not installed
    return "asyncio"


@pytest.fixture
def data_zip_path() -> Path:
    return REPO_ROOT / "data.zip"


@pytest.fixture
def database_settings() -> Settings:
    """Settings for tests against the local Postgres; skips the test if it is not running."""
    database_url = os.environ.get("DATABASE_URL", LOCAL_DATABASE_URL)
    if not database_is_reachable(database_url):
        pytest.skip("Postgres is not running; start it with `docker compose up -d`")

    return Settings(
        database_url=SecretStr(database_url),
        # Database tests never call OpenAI; small vectors keep fake embeddings readable
        openai_api_key=SecretStr("unused"),
        embedding_dimension=3,
    )


def database_is_reachable(url: str) -> bool:
    try:
        with psycopg.connect(url, connect_timeout=2):
            return True
    except psycopg.OperationalError:
        return False
