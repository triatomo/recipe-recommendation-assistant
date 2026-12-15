import os

import psycopg
import pytest
from haystack import Document
from pydantic import SecretStr

from whats_for_dinner.config import Settings
from whats_for_dinner.recipes.document_store import create_recipe_document_store

# Same database as docker-compose.yml, so the test runs without a .env
LOCAL_DATABASE_URL = "postgresql://pipeline:pipeline-pass@localhost:5432/challenge"
TEST_TABLE = "recipes_document_store_test"


def database_url() -> str:
    return os.environ.get("DATABASE_URL", LOCAL_DATABASE_URL)


def database_is_reachable(url: str) -> bool:
    try:
        with psycopg.connect(url, connect_timeout=2):
            return True
    except psycopg.OperationalError:
        return False


pytestmark = pytest.mark.skipif(
    not database_is_reachable(database_url()),
    reason="Postgres is not running; start it with `docker compose up -d`",
)


@pytest.mark.anyio
async def test_store_creates_table_and_round_trips_documents() -> None:
    settings = Settings(
        database_url=SecretStr(database_url()),
        openai_api_key=SecretStr("unused"),
        embedding_dimension=3,
    )
    store = create_recipe_document_store(settings, table_name=TEST_TABLE)
    recipe = Document(
        content="Pesto Pasta",
        embedding=[0.1, 0.2, 0.3],
        meta={"source_file": "13.txt"},
    )

    try:
        written = await store.write_documents_async([recipe])
        stored = await store.filter_documents_async()
    finally:
        await store.delete_table_async()
        await store.close_async()

    assert written == 1
    assert [document.content for document in stored] == ["Pesto Pasta"]
    assert stored[0].meta["source_file"] == "13.txt"
    assert stored[0].embedding == pytest.approx([0.1, 0.2, 0.3])
