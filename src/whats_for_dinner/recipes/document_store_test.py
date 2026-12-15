import pytest
from haystack import Document

from whats_for_dinner.config import Settings
from whats_for_dinner.recipes.document_store import create_recipe_document_store

TEST_TABLE = "recipes_document_store_test"


@pytest.mark.anyio
async def test_store_creates_table_and_round_trips_documents(database_settings: Settings) -> None:
    store = create_recipe_document_store(database_settings, table_name=TEST_TABLE)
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
