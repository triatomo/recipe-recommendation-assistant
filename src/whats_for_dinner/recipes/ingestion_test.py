import zipfile
from pathlib import Path

import pytest
from haystack import Document
from pydantic import SecretStr

from whats_for_dinner.config import Settings
from whats_for_dinner.recipes.document_store import create_recipe_document_store
from whats_for_dinner.recipes.errors import NoRecipesFoundError, RecipeParseError
from whats_for_dinner.recipes.ingestion import ingest_recipes, read_recipe_files
from whats_for_dinner.recipes.repository import RecipeRepository

TEST_TABLE = "recipes_ingestion_test"


class FakeEmbedder:
    """Gives every document the same 3-dimensional embedding, without calling OpenAI."""

    def __init__(self) -> None:
        self.calls = 0

    async def embed(self, documents: list[Document]) -> list[Document]:
        self.calls += 1
        return [
            Document(
                id=document.id,
                content=document.content,
                meta=document.meta,
                embedding=[1.0, 0.0, 0.0],
            )
            for document in documents
        ]


def write_zip(path: Path, files: dict[str, str]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return path


def test_reads_only_recipe_text_files(tmp_path: Path) -> None:
    zip_path = write_zip(
        tmp_path / "data.zip",
        {
            "data/recipes/02.txt": "second",
            "data/recipes/01.txt": "first",
            "data/example_food_photos/food1.webp": "not a recipe",
            "__MACOSX/data/recipes/._01.txt": "macOS metadata",
        },
    )

    recipe_files = read_recipe_files(zip_path)

    assert [(file.name, file.text) for file in recipe_files] == [
        ("01.txt", "first"),
        ("02.txt", "second"),
    ]


def test_dataset_contains_twenty_recipes(data_zip_path: Path) -> None:
    assert len(read_recipe_files(data_zip_path)) == 20


@pytest.mark.anyio
async def test_archive_without_recipes_is_rejected(tmp_path: Path) -> None:
    zip_path = write_zip(tmp_path / "empty.zip", {"data/readme.txt": "nothing here"})
    embedder = FakeEmbedder()

    with pytest.raises(NoRecipesFoundError):
        await ingest_recipes(zip_path, embedder, repository=unused_repository())

    assert embedder.calls == 0


@pytest.mark.anyio
async def test_malformed_recipe_aborts_before_embedding(tmp_path: Path) -> None:
    zip_path = write_zip(tmp_path / "bad.zip", {"data/recipes/01.txt": "Toast\nno sections"})
    embedder = FakeEmbedder()

    with pytest.raises(RecipeParseError):
        await ingest_recipes(zip_path, embedder, repository=unused_repository())

    assert embedder.calls == 0


@pytest.mark.anyio
async def test_ingesting_twice_keeps_one_copy_of_each_recipe(
    data_zip_path: Path, database_settings: Settings
) -> None:
    store = create_recipe_document_store(database_settings, table_name=TEST_TABLE)
    repository = RecipeRepository(store)

    try:
        first_run = await ingest_recipes(data_zip_path, FakeEmbedder(), repository)
        second_run = await ingest_recipes(data_zip_path, FakeEmbedder(), repository)
        stored = await repository.count()
    finally:
        await store.delete_table_async()
        await store.close_async()

    assert first_run == second_run == 20
    assert stored == 20


def unused_repository() -> RecipeRepository:
    # These tests fail before anything is saved; the store connects lazily, so it is never used
    settings = Settings(
        database_url=SecretStr("postgresql://unused"),
        openai_api_key=SecretStr("unused"),
    )
    return RecipeRepository(create_recipe_document_store(settings, table_name=TEST_TABLE))
