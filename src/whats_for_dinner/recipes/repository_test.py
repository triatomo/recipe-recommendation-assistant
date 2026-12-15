from dataclasses import replace

import pytest

from whats_for_dinner.config import Settings
from whats_for_dinner.recipes.document_store import create_recipe_document_store
from whats_for_dinner.recipes.documents import to_document
from whats_for_dinner.recipes.models import Recipe
from whats_for_dinner.recipes.repository import RecipeRepository

TEST_TABLE = "recipes_repository_test"


def recipe(source_file: str, title: str) -> Recipe:
    return Recipe(source_file=source_file, title=title, ingredients=["x"], instructions=["y"])


@pytest.mark.anyio
async def test_find_similar_returns_closest_recipes_first(database_settings: Settings) -> None:
    store = create_recipe_document_store(database_settings, table_name=TEST_TABLE)
    repository = RecipeRepository(store)
    # Hand-picked vectors stand in for embeddings, so the expected order is known
    documents = [
        replace(to_document(recipe("01.txt", "Chicken Stir-Fry")), embedding=[1.0, 0.0, 0.0]),
        replace(to_document(recipe("02.txt", "Tomato Pasta")), embedding=[0.0, 1.0, 0.0]),
        replace(to_document(recipe("03.txt", "Guacamole")), embedding=[0.7, 0.7, 0.0]),
    ]

    try:
        await repository.save(documents)
        matches = await repository.find_similar([1.0, 0.1, 0.0], top_k=2)
    finally:
        await store.delete_table_async()
        await store.close_async()

    assert [match.recipe.title for match in matches] == ["Chicken Stir-Fry", "Guacamole"]
    assert matches[0].score > matches[1].score
    assert matches[0].score == pytest.approx(0.995, abs=0.001)
    assert matches[0].recipe == recipe("01.txt", "Chicken Stir-Fry")
