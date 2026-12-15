from dataclasses import replace

import pytest

from whats_for_dinner.recipes.documents import from_document, to_document, to_match
from whats_for_dinner.recipes.models import Recipe

RECIPE = Recipe(
    source_file="13.txt",
    title="Pesto Pasta",
    ingredients=["8 oz pasta", "2 cups fresh basil leaves"],
    instructions=["Cook pasta.", "Toss with pesto."],
)


def test_document_id_is_stable_per_source_file() -> None:
    renamed = RECIPE.model_copy(update={"title": "Basil Pesto Pasta"})

    assert to_document(RECIPE).id == "recipe-13"
    assert to_document(renamed).id == "recipe-13"


def test_only_title_and_ingredients_are_embedded() -> None:
    document = to_document(RECIPE)

    assert document.content == "Pesto Pasta\nIngredients: 8 oz pasta; 2 cups fresh basil leaves"
    assert "Toss with pesto." not in (document.content or "")


def test_recipe_round_trips_through_document() -> None:
    assert from_document(to_document(RECIPE)) == RECIPE


def test_search_result_becomes_a_scored_match() -> None:
    document = replace(to_document(RECIPE), score=0.83)

    match = to_match(document)

    assert match.recipe == RECIPE
    assert match.score == 0.83


def test_document_without_score_is_rejected() -> None:
    with pytest.raises(ValueError, match="no score"):
        to_match(to_document(RECIPE))
