from pathlib import Path

import pytest

from whats_for_dinner.recipes.errors import RecipeParseError
from whats_for_dinner.recipes.ingestion import read_recipe_files
from whats_for_dinner.recipes.parser import parse_recipe

VALID_RECIPE = """Pesto Pasta

Ingredients:

    8 oz pasta
    2 cups fresh basil leaves

Instructions:

    Cook pasta according to package instructions.
    Toss with pesto.
"""


def test_parses_title_ingredients_and_instructions() -> None:
    recipe = parse_recipe("13.txt", VALID_RECIPE)

    assert recipe.source_file == "13.txt"
    assert recipe.title == "Pesto Pasta"
    assert recipe.ingredients == ["8 oz pasta", "2 cups fresh basil leaves"]
    assert recipe.instructions == [
        "Cook pasta according to package instructions.",
        "Toss with pesto.",
    ]


def test_ignores_leading_blank_lines_and_keeps_non_ascii_text() -> None:
    recipe = parse_recipe(
        "03.txt",
        "\n\nSimple Guacamole\n\nIngredients:\n    1 jalapeño, minced\n"
        "Instructions:\n    Preheat to 375°F.\n",
    )

    assert recipe.title == "Simple Guacamole"
    assert recipe.ingredients == ["1 jalapeño, minced"]
    assert recipe.instructions == ["Preheat to 375°F."]


def test_section_headers_are_case_insensitive() -> None:
    recipe = parse_recipe("x.txt", "Toast\nINGREDIENTS:\nbread\ninstructions:\ntoast it\n")

    assert recipe.ingredients == ["bread"]
    assert recipe.instructions == ["toast it"]


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("", "empty"),
        ("   \n\n", "empty"),
        ("Toast\nIngredients:\nbread\n", "needs both"),
        ("Toast\nInstructions:\ntoast it\n", "needs both"),
        ("Toast\nInstructions:\ntoast it\nIngredients:\nbread\n", "before"),
        ("Toast\nIngredients:\nInstructions:\ntoast it\n", "empty Ingredients"),
        ("Toast\nIngredients:\nbread\nInstructions:\n", "empty Ingredients"),
    ],
)
def test_rejects_malformed_recipes(text: str, reason: str) -> None:
    with pytest.raises(RecipeParseError, match=reason):
        parse_recipe("bad.txt", text)


def test_parses_every_recipe_in_the_dataset(data_zip_path: Path) -> None:
    recipe_files = read_recipe_files(data_zip_path)

    recipes = [parse_recipe(file.name, file.text) for file in recipe_files]

    assert len(recipes) == 20
    for recipe in recipes:
        assert recipe.title
        assert recipe.ingredients
        assert recipe.instructions
        # A header leaking into a section would mean the split went wrong
        assert "Ingredients:" not in recipe.ingredients + recipe.instructions
        assert "Instructions:" not in recipe.ingredients + recipe.instructions


def test_dataset_file_with_leading_blank_line_and_non_ascii(data_zip_path: Path) -> None:
    guacamole_file = next(
        file for file in read_recipe_files(data_zip_path) if file.name == "03.txt"
    )

    recipe = parse_recipe(guacamole_file.name, guacamole_file.text)

    assert recipe.title == "Simple Guacamole"
    assert "Optional: 1 jalapeño, minced" in recipe.ingredients
