import logging

import pytest
from haystack.dataclasses import ChatMessage

from whats_for_dinner.recipes.models import Recipe, RecipeMatch
from whats_for_dinner.recommendation.errors import EmptyIngredientsError, NoRecipesAvailableError
from whats_for_dinner.recommendation.models import RecipeSource
from whats_for_dinner.recommendation.service import RecipeRecommender

PESTO = Recipe(
    source_file="13.txt",
    title="Pesto Pasta",
    ingredients=["8 oz pasta", "2 cups fresh basil leaves"],
    instructions=["Cook pasta.", "Toss with pesto."],
)
TOMATO = Recipe(
    source_file="02.txt",
    title="Easy Tomato Pasta",
    ingredients=["8 oz pasta", "1 can diced tomatoes"],
    instructions=["Cook pasta.", "Add tomatoes."],
)


class FakeQueryEmbedder:
    def __init__(self) -> None:
        self.texts: list[str] = []

    async def embed(self, text: str) -> list[float]:
        self.texts.append(text)
        return [1.0, 0.0, 0.0]


class FakeRecipeFinder:
    def __init__(self, matches: list[RecipeMatch]) -> None:
        self.matches = matches
        self.top_k: int | None = None

    async def find_similar(self, query_embedding: list[float], top_k: int) -> list[RecipeMatch]:
        self.top_k = top_k
        return self.matches[:top_k]


class FakeWriter:
    def __init__(self) -> None:
        self.messages: list[ChatMessage] | None = None

    async def write(self, messages: list[ChatMessage]) -> str:
        self.messages = messages
        return "# Pesto Pasta\n..."


def make_recommender(
    matches: list[RecipeMatch], top_k: int = 3
) -> tuple[RecipeRecommender, FakeQueryEmbedder, FakeRecipeFinder, FakeWriter]:
    embedder, finder, writer = FakeQueryEmbedder(), FakeRecipeFinder(matches), FakeWriter()
    return RecipeRecommender(embedder, finder, writer, top_k=top_k), embedder, finder, writer


@pytest.mark.anyio
async def test_returns_generated_recipe_with_its_sources() -> None:
    matches = [RecipeMatch(recipe=PESTO, score=0.82), RecipeMatch(recipe=TOMATO, score=0.61)]
    recommender, _, _, _ = make_recommender(matches)

    recommendation = await recommender.recommend("pasta and basil")

    assert recommendation.recipe_markdown == "# Pesto Pasta\n..."
    assert recommendation.sources == [
        RecipeSource(source_file="13.txt", title="Pesto Pasta", score=0.82),
        RecipeSource(source_file="02.txt", title="Easy Tomato Pasta", score=0.61),
    ]


@pytest.mark.anyio
async def test_searches_with_trimmed_ingredients_and_configured_top_k() -> None:
    recommender, embedder, finder, _ = make_recommender(
        [RecipeMatch(recipe=PESTO, score=0.8)], top_k=2
    )

    await recommender.recommend("  pasta and basil \n")

    assert embedder.texts == ["pasta and basil"]
    assert finder.top_k == 2


@pytest.mark.anyio
async def test_prompt_contains_the_ingredients_and_every_retrieved_recipe() -> None:
    matches = [RecipeMatch(recipe=PESTO, score=0.82), RecipeMatch(recipe=TOMATO, score=0.61)]
    recommender, _, _, writer = make_recommender(matches)

    await recommender.recommend("pasta and basil")

    assert writer.messages is not None
    user_text = writer.messages[-1].text or ""
    assert "pasta and basil" in user_text
    assert "Pesto Pasta" in user_text
    assert "Easy Tomato Pasta" in user_text


@pytest.mark.anyio
@pytest.mark.parametrize("ingredients", ["", "   ", "\n\t"])
async def test_blank_ingredients_are_rejected_before_any_call(ingredients: str) -> None:
    recommender, embedder, _, writer = make_recommender([RecipeMatch(recipe=PESTO, score=0.8)])

    with pytest.raises(EmptyIngredientsError):
        await recommender.recommend(ingredients)

    assert embedder.texts == []
    assert writer.messages is None


@pytest.mark.anyio
async def test_empty_store_fails_before_generating() -> None:
    recommender, _, _, writer = make_recommender([])

    with pytest.raises(NoRecipesAvailableError, match="ingest"):
        await recommender.recommend("pasta")

    assert writer.messages is None


@pytest.mark.anyio
async def test_source_recipes_are_logged(caplog: pytest.LogCaptureFixture) -> None:
    recommender, _, _, _ = make_recommender([RecipeMatch(recipe=PESTO, score=0.82)])

    with caplog.at_level(logging.INFO, logger="whats_for_dinner.recommendation.service"):
        await recommender.recommend("pasta and basil")

    assert "Pesto Pasta (13.txt, 0.82)" in caplog.text
