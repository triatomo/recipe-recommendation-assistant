import logging
from typing import Protocol

from haystack.dataclasses import ChatMessage

from whats_for_dinner.recipes.embeddings import QueryEmbedder
from whats_for_dinner.recipes.models import RecipeMatch
from whats_for_dinner.recommendation.errors import (
    EmptyIngredientsError,
    InvalidAnswerError,
    NoRecipesAvailableError,
)
from whats_for_dinner.recommendation.models import GeneratedAnswer, RecipeSource, Recommendation
from whats_for_dinner.recommendation.prompts import build_messages

logger = logging.getLogger(__name__)


class RecipeFinder(Protocol):
    async def find_similar(self, query_embedding: list[float], top_k: int) -> list[RecipeMatch]: ...


class RecipeWriter(Protocol):
    async def write(self, messages: list[ChatMessage]) -> GeneratedAnswer: ...


class RecipeRecommender:
    """Recommends a recipe for a list of ingredients: retrieve candidates, then let the model
    choose one and write it up."""

    def __init__(
        self,
        query_embedder: QueryEmbedder,
        recipe_finder: RecipeFinder,
        writer: RecipeWriter,
        top_k: int,
    ) -> None:
        """Create the recommender.

        Args:
            query_embedder: Embeds the user's ingredients for the similarity search.
            recipe_finder: Finds the stored recipes closest to that embedding.
            writer: Chooses one of the retrieved recipes and writes the answer.
            top_k: How many candidate recipes to retrieve and offer to the writer.
        """
        self._query_embedder = query_embedder
        self._recipe_finder = recipe_finder
        self._writer = writer
        self._top_k = top_k

    async def recommend(self, ingredients: str) -> Recommendation:
        """Recommend a recipe for the given ingredients.

        Args:
            ingredients: Free text describing what the user has, e.g. "chicken, rice, soy sauce".

        Returns:
            The recipe as Markdown, the dataset recipe it is based on, and all candidates.

        Raises:
            EmptyIngredientsError: If the ingredients are blank.
            NoRecipesAvailableError: If the store has no recipes (ingestion has not run).
            InvalidAnswerError: If the model's answer is empty, malformed, or based on a recipe
                that was not among the candidates.
        """
        query = ingredients.strip()
        if not query:
            raise EmptyIngredientsError("Describe at least one ingredient")

        query_embedding = await self._query_embedder.embed(query)
        matches = await self._recipe_finder.find_similar(query_embedding, top_k=self._top_k)
        if not matches:
            raise NoRecipesAvailableError("No recipes are stored; run `whats-for-dinner ingest`")

        candidates = [to_source(match) for match in matches]
        logger.info("Candidate recipes: %s", describe(candidates))

        answer = await self._writer.write(build_messages(query, matches))
        source = find_candidate(answer.source_file, candidates)
        logger.info("Answer based on: %s", describe([source]))

        return Recommendation(
            recipe_markdown=answer.recipe_markdown,
            source=source,
            candidates=candidates,
        )


def to_source(match: RecipeMatch) -> RecipeSource:
    return RecipeSource(
        source_file=match.recipe.source_file,
        title=match.recipe.title,
        score=match.score,
    )


def find_candidate(source_file: str, candidates: list[RecipeSource]) -> RecipeSource:
    # The model may only answer from the recipes it was given; anything else means its
    # answer is not grounded in the dataset and must not be returned as if it were
    for candidate in candidates:
        if candidate.source_file == source_file:
            return candidate
    offered = ", ".join(candidate.source_file for candidate in candidates)
    raise InvalidAnswerError(
        f"The model based its answer on {source_file!r}, which was not offered ({offered})"
    )


def describe(sources: list[RecipeSource]) -> str:
    # The challenge asks for the source recipes to be visible in the log. They go into the
    # message itself, because the default log format does not print `extra` fields.
    return ", ".join(f"{s.title} ({s.source_file}, {s.score:.2f})" for s in sources)
