import logging
from typing import Protocol

from haystack.dataclasses import ChatMessage

from whats_for_dinner.recipes.embeddings import QueryEmbedder
from whats_for_dinner.recipes.models import RecipeMatch
from whats_for_dinner.recommendation.errors import EmptyIngredientsError, NoRecipesAvailableError
from whats_for_dinner.recommendation.models import RecipeSource, Recommendation
from whats_for_dinner.recommendation.prompts import build_messages

logger = logging.getLogger(__name__)


class RecipeFinder(Protocol):
    async def find_similar(self, query_embedding: list[float], top_k: int) -> list[RecipeMatch]: ...


class RecipeWriter(Protocol):
    async def write(self, messages: list[ChatMessage]) -> str: ...


class RecipeRecommender:
    """Recommends a recipe for a list of ingredients: retrieve similar recipes, then generate."""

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
            writer: Generates the answer from the retrieved recipes.
            top_k: How many recipes to retrieve and give to the writer.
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
            The recipe as Markdown, and the dataset recipes it was based on.

        Raises:
            EmptyIngredientsError: If the ingredients are blank.
            NoRecipesAvailableError: If the store has no recipes (ingestion has not run).
            EmptyAnswerError: If the chat model returns no answer.
        """
        query = ingredients.strip()
        if not query:
            raise EmptyIngredientsError("Describe at least one ingredient")

        query_embedding = await self._query_embedder.embed(query)
        matches = await self._recipe_finder.find_similar(query_embedding, top_k=self._top_k)
        if not matches:
            raise NoRecipesAvailableError("No recipes are stored; run `whats-for-dinner ingest`")

        sources = [to_source(match) for match in matches]
        log_sources(sources)
        recipe_markdown = await self._writer.write(build_messages(query, matches))
        return Recommendation(recipe_markdown=recipe_markdown, sources=sources)


def to_source(match: RecipeMatch) -> RecipeSource:
    return RecipeSource(
        source_file=match.recipe.source_file,
        title=match.recipe.title,
        score=match.score,
    )


def log_sources(sources: list[RecipeSource]) -> None:
    # The challenge asks for the source recipes to be visible in the log. They go into the
    # message itself, because the default log format does not print `extra` fields.
    summary = ", ".join(f"{s.title} ({s.source_file}, {s.score:.2f})" for s in sources)
    logger.info(
        "Recommending from recipes: %s",
        summary,
        extra={"source_files": [source.source_file for source in sources]},
    )
