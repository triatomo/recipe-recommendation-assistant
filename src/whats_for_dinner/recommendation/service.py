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

NO_FIT_NOTE = (
    "_None of the recipes in the dataset uses these ingredients; this is the closest match._"
)


class RecipeFinder(Protocol):
    async def find_similar(self, query_embedding: list[float], top_k: int) -> list[RecipeMatch]: ...


class RecipeWriter(Protocol):
    async def write(self, messages: list[ChatMessage]) -> GeneratedAnswer: ...


class ImageIngredientReader(Protocol):
    async def read(self, image: bytes) -> list[str]: ...


class TextIngredientReader(Protocol):
    async def read(self, text: str) -> list[str]: ...


class RecipeRecommender:
    """Recommends a recipe for a list of ingredients: retrieve candidates, then let the model
    choose one and write it up."""

    def __init__(
        self,
        query_embedder: QueryEmbedder,
        recipe_finder: RecipeFinder,
        writer: RecipeWriter,
        image_reader: ImageIngredientReader,
        text_reader: TextIngredientReader,
        top_k: int,
    ) -> None:
        """Create the recommender.

        Args:
            query_embedder: Embeds the user's ingredients for the similarity search.
            recipe_finder: Finds the stored recipes closest to that embedding.
            writer: Chooses one of the retrieved recipes and writes the answer.
            image_reader: Recognises ingredients in an uploaded photo.
            text_reader: Finds the food ingredients in the user's text, to reject non-food input.
            top_k: How many candidate recipes to retrieve and offer to the writer.
        """
        self._query_embedder = query_embedder
        self._recipe_finder = recipe_finder
        self._writer = writer
        self._image_reader = image_reader
        self._text_reader = text_reader
        self._top_k = top_k

    async def recommend(self, ingredients: str, image: bytes | None = None) -> Recommendation:
        """Recommend a recipe for the given ingredients, a photo of them, or both.

        Args:
            ingredients: Free text describing what the user has, e.g. "chicken, rice, soy sauce".
                May be blank when an image is given. Only the food found in it is searched.
            image: Optional photo of the ingredients; the food recognised in it is searched
                together with the food from the text.

        Returns:
            The recipe as Markdown (with a "closest match" note when none of the user's
            ingredients is in it), the dataset recipe it is based on, the matched ingredients,
            all candidates, and the food found in the text and the image.

        Raises:
            EmptyIngredientsError: If there is neither text nor a photo, or neither names any
                food.
            ImageProcessingError: If the image is too large or not a readable image.
            NoRecipesAvailableError: If the store has no recipes (ingestion has not run).
            InvalidAnswerError: If a model's answer is empty or malformed, or the recipe answer is
                based on a recipe that was not among the candidates.
        """
        text = ingredients.strip()
        image_ingredients = await self._read_image(image)
        if not text and not image_ingredients:
            raise EmptyIngredientsError(
                "Describe at least one ingredient, or upload a photo that shows some"
            )

        # Only the extracted food is searched and shown to the writer: words that are not food
        # ("car tyres", "I have some") would pull the search away from the ingredients
        text_ingredients = await self._read_text(text)
        query = ", ".join([*text_ingredients, *image_ingredients])
        if not query:
            raise EmptyIngredientsError(
                "No food ingredients found; describe what you have, e.g. "
                '"chicken, rice and soy sauce", or upload a photo of it'
            )

        logger.info("Searching for: %s", query)
        query_embedding = await self._query_embedder.embed(query)
        matches = await self._recipe_finder.find_similar(query_embedding, top_k=self._top_k)
        if not matches:
            raise NoRecipesAvailableError("No recipes are stored; run `whats-for-dinner ingest`")

        candidates = [to_source(match) for match in matches]
        logger.info("Candidate recipes: %s", describe(candidates))

        answer = await self._writer.write(build_messages(query, matches))
        source = find_candidate(answer.source_file, candidates)
        logger.info("Answer based on: %s", describe([source]))
        logger.info("Matching ingredients: %s", ", ".join(answer.matched_ingredients) or "none")

        recipe_markdown = answer.recipe_markdown
        if not answer.matched_ingredients:
            # Decided here rather than left to the prompt: the model reliably fills a required
            # field but often skipped an optional "none fits" sentence
            recipe_markdown = add_no_fit_note(recipe_markdown)

        return Recommendation(
            recipe_markdown=recipe_markdown,
            source=source,
            matched_ingredients=answer.matched_ingredients,
            candidates=candidates,
            text_ingredients=text_ingredients,
            image_ingredients=image_ingredients,
        )

    async def _read_image(self, image: bytes | None) -> list[str]:
        if image is None:
            return []

        recognised = await self._image_reader.read(image)
        logger.info("Ingredients recognised in the image: %s", ", ".join(recognised) or "none")
        return recognised

    async def _read_text(self, text: str) -> list[str]:
        if not text:
            return []

        found = await self._text_reader.read(text)
        logger.info("Food ingredients in the text: %s", ", ".join(found) or "none")
        return found


def add_no_fit_note(recipe_markdown: str) -> str:
    # Under the title when there is one, so the recipe still opens with its name
    title, _, rest = recipe_markdown.partition("\n")
    if not title.startswith("# "):
        return f"{NO_FIT_NOTE}\n\n{recipe_markdown}"
    return "\n\n".join(part for part in (title, NO_FIT_NOTE, rest) if part)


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
