"""Run one real recommendation through the service, to try it before the API exists.

Usage (from the repo root, with Postgres running and the recipes ingested):
    uv run python scripts/try_recommendation.py "chicken, rice and soy sauce"
    uv run python scripts/try_recommendation.py "" --image data/example_food_photos/food1.webp

Calls OpenAI three times with text (a food check, one embedding, one chat completion), plus
once more with --image.
"""

import argparse
import asyncio
import logging
from pathlib import Path

from whats_for_dinner.config import get_settings
from whats_for_dinner.recipes.document_store import create_recipe_document_store
from whats_for_dinner.recipes.embeddings import OpenAIQueryEmbedder
from whats_for_dinner.recipes.repository import RecipeRepository
from whats_for_dinner.recommendation.image_ingredients import OpenAIImageIngredientReader
from whats_for_dinner.recommendation.service import RecipeRecommender
from whats_for_dinner.recommendation.text_ingredients import OpenAITextIngredientReader
from whats_for_dinner.recommendation.writer import OpenAIRecipeWriter


async def recommend(ingredients: str, image: bytes | None) -> None:
    settings = get_settings()
    store = create_recipe_document_store(settings)
    embedder = OpenAIQueryEmbedder(settings)
    writer = OpenAIRecipeWriter(settings)
    image_reader = OpenAIImageIngredientReader(settings)
    text_reader = OpenAITextIngredientReader(settings)
    recommender = RecipeRecommender(
        embedder, RecipeRepository(store), writer, image_reader, text_reader, top_k=settings.top_k
    )
    try:
        recommendation = await recommender.recommend(ingredients, image)
    finally:
        await embedder.close()
        await writer.close()
        await image_reader.close()
        await text_reader.close()
        await store.close_async()

    if recommendation.text_ingredients:
        print(f"Food in the text: {', '.join(recommendation.text_ingredients)}")
    if recommendation.image_ingredients:
        print(f"Recognised in the image: {', '.join(recommendation.image_ingredients)}\n")
    print(recommendation.recipe_markdown)
    source = recommendation.source
    print(f"\nBased on: {source.title} ({source.source_file}), similarity {source.score:.2f}")
    print(f"Matching ingredients: {', '.join(recommendation.matched_ingredients) or 'none'}")
    print("Candidates:")
    for candidate in recommendation.candidates:
        print(f"- {candidate.title} ({candidate.source_file}), similarity {candidate.score:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one real recommendation through the service.")
    parser.add_argument("ingredients", help='What you have, e.g. "chicken, rice and soy sauce"')
    parser.add_argument("--image", type=Path, help="Optional photo of the ingredients")
    arguments = parser.parse_args()
    ingredients: str = arguments.ingredients
    image_path: Path | None = arguments.image
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    image = image_path.read_bytes() if image_path is not None else None
    asyncio.run(recommend(ingredients, image))


if __name__ == "__main__":
    main()
