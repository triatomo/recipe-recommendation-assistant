"""Run one real recommendation through the service, to try it before the API exists.

Usage (from the repo root, with Postgres running and the recipes ingested):
    uv run python scripts/try_recommendation.py "chicken, rice and soy sauce"

Calls OpenAI twice (one embedding, one chat completion).
"""

import argparse
import asyncio
import logging

from whats_for_dinner.config import get_settings
from whats_for_dinner.recipes.document_store import create_recipe_document_store
from whats_for_dinner.recipes.embeddings import OpenAIQueryEmbedder
from whats_for_dinner.recipes.repository import RecipeRepository
from whats_for_dinner.recommendation.service import RecipeRecommender
from whats_for_dinner.recommendation.writer import OpenAIRecipeWriter


async def recommend(ingredients: str) -> None:
    settings = get_settings()
    store = create_recipe_document_store(settings)
    embedder = OpenAIQueryEmbedder(settings)
    writer = OpenAIRecipeWriter(settings)
    recommender = RecipeRecommender(embedder, RecipeRepository(store), writer, top_k=settings.top_k)
    try:
        recommendation = await recommender.recommend(ingredients)
    finally:
        await embedder.close()
        await writer.close()
        await store.close_async()

    print(recommendation.recipe_markdown)
    source = recommendation.source
    print(f"\nBased on: {source.title} ({source.source_file}), similarity {source.score:.2f}")
    print("Candidates:")
    for candidate in recommendation.candidates:
        print(f"- {candidate.title} ({candidate.source_file}), similarity {candidate.score:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one real recommendation through the service.")
    parser.add_argument("ingredients", help='What you have, e.g. "chicken, rice and soy sauce"')
    ingredients: str = parser.parse_args().ingredients
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    asyncio.run(recommend(ingredients))


if __name__ == "__main__":
    main()
