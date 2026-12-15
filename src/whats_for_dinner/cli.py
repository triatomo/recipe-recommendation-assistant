import argparse
import asyncio
import logging
import sys
from pathlib import Path

import openai
from haystack.document_stores.errors import DocumentStoreError
from pydantic import BaseModel

from whats_for_dinner.config import get_settings
from whats_for_dinner.recipes.document_store import create_recipe_document_store
from whats_for_dinner.recipes.embeddings import OpenAIRecipeEmbedder
from whats_for_dinner.recipes.errors import RecipeDataError
from whats_for_dinner.recipes.ingestion import DEFAULT_RECIPES_ZIP, ingest_recipes
from whats_for_dinner.recipes.repository import RecipeRepository


class IngestArguments(BaseModel):
    zip_path: Path


def main() -> None:
    """Entry point of the `whats-for-dinner` command."""
    parser = build_parser()
    namespace = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    # argparse only offers untyped attributes; validate them into a typed model once
    arguments = IngestArguments.model_validate(vars(namespace))
    try:
        count = asyncio.run(run_ingest(arguments.zip_path))
    except (RecipeDataError, FileNotFoundError) as error:
        sys.exit(f"Ingestion failed: {error}")
    except openai.APIError as error:
        # Typically a wrong OPENAI_API_KEY or no network; the traceback adds nothing for a CLI user
        sys.exit(f"Ingestion failed calling OpenAI: {error.message}")
    except DocumentStoreError as error:
        # Almost always Postgres not running, the most likely first-run mistake
        sys.exit(
            f"Ingestion failed: could not use the recipe database ({error}). "
            "Is Postgres running? Start it with `docker compose up -d`."
        )

    print(f"Ingested {count} recipes from {arguments.zip_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="whats-for-dinner")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="Load the recipe dataset into Postgres")
    ingest.add_argument(
        "--zip-path",
        type=Path,
        default=DEFAULT_RECIPES_ZIP,
        help="Recipe dataset archive (default: data.zip)",
    )
    return parser


async def run_ingest(zip_path: Path) -> int:
    settings = get_settings()
    store = create_recipe_document_store(settings)
    embedder = OpenAIRecipeEmbedder(settings)
    try:
        return await ingest_recipes(zip_path, embedder, RecipeRepository(store))
    finally:
        await embedder.close()
        await store.close_async()
