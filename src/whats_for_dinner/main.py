import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import openai
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from haystack.document_stores.errors import DocumentStoreError

from whats_for_dinner.api.routes import router
from whats_for_dinner.config import Settings, get_settings
from whats_for_dinner.recipes.document_store import create_recipe_document_store
from whats_for_dinner.recipes.embeddings import OpenAIQueryEmbedder, OpenAIRecipeEmbedder
from whats_for_dinner.recipes.ingestion import DEFAULT_RECIPES_ZIP, ingest_recipes
from whats_for_dinner.recipes.repository import RecipeRepository
from whats_for_dinner.recommendation.errors import (
    EmptyIngredientsError,
    ImageProcessingError,
    InvalidAnswerError,
    NoRecipesAvailableError,
)
from whats_for_dinner.recommendation.image_ingredients import OpenAIImageIngredientReader
from whats_for_dinner.recommendation.service import RecipeRecommender
from whats_for_dinner.recommendation.text_ingredients import OpenAITextIngredientReader
from whats_for_dinner.recommendation.writer import OpenAIRecipeWriter

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    # Clients are created once and shared by all requests, then closed on shutdown
    settings = get_settings()
    store = create_recipe_document_store(settings)
    repository = RecipeRepository(store)
    embedder = OpenAIQueryEmbedder(settings)
    writer = OpenAIRecipeWriter(settings)
    image_reader = OpenAIImageIngredientReader(settings)
    text_reader = OpenAITextIngredientReader(settings)
    app.state.recommender = RecipeRecommender(
        embedder, repository, writer, image_reader, text_reader, top_k=settings.top_k
    )
    try:
        await ingest_dataset(settings, repository)
        yield
    finally:
        await embedder.close()
        await writer.close()
        await image_reader.close()
        await text_reader.close()
        await store.close_async()


async def ingest_dataset(settings: Settings, repository: RecipeRepository) -> None:
    # The recipes are loaded on every startup, so the API never starts with an empty or stale
    # store. Re-running is safe (recipes are overwritten by id) and re-embeds only 20 recipes.
    # A failure (database down, wrong key, broken data.zip) stops the app from starting,
    # rather than serving requests it cannot answer.
    embedder = OpenAIRecipeEmbedder(settings)
    try:
        count = await ingest_recipes(DEFAULT_RECIPES_ZIP, embedder, repository)
    finally:
        await embedder.close()
    logger.info("Ingested %d recipes from %s", count, DEFAULT_RECIPES_ZIP)


def create_app() -> FastAPI:
    """Create the API application.

    Returns:
        The app, with the recommendation route and the mapping from domain errors to HTTP
        responses. Settings are only read when the app starts, not when it is created.
    """
    configure_logging()
    app = FastAPI(title="What's for Dinner", lifespan=lifespan)
    app.include_router(router)

    app.add_exception_handler(EmptyIngredientsError, bad_request)
    app.add_exception_handler(ImageProcessingError, bad_request)
    app.add_exception_handler(NoRecipesAvailableError, service_unavailable)
    app.add_exception_handler(DocumentStoreError, database_unavailable)
    app.add_exception_handler(InvalidAnswerError, bad_gateway)
    app.add_exception_handler(openai.APIError, openai_failed)
    return app


def configure_logging() -> None:
    # Uvicorn only configures its own loggers. Without a root handler, this app's INFO lines,
    # including which recipes an answer is based on, would be dropped.
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


async def bad_request(request: Request, error: Exception) -> JSONResponse:
    return JSONResponse(status_code=400, content={"error": str(error)})


async def service_unavailable(request: Request, error: Exception) -> JSONResponse:
    return JSONResponse(status_code=503, content={"error": str(error)})


async def database_unavailable(request: Request, error: Exception) -> JSONResponse:
    # The store's message can include SQL details; log it, but keep the response generic
    logger.exception("Recipe store failed")
    return JSONResponse(status_code=503, content={"error": "The recipe database is unavailable"})


async def bad_gateway(request: Request, error: Exception) -> JSONResponse:
    logger.warning("Unusable answer from the chat model: %s", error)
    return JSONResponse(status_code=502, content={"error": str(error)})


async def openai_failed(request: Request, error: Exception) -> JSONResponse:
    # Logged in full for us; the client only learns that the upstream call failed
    logger.exception("OpenAI request failed")
    return JSONResponse(status_code=502, content={"error": "The language model service failed"})


app = create_app()
