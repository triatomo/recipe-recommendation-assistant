from collections.abc import AsyncIterator

import httpx
import httpx2  # the OpenAI SDK's own HTTP client, used in its error types
import openai
import pytest
from haystack.document_stores.errors import DocumentStoreError

from whats_for_dinner.api.routes import MAX_INGREDIENTS_LENGTH, get_recommender
from whats_for_dinner.main import create_app
from whats_for_dinner.recommendation.errors import (
    EmptyIngredientsError,
    InvalidAnswerError,
    NoRecipesAvailableError,
)
from whats_for_dinner.recommendation.models import RecipeSource, Recommendation
from whats_for_dinner.recommendation.service import RecipeRecommender

PESTO = RecipeSource(source_file="13.txt", title="Pesto Pasta", score=0.82)
TOMATO = RecipeSource(source_file="02.txt", title="Easy Tomato Pasta", score=0.61)
RECOMMENDATION = Recommendation(
    recipe_markdown="# Pesto Pasta\n## Ingredients\n- 8 oz pasta",
    source=PESTO,
    candidates=[PESTO, TOMATO],
)


class StubRecommender(RecipeRecommender):
    """Returns a fixed result or raises a fixed error, so these tests cover only the HTTP layer."""

    def __init__(self, outcome: Recommendation | Exception) -> None:
        self.outcome = outcome
        self.received: list[str] = []

    async def recommend(self, ingredients: str) -> Recommendation:
        self.received.append(ingredients)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


@pytest.fixture
def stub() -> StubRecommender:
    return StubRecommender(RECOMMENDATION)


@pytest.fixture
async def client(stub: StubRecommender) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app()
    app.dependency_overrides[get_recommender] = lambda: stub
    # ASGITransport does not run the lifespan, so no settings, database or OpenAI are needed
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


@pytest.mark.anyio
async def test_returns_recipe_source_and_candidates(
    client: httpx.AsyncClient, stub: StubRecommender
) -> None:
    response = await client.post("/recommend_recipe", data={"ingredients": "pasta and basil"})

    assert response.status_code == 200
    assert response.json() == {
        "recipe_markdown": "# Pesto Pasta\n## Ingredients\n- 8 oz pasta",
        "source": {"source_file": "13.txt", "title": "Pesto Pasta", "score": 0.82},
        "candidates": [
            {"source_file": "13.txt", "title": "Pesto Pasta", "score": 0.82},
            {"source_file": "02.txt", "title": "Easy Tomato Pasta", "score": 0.61},
        ],
    }
    assert stub.received == ["pasta and basil"]


@pytest.mark.anyio
async def test_missing_ingredients_field_is_a_validation_error(client: httpx.AsyncClient) -> None:
    response = await client.post("/recommend_recipe", data={})

    assert response.status_code == 422


@pytest.mark.anyio
async def test_overlong_ingredients_are_rejected_before_the_service(
    client: httpx.AsyncClient, stub: StubRecommender
) -> None:
    too_long = "a" * (MAX_INGREDIENTS_LENGTH + 1)

    response = await client.post("/recommend_recipe", data={"ingredients": too_long})

    assert response.status_code == 422
    assert stub.received == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("error", "status", "message"),
    [
        (EmptyIngredientsError("Describe at least one ingredient"), 400, "Describe at least"),
        (NoRecipesAvailableError("No recipes are stored"), 503, "No recipes are stored"),
        (DocumentStoreError("connection refused at 10.0.0.1"), 503, "database is unavailable"),
        (InvalidAnswerError("based on '07.txt'"), 502, "07.txt"),
        (
            openai.APIConnectionError(request=httpx2.Request("POST", "https://api.openai.com")),
            502,
            "language model service failed",
        ),
    ],
)
async def test_errors_map_to_http_responses(
    client: httpx.AsyncClient,
    stub: StubRecommender,
    error: Exception,
    status: int,
    message: str,
) -> None:
    stub.outcome = error

    response = await client.post("/recommend_recipe", data={"ingredients": "pasta"})

    assert response.status_code == status
    assert message in response.json()["error"]


@pytest.mark.anyio
async def test_database_details_are_not_leaked(
    client: httpx.AsyncClient, stub: StubRecommender
) -> None:
    stub.outcome = DocumentStoreError("connection refused at 10.0.0.1")

    response = await client.post("/recommend_recipe", data={"ingredients": "pasta"})

    assert "10.0.0.1" not in response.text
