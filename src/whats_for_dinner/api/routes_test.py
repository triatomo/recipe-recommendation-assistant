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
    ImageProcessingError,
    InvalidAnswerError,
    NoRecipesAvailableError,
)
from whats_for_dinner.recommendation.image_ingredients import MAX_IMAGE_BYTES
from whats_for_dinner.recommendation.models import RecipeSource, Recommendation
from whats_for_dinner.recommendation.service import RecipeRecommender

PESTO = RecipeSource(source_file="13.txt", title="Pesto Pasta", score=0.82)
TOMATO = RecipeSource(source_file="02.txt", title="Easy Tomato Pasta", score=0.61)
RECOMMENDATION = Recommendation(
    recipe_markdown="# Pesto Pasta\n## Ingredients\n- 8 oz pasta",
    source=PESTO,
    matched_ingredients=["pasta", "basil"],
    candidates=[PESTO, TOMATO],
)


class StubRecommender(RecipeRecommender):
    """Returns a fixed result or raises a fixed error, so these tests cover only the HTTP layer."""

    def __init__(self, outcome: Recommendation | Exception) -> None:
        self.outcome = outcome
        self.received: list[str] = []
        self.images: list[bytes | None] = []

    async def recommend(self, ingredients: str, image: bytes | None = None) -> Recommendation:
        self.received.append(ingredients)
        self.images.append(image)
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
        "matched_ingredients": ["pasta", "basil"],
        "candidates": [
            {"source_file": "13.txt", "title": "Pesto Pasta", "score": 0.82},
            {"source_file": "02.txt", "title": "Easy Tomato Pasta", "score": 0.61},
        ],
        "text_ingredients": [],
        "image_ingredients": [],
    }
    assert stub.received == ["pasta and basil"]
    assert stub.images == [None]


@pytest.mark.anyio
async def test_uploaded_image_is_passed_on_with_the_text(
    client: httpx.AsyncClient, stub: StubRecommender
) -> None:
    response = await client.post(
        "/recommend_recipe",
        data={"ingredients": "pasta"},
        files={"image": ("fridge.jpg", b"jpeg bytes", "image/jpeg")},
    )

    assert response.status_code == 200
    assert stub.received == ["pasta"]
    assert stub.images == [b"jpeg bytes"]


@pytest.mark.anyio
async def test_image_alone_is_accepted(client: httpx.AsyncClient, stub: StubRecommender) -> None:
    response = await client.post(
        "/recommend_recipe", files={"image": ("fridge.jpg", b"jpeg bytes", "image/jpeg")}
    )

    assert response.status_code == 200
    assert stub.received == [""]


@pytest.mark.anyio
async def test_oversized_image_is_cut_off_just_past_the_limit(
    client: httpx.AsyncClient, stub: StubRecommender
) -> None:
    huge = b"x" * (MAX_IMAGE_BYTES + 5000)

    await client.post("/recommend_recipe", files={"image": ("huge.jpg", huge, "image/jpeg")})

    # The service sees one byte too many, enough to reject it without holding the whole file
    assert [len(image or b"") for image in stub.images] == [MAX_IMAGE_BYTES + 1]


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
        (ImageProcessingError("The file is not a readable image"), 400, "not a readable image"),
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
