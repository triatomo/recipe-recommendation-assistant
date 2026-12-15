from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile

from whats_for_dinner.recommendation.image_ingredients import MAX_IMAGE_BYTES
from whats_for_dinner.recommendation.models import Recommendation
from whats_for_dinner.recommendation.service import RecipeRecommender

# Generous for a list of ingredients, small enough to keep one request's token cost bounded
MAX_INGREDIENTS_LENGTH = 1000

router = APIRouter()


def get_recommender(request: Request) -> RecipeRecommender:
    # Built once in the app's lifespan; app.state is untyped, so check before handing it out
    recommender = request.app.state.recommender
    if not isinstance(recommender, RecipeRecommender):
        raise RuntimeError(
            "The recommender is not initialised; was the app started via its lifespan?"
        )
    return recommender


@router.post("/recommend_recipe")
async def recommend_recipe(
    recommender: Annotated[RecipeRecommender, Depends(get_recommender)],
    ingredients: Annotated[str, Form(max_length=MAX_INGREDIENTS_LENGTH)] = "",
    image: Annotated[UploadFile | None, File()] = None,
) -> Recommendation:
    """Recommend a recipe from the dataset for the ingredients you have.

    Send the ingredients as text, as a photo, or both. At least one is required.

    Args:
        recommender: Injected by FastAPI.
        ingredients: Free text form field describing what you have, e.g.
            "chicken, rice and soy sauce". Any wording works; there is no schema.
        image: Optional photo of the ingredients (JPEG, PNG, WEBP, ...), at most 10 MB.

    Returns:
        The recipe as Markdown (`recipe_markdown`), the dataset recipe it is based on
        (`source`), the user's ingredients found in it (`matched_ingredients`; empty means it
        is only the closest match), every recipe that was considered (`candidates`), and the
        food found in the text and the photo (`text_ingredients`, `image_ingredients`), which
        is what was searched.

    Raises:
        EmptyIngredientsError: Neither text nor photo, or neither names any food (400).
        ImageProcessingError: The image is too large or unreadable (400).
        NoRecipesAvailableError: Nothing has been ingested yet (503).
        InvalidAnswerError: A model's answer was unusable (502).
    """
    # Reading one byte past the limit is enough to tell that a file is too large,
    # without loading an arbitrarily large upload into memory
    image_bytes = await image.read(MAX_IMAGE_BYTES + 1) if image is not None else None
    return await recommender.recommend(ingredients, image_bytes)
