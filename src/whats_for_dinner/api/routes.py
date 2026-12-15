from typing import Annotated

from fastapi import APIRouter, Depends, Form, Request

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
    ingredients: Annotated[str, Form(min_length=1, max_length=MAX_INGREDIENTS_LENGTH)],
    recommender: Annotated[RecipeRecommender, Depends(get_recommender)],
) -> Recommendation:
    """Recommend a recipe from the dataset for the ingredients you have.

    Args:
        ingredients: Free text form field describing what you have, e.g.
            "chicken, rice and soy sauce". Any wording works; there is no schema.
        recommender: Injected by FastAPI.

    Returns:
        The recipe as Markdown (`recipe_markdown`), the dataset recipe it is based on
        (`source`), and every recipe that was considered (`candidates`).

    Raises:
        EmptyIngredientsError: Blank ingredients (400).
        NoRecipesAvailableError: Nothing has been ingested yet (503).
        InvalidAnswerError: The model's answer was unusable (502).
    """
    return await recommender.recommend(ingredients)
