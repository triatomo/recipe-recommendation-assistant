from haystack.dataclasses import ChatMessage
from pydantic import BaseModel, Field, ValidationError

from whats_for_dinner.recommendation.errors import InvalidAnswerError


class IngredientList(BaseModel):
    """A model's list of food ingredients, enforced with OpenAI structured outputs. Shared by the
    photo and text readers."""

    ingredients: list[str] = Field(description="Food ingredients, named plainly")


def parse_ingredients(replies: list[ChatMessage]) -> list[str]:
    text = replies[0].text if replies else None
    if not text or not text.strip():
        raise InvalidAnswerError("The model returned no ingredient list")

    try:
        found = IngredientList.model_validate_json(text)
    except ValidationError as error:
        raise InvalidAnswerError("The model's ingredient list did not match the schema") from error

    return [ingredient.strip() for ingredient in found.ingredients if ingredient.strip()]
