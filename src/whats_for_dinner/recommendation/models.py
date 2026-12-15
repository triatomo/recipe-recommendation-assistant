from pydantic import BaseModel, Field


class RecipeSource(BaseModel):
    source_file: str
    title: str
    score: float


class GeneratedAnswer(BaseModel):
    """The chat model's reply. Its JSON schema is enforced with OpenAI structured outputs, and
    the field descriptions are part of what the model is told."""

    source_file: str = Field(
        description="The source attribute of the recipe the answer is based on, e.g. 01.txt"
    )
    # After source_file on purpose: the model writes the fields in order, and when it listed the
    # matches first it chose by literal matches only (potatoes then got Banana Pancakes)
    matched_ingredients: list[str] = Field(
        description="The user's ingredients that count for the chosen recipe under the counting "
        "rules, including ones that belong to a general ingredient such as mixed vegetables. "
        "Empty if none of them count."
    )
    recipe_markdown: str = Field(description="The recipe as Markdown, in the required structure")


class Recommendation(BaseModel):
    recipe_markdown: str
    # The dataset recipe the answer is based on, as reported by the model and checked
    # against the candidates
    source: RecipeSource
    # The user's ingredients the model found in that recipe; empty means none fit, and the
    # answer then says it is only the closest match
    matched_ingredients: list[str]
    # Every recipe retrieved for the query and offered to the model, best match first
    candidates: list[RecipeSource]
    # Food the check found in the text; the text is searched only if this is not empty
    text_ingredients: list[str] = []
    # Ingredients recognised in the uploaded image, if any; they are added to the query
    image_ingredients: list[str] = []
