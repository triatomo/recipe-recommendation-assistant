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
    recipe_markdown: str = Field(description="The recipe as Markdown, in the required structure")


class Recommendation(BaseModel):
    recipe_markdown: str
    # The dataset recipe the answer is based on, as reported by the model and checked
    # against the candidates
    source: RecipeSource
    # Every recipe retrieved for the query and offered to the model, best match first
    candidates: list[RecipeSource]
    # Ingredients recognised in the uploaded image, if any; they are added to the query
    image_ingredients: list[str] = []
