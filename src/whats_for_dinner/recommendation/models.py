from pydantic import BaseModel


class RecipeSource(BaseModel):
    source_file: str
    title: str
    score: float


class Recommendation(BaseModel):
    recipe_markdown: str
    # The retrieved recipes the answer was generated from, best match first
    sources: list[RecipeSource]
