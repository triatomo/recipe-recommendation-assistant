from pydantic import BaseModel


class RecipeFile(BaseModel):
    name: str
    text: str


class Recipe(BaseModel):
    source_file: str
    title: str
    ingredients: list[str]
    instructions: list[str]


class RecipeMatch(BaseModel):
    recipe: Recipe
    # Cosine similarity between the query and the recipe's title and ingredients
    score: float
