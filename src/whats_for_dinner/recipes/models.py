from pydantic import BaseModel


class RecipeFile(BaseModel):
    name: str
    text: str


class Recipe(BaseModel):
    source_file: str
    title: str
    ingredients: list[str]
    instructions: list[str]
