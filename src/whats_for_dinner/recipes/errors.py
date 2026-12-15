class RecipeDataError(Exception):
    pass


class RecipeParseError(RecipeDataError):
    pass


class NoRecipesFoundError(RecipeDataError):
    pass
