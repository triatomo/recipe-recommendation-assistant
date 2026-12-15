class RecommendationError(Exception):
    pass


class EmptyIngredientsError(RecommendationError):
    pass


class NoRecipesAvailableError(RecommendationError):
    pass


class EmptyAnswerError(RecommendationError):
    pass
