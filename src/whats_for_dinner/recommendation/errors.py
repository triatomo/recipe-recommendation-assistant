class RecommendationError(Exception):
    pass


class EmptyIngredientsError(RecommendationError):
    pass


class NoRecipesAvailableError(RecommendationError):
    pass


class InvalidAnswerError(RecommendationError):
    pass


class ImageProcessingError(RecommendationError):
    pass
