from pathlib import PurePosixPath

from haystack import Document

from whats_for_dinner.recipes.models import Recipe, RecipeMatch


def to_document(recipe: Recipe) -> Document:
    # Only the title and ingredients are embedded: queries are lists of ingredients, and
    # the instructions would dilute that signal. The full recipe travels in meta.
    return Document(
        id=document_id(recipe.source_file),
        content=searchable_text(recipe),
        meta=recipe.model_dump(),
    )


def from_document(document: Document) -> Recipe:
    # The single place where Haystack's untyped meta dict becomes a typed model again
    return Recipe.model_validate(document.meta)


def to_match(document: Document) -> RecipeMatch:
    if document.score is None:
        raise ValueError(f"Document {document.id} has no score; it did not come from a search")
    return RecipeMatch(recipe=from_document(document), score=document.score)


def document_id(source_file: str) -> str:
    # Stable per file, so re-ingesting overwrites a recipe instead of duplicating it
    return f"recipe-{PurePosixPath(source_file).stem}"


def searchable_text(recipe: Recipe) -> str:
    return f"{recipe.title}\nIngredients: {'; '.join(recipe.ingredients)}"
