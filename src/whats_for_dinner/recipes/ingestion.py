import logging
import zipfile
from pathlib import Path, PurePosixPath

from whats_for_dinner.recipes.documents import to_document
from whats_for_dinner.recipes.embeddings import DocumentEmbedder
from whats_for_dinner.recipes.errors import NoRecipesFoundError
from whats_for_dinner.recipes.models import RecipeFile
from whats_for_dinner.recipes.parser import parse_recipe
from whats_for_dinner.recipes.repository import RecipeRepository

logger = logging.getLogger(__name__)

RECIPES_FOLDER = PurePosixPath("data/recipes")
# Relative to the working directory: the CLI and the API are both started from the repo root
DEFAULT_RECIPES_ZIP = Path("data.zip")


async def ingest_recipes(
    zip_path: Path, embedder: DocumentEmbedder, repository: RecipeRepository
) -> int:
    """Load the recipe dataset into the store, embedding each recipe.

    Safe to re-run: recipes keep a stable id per file and are overwritten. A single malformed
    file aborts the run, so data problems surface instead of silently shrinking the dataset.

    Args:
        zip_path: The dataset archive (`data.zip`), read directly without extracting.
        embedder: Adds an embedding to each recipe document.
        repository: Where the embedded recipes are saved.

    Returns:
        The number of recipes ingested.

    Raises:
        NoRecipesFoundError: If the archive has no recipe files.
        RecipeParseError: If a recipe file does not have the expected layout.
    """
    recipe_files = read_recipe_files(zip_path)
    if not recipe_files:
        raise NoRecipesFoundError(f"No .txt files under {RECIPES_FOLDER}/ in {zip_path}")

    recipes = [parse_recipe(file.name, file.text) for file in recipe_files]
    documents = await embedder.embed([to_document(recipe) for recipe in recipes])
    saved = await repository.save(documents)

    logger.info(
        "Ingested recipes",
        extra={"count": saved, "source_files": [recipe.source_file for recipe in recipes]},
    )
    return saved


def read_recipe_files(zip_path: Path) -> list[RecipeFile]:
    with zipfile.ZipFile(zip_path) as archive:
        return [
            RecipeFile(name=path.name, text=archive.read(name).decode("utf-8"))
            for name in sorted(archive.namelist())
            if is_recipe_file(path := PurePosixPath(name))
        ]


def is_recipe_file(path: PurePosixPath) -> bool:
    return path.parent == RECIPES_FOLDER and path.suffix == ".txt"
