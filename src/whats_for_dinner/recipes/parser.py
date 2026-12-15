from whats_for_dinner.recipes.errors import RecipeParseError
from whats_for_dinner.recipes.models import Recipe

INGREDIENTS_HEADER = "ingredients:"
INSTRUCTIONS_HEADER = "instructions:"


def parse_recipe(source_file: str, text: str) -> Recipe:
    """Parse one recipe file from the dataset.

    The expected layout is a title line, an `Ingredients:` section and an `Instructions:`
    section, one item per line. Blank lines and indentation are ignored, because the dataset
    is inconsistent about both.

    Args:
        source_file: File name, kept on the recipe so answers can cite their source.
        text: The file's content.

    Returns:
        The parsed recipe.

    Raises:
        RecipeParseError: If the file is empty, or a section is missing, out of order or empty.
    """
    lines = non_blank_lines(text)
    if not lines:
        raise RecipeParseError(f"{source_file} is empty")

    title, *body = lines
    ingredients, instructions = split_sections(source_file, body)
    return Recipe(
        source_file=source_file,
        title=title,
        ingredients=ingredients,
        instructions=instructions,
    )


def non_blank_lines(text: str) -> list[str]:
    stripped = (line.strip() for line in text.splitlines())
    return [line for line in stripped if line]


def split_sections(source_file: str, body: list[str]) -> tuple[list[str], list[str]]:
    headers = [line.lower() for line in body]
    if INGREDIENTS_HEADER not in headers or INSTRUCTIONS_HEADER not in headers:
        raise RecipeParseError(
            f"{source_file} needs both an Ingredients: and Instructions: section"
        )

    ingredients_start = headers.index(INGREDIENTS_HEADER)
    instructions_start = headers.index(INSTRUCTIONS_HEADER)
    if instructions_start < ingredients_start:
        raise RecipeParseError(f"{source_file} lists Instructions: before Ingredients:")

    ingredients = body[ingredients_start + 1 : instructions_start]
    instructions = body[instructions_start + 1 :]
    if not ingredients or not instructions:
        raise RecipeParseError(f"{source_file} has an empty Ingredients: or Instructions: section")

    return ingredients, instructions
