import logging

import pytest
from haystack.dataclasses import ChatMessage

from whats_for_dinner.recipes.models import Recipe, RecipeMatch
from whats_for_dinner.recommendation.errors import (
    EmptyIngredientsError,
    InvalidAnswerError,
    NoRecipesAvailableError,
)
from whats_for_dinner.recommendation.models import GeneratedAnswer, RecipeSource
from whats_for_dinner.recommendation.service import (
    NO_FIT_NOTE,
    RecipeRecommender,
    add_no_fit_note,
)

PESTO = Recipe(
    source_file="13.txt",
    title="Pesto Pasta",
    ingredients=["8 oz pasta", "2 cups fresh basil leaves"],
    instructions=["Cook pasta.", "Toss with pesto."],
)
TOMATO = Recipe(
    source_file="02.txt",
    title="Easy Tomato Pasta",
    ingredients=["8 oz pasta", "1 can diced tomatoes"],
    instructions=["Cook pasta.", "Add tomatoes."],
)
BOTH = [RecipeMatch(recipe=PESTO, score=0.82), RecipeMatch(recipe=TOMATO, score=0.61)]


class FakeQueryEmbedder:
    def __init__(self) -> None:
        self.texts: list[str] = []

    async def embed(self, text: str) -> list[float]:
        self.texts.append(text)
        return [1.0, 0.0, 0.0]


class FakeRecipeFinder:
    def __init__(self, matches: list[RecipeMatch]) -> None:
        self.matches = matches
        self.top_k: int | None = None

    async def find_similar(self, query_embedding: list[float], top_k: int) -> list[RecipeMatch]:
        self.top_k = top_k
        return self.matches[:top_k]


class FakeWriter:
    def __init__(
        self, source_file: str = "13.txt", matched: list[str] | None = None, markdown: str = ""
    ) -> None:
        self.source_file = source_file
        self.matched = ["pasta"] if matched is None else matched
        self.markdown = markdown or "# A recipe"
        self.messages: list[ChatMessage] | None = None

    async def write(self, messages: list[ChatMessage]) -> GeneratedAnswer:
        self.messages = messages
        return GeneratedAnswer(
            matched_ingredients=self.matched,
            source_file=self.source_file,
            recipe_markdown=self.markdown,
        )


class FakeImageReader:
    def __init__(self, recognised: list[str]) -> None:
        self.recognised = recognised
        self.images: list[bytes] = []

    async def read(self, image: bytes) -> list[str]:
        self.images.append(image)
        return self.recognised


class FakeTextReader:
    """Returns the given food, or treats the whole text as one ingredient by default."""

    def __init__(self, names_food: bool = True, found: list[str] | None = None) -> None:
        self.names_food = names_food
        self.found = found
        self.texts: list[str] = []

    async def read(self, text: str) -> list[str]:
        self.texts.append(text)
        if not self.names_food:
            return []
        return [text] if self.found is None else self.found


def make_recommender(
    matches: list[RecipeMatch],
    top_k: int = 3,
    chosen_file: str = "13.txt",
    image_reader: FakeImageReader | None = None,
    writer: FakeWriter | None = None,
    text_reader: FakeTextReader | None = None,
) -> tuple[RecipeRecommender, FakeQueryEmbedder, FakeRecipeFinder, FakeWriter]:
    embedder, finder = FakeQueryEmbedder(), FakeRecipeFinder(matches)
    writer = writer or FakeWriter(chosen_file)
    reader = image_reader or FakeImageReader([])
    text_reader = text_reader or FakeTextReader()
    recommender = RecipeRecommender(embedder, finder, writer, reader, text_reader, top_k=top_k)
    return recommender, embedder, finder, writer


@pytest.mark.anyio
async def test_returns_the_answer_its_source_and_all_candidates() -> None:
    recommender, _, _, _ = make_recommender(BOTH, chosen_file="02.txt")

    recommendation = await recommender.recommend("pasta and tomatoes")

    assert recommendation.recipe_markdown == "# A recipe"
    assert recommendation.source == RecipeSource(
        source_file="02.txt", title="Easy Tomato Pasta", score=0.61
    )
    assert recommendation.matched_ingredients == ["pasta"]
    assert recommendation.candidates == [
        RecipeSource(source_file="13.txt", title="Pesto Pasta", score=0.82),
        RecipeSource(source_file="02.txt", title="Easy Tomato Pasta", score=0.61),
    ]


@pytest.mark.anyio
async def test_answer_based_on_a_recipe_that_was_not_offered_is_rejected() -> None:
    recommender, _, _, _ = make_recommender(BOTH, chosen_file="07.txt")

    with pytest.raises(InvalidAnswerError, match="07.txt"):
        await recommender.recommend("pasta")


@pytest.mark.anyio
async def test_searches_with_trimmed_ingredients_and_configured_top_k() -> None:
    recommender, embedder, finder, _ = make_recommender(BOTH, top_k=2)

    await recommender.recommend("  pasta and basil \n")

    assert embedder.texts == ["pasta and basil"]
    assert finder.top_k == 2


@pytest.mark.anyio
async def test_prompt_contains_the_ingredients_and_every_candidate() -> None:
    recommender, _, _, writer = make_recommender(BOTH)

    await recommender.recommend("pasta and basil")

    assert writer.messages is not None
    user_text = writer.messages[-1].text or ""
    assert "pasta and basil" in user_text
    assert "Pesto Pasta" in user_text
    assert "Easy Tomato Pasta" in user_text


@pytest.mark.anyio
@pytest.mark.parametrize("ingredients", ["", "   ", "\n\t"])
async def test_blank_ingredients_are_rejected_before_any_call(ingredients: str) -> None:
    text_reader = FakeTextReader()
    recommender, embedder, _, writer = make_recommender(BOTH, text_reader=text_reader)

    with pytest.raises(EmptyIngredientsError, match="Describe at least one ingredient"):
        await recommender.recommend(ingredients)

    assert text_reader.texts == []
    assert embedder.texts == []
    assert writer.messages is None


@pytest.mark.anyio
async def test_empty_store_fails_before_generating() -> None:
    recommender, _, _, writer = make_recommender([])

    with pytest.raises(NoRecipesAvailableError, match="ingest"):
        await recommender.recommend("pasta")

    assert writer.messages is None


@pytest.mark.anyio
async def test_candidates_and_chosen_source_are_logged(caplog: pytest.LogCaptureFixture) -> None:
    recommender, _, _, _ = make_recommender(BOTH, chosen_file="02.txt")

    with caplog.at_level(logging.INFO, logger="whats_for_dinner.recommendation.service"):
        await recommender.recommend("pasta and tomatoes")

    assert "Candidate recipes: Pesto Pasta (13.txt, 0.82), Easy Tomato Pasta (02.txt, 0.61)" in (
        caplog.text
    )
    assert "Answer based on: Easy Tomato Pasta (02.txt, 0.61)" in caplog.text
    assert "Matching ingredients: pasta" in caplog.text


@pytest.mark.anyio
async def test_answer_without_matching_ingredients_says_none_fit() -> None:
    writer = FakeWriter(matched=[], markdown="# Pesto Pasta\n## Ingredients\n- 8 oz pasta")
    recommender, _, _, _ = make_recommender(BOTH, writer=writer)

    recommendation = await recommender.recommend("apple")

    assert recommendation.matched_ingredients == []
    assert recommendation.recipe_markdown == (
        f"# Pesto Pasta\n\n{NO_FIT_NOTE}\n\n## Ingredients\n- 8 oz pasta"
    )


@pytest.mark.anyio
async def test_answer_with_matching_ingredients_is_returned_unchanged() -> None:
    writer = FakeWriter(matched=["pasta"], markdown="# Pesto Pasta\n## Ingredients")
    recommender, _, _, _ = make_recommender(BOTH, writer=writer)

    recommendation = await recommender.recommend("pasta")

    assert recommendation.recipe_markdown == "# Pesto Pasta\n## Ingredients"


@pytest.mark.parametrize(
    ("markdown", "expected"),
    [
        ("# Pesto Pasta", f"# Pesto Pasta\n\n{NO_FIT_NOTE}"),
        ("Pesto Pasta without a heading", f"{NO_FIT_NOTE}\n\nPesto Pasta without a heading"),
    ],
)
def test_no_fit_note_goes_under_the_title_or_first(markdown: str, expected: str) -> None:
    assert add_no_fit_note(markdown) == expected


@pytest.mark.anyio
async def test_text_without_food_is_rejected_before_searching() -> None:
    text_reader = FakeTextReader(names_food=False)
    recommender, embedder, _, writer = make_recommender(BOTH, text_reader=text_reader)

    with pytest.raises(EmptyIngredientsError, match="No food ingredients"):
        await recommender.recommend("car tyres")

    assert text_reader.texts == ["car tyres"]
    assert embedder.texts == []
    assert writer.messages is None


@pytest.mark.anyio
async def test_only_the_food_found_in_the_text_is_searched() -> None:
    recommender, embedder, _, writer = make_recommender(
        BOTH, text_reader=FakeTextReader(found=["pasta", "basil"])
    )

    await recommender.recommend("car tyres, I have some leftover pasta and basil")

    assert embedder.texts == ["pasta, basil"]
    assert writer.messages is not None
    user_text = writer.messages[-1].text or ""
    assert "<ingredients>\npasta, basil\n</ingredients>" in user_text
    assert "car tyres" not in user_text


@pytest.mark.anyio
async def test_text_without_food_is_ignored_when_the_photo_shows_some() -> None:
    recommender, embedder, _, _ = make_recommender(
        BOTH,
        image_reader=FakeImageReader(["basil"]),
        text_reader=FakeTextReader(names_food=False),
    )

    await recommender.recommend("make it quick", image=b"photo")

    assert embedder.texts == ["basil"]


@pytest.mark.anyio
async def test_photo_alone_skips_the_text_check() -> None:
    text_reader = FakeTextReader()
    recommender, _, _, _ = make_recommender(
        BOTH, image_reader=FakeImageReader(["basil"]), text_reader=text_reader
    )

    await recommender.recommend("  ", image=b"photo")

    assert text_reader.texts == []


@pytest.mark.anyio
async def test_food_found_in_the_text_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    recommender, _, _, _ = make_recommender(BOTH)

    with caplog.at_level(logging.INFO, logger="whats_for_dinner.recommendation.service"):
        await recommender.recommend("pasta")

    assert "Food ingredients in the text: pasta" in caplog.text


@pytest.mark.anyio
async def test_food_found_in_the_text_is_returned() -> None:
    recommender, _, _, _ = make_recommender(BOTH)

    recommendation = await recommender.recommend("pasta")

    assert recommendation.text_ingredients == ["pasta"]


@pytest.mark.anyio
async def test_search_query_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    recommender, _, _, _ = make_recommender(
        BOTH,
        image_reader=FakeImageReader(["basil"]),
        text_reader=FakeTextReader(names_food=False),
    )

    with caplog.at_level(logging.INFO, logger="whats_for_dinner.recommendation.service"):
        await recommender.recommend("make it quick", image=b"photo")

    assert "Searching for: basil" in caplog.text


@pytest.mark.anyio
async def test_text_only_requests_do_not_read_an_image() -> None:
    reader = FakeImageReader(["tomatoes"])
    recommender, _, _, _ = make_recommender(BOTH, image_reader=reader)

    recommendation = await recommender.recommend("pasta")

    assert reader.images == []
    assert recommendation.image_ingredients == []


@pytest.mark.anyio
async def test_ingredients_recognised_in_the_image_join_the_text() -> None:
    reader = FakeImageReader(["basil", "pine nuts"])
    recommender, embedder, _, writer = make_recommender(BOTH, image_reader=reader)

    recommendation = await recommender.recommend("pasta", image=b"photo")

    assert reader.images == [b"photo"]
    assert embedder.texts == ["pasta, basil, pine nuts"]
    assert writer.messages is not None
    assert "pasta, basil, pine nuts" in (writer.messages[-1].text or "")
    assert recommendation.image_ingredients == ["basil", "pine nuts"]


@pytest.mark.anyio
async def test_an_image_alone_is_enough() -> None:
    reader = FakeImageReader(["basil"])
    recommender, embedder, _, _ = make_recommender(BOTH, image_reader=reader)

    await recommender.recommend("", image=b"photo")

    assert embedder.texts == ["basil"]


@pytest.mark.anyio
async def test_image_without_ingredients_and_no_text_is_rejected() -> None:
    recommender, embedder, _, _ = make_recommender(BOTH, image_reader=FakeImageReader([]))

    with pytest.raises(EmptyIngredientsError, match="photo"):
        await recommender.recommend("  ", image=b"photo of a car")

    assert embedder.texts == []


@pytest.mark.anyio
async def test_recognised_ingredients_are_logged(caplog: pytest.LogCaptureFixture) -> None:
    recommender, _, _, _ = make_recommender(BOTH, image_reader=FakeImageReader(["basil"]))

    with caplog.at_level(logging.INFO, logger="whats_for_dinner.recommendation.service"):
        await recommender.recommend("", image=b"photo")

    assert "Ingredients recognised in the image: basil" in caplog.text
