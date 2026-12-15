import pytest
from haystack.dataclasses import ChatMessage

from whats_for_dinner.recommendation.errors import InvalidAnswerError
from whats_for_dinner.recommendation.models import GeneratedAnswer
from whats_for_dinner.recommendation.writer import parse_answer


def reply(text: str) -> list[ChatMessage]:
    return [ChatMessage.from_assistant(text)]


def test_parses_the_structured_answer_and_trims_it() -> None:
    replies = reply(
        '{"matched_ingredients": [" basil ", "", "pasta"], '
        '"source_file": "13.txt", "recipe_markdown": "  # Pesto Pasta\\n"}'
    )

    assert parse_answer(replies) == GeneratedAnswer(
        matched_ingredients=["basil", "pasta"],
        source_file="13.txt",
        recipe_markdown="# Pesto Pasta",
    )


@pytest.mark.parametrize(
    ("replies", "reason"),
    [
        ([], "no answer"),
        (reply(""), "no answer"),
        (reply("  \n"), "no answer"),
        (reply("# Pesto Pasta"), "did not match"),
        (reply('{"matched_ingredients": [], "recipe_markdown": "# Pesto Pasta"}'), "did not match"),
        (reply('{"source_file": "13.txt", "recipe_markdown": "# Pesto Pasta"}'), "did not match"),
        (
            reply('{"matched_ingredients": [], "source_file": "13.txt", "recipe_markdown": " "}'),
            "empty recipe",
        ),
    ],
)
def test_unusable_answers_are_errors(replies: list[ChatMessage], reason: str) -> None:
    with pytest.raises(InvalidAnswerError, match=reason):
        parse_answer(replies)
