import pytest
from haystack.dataclasses import ChatMessage

from whats_for_dinner.recommendation.errors import InvalidAnswerError
from whats_for_dinner.recommendation.ingredient_lists import parse_ingredients


def test_ingredients_are_read_from_the_structured_reply() -> None:
    replies = [ChatMessage.from_assistant('{"ingredients": [" tomatoes ", "", "basil"]}')]

    assert parse_ingredients(replies) == ["tomatoes", "basil"]


def test_an_empty_list_is_a_valid_answer() -> None:
    assert parse_ingredients([ChatMessage.from_assistant('{"ingredients": []}')]) == []


@pytest.mark.parametrize(
    ("replies", "reason"),
    [
        ([], "no ingredient list"),
        ([ChatMessage.from_assistant("")], "no ingredient list"),
        ([ChatMessage.from_assistant("tomatoes, basil")], "did not match"),
    ],
)
def test_unusable_replies_are_errors(replies: list[ChatMessage], reason: str) -> None:
    with pytest.raises(InvalidAnswerError, match=reason):
        parse_ingredients(replies)
