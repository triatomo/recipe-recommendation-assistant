import pytest
from haystack.dataclasses import ChatMessage

from whats_for_dinner.recommendation.errors import EmptyAnswerError
from whats_for_dinner.recommendation.writer import reply_text


def test_returns_the_first_reply_trimmed() -> None:
    replies = [ChatMessage.from_assistant("  # Pesto Pasta\n")]

    assert reply_text(replies) == "# Pesto Pasta"


@pytest.mark.parametrize(
    "replies",
    [[], [ChatMessage.from_assistant("")], [ChatMessage.from_assistant("  \n")]],
)
def test_missing_or_blank_reply_is_an_error(replies: list[ChatMessage]) -> None:
    with pytest.raises(EmptyAnswerError):
        reply_text(replies)
