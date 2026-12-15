from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage
from haystack.utils import Secret

from whats_for_dinner.config import Settings
from whats_for_dinner.recommendation.errors import EmptyAnswerError


class OpenAIRecipeWriter:
    """Writes the recipe answer with the configured OpenAI chat model."""

    def __init__(self, settings: Settings) -> None:
        """Create the writer.

        Args:
            settings: Supplies the API key and the chat model.
        """
        self._generator = OpenAIChatGenerator(
            api_key=Secret.from_token(settings.openai_api_key.get_secret_value()),
            model=settings.chat_model,
        )

    async def write(self, messages: list[ChatMessage]) -> str:
        result = await self._generator.run_async(messages=messages)
        return reply_text(result["replies"])

    async def close(self) -> None:
        await self._generator.close_async()


def reply_text(replies: list[ChatMessage]) -> str:
    # An empty reply (e.g. a content filter) would otherwise reach the user as a blank recipe
    text = replies[0].text if replies else None
    if not text or not text.strip():
        raise EmptyAnswerError("The chat model returned no answer")
    return text.strip()
