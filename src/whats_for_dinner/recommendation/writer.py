from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage
from haystack.utils import Secret
from pydantic import ValidationError

from whats_for_dinner.config import Settings
from whats_for_dinner.recommendation.errors import InvalidAnswerError
from whats_for_dinner.recommendation.models import GeneratedAnswer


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
            # Structured outputs: the API only returns JSON matching GeneratedAnswer, so the
            # chosen recipe can be read reliably instead of parsed out of free text
            # Temperature 0: choosing a recipe is a judgement, not creative writing, so the same
            # request should get the same choice as far as the API allows
            generation_kwargs={"response_format": GeneratedAnswer, "temperature": 0},
        )

    async def write(self, messages: list[ChatMessage]) -> GeneratedAnswer:
        result = await self._generator.run_async(messages=messages)
        return parse_answer(result["replies"])

    async def close(self) -> None:
        await self._generator.close_async()


def parse_answer(replies: list[ChatMessage]) -> GeneratedAnswer:
    # Structured outputs make invalid JSON unlikely, but a refusal or content filter still
    # yields an empty reply, which must not reach the user as a blank recipe
    text = replies[0].text if replies else None
    if not text or not text.strip():
        raise InvalidAnswerError("The chat model returned no answer")

    try:
        answer = GeneratedAnswer.model_validate_json(text)
    except ValidationError as error:
        raise InvalidAnswerError("The chat model's answer did not match the schema") from error

    if not answer.recipe_markdown.strip():
        raise InvalidAnswerError("The chat model returned an empty recipe")
    matched = [item.strip() for item in answer.matched_ingredients if item.strip()]
    return answer.model_copy(
        update={"recipe_markdown": answer.recipe_markdown.strip(), "matched_ingredients": matched}
    )
