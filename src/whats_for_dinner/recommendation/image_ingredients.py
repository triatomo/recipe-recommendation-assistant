import base64
import io

from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage, ImageContent
from haystack.utils import Secret
from PIL import Image
from pydantic import BaseModel, Field, ValidationError

from whats_for_dinner.config import Settings
from whats_for_dinner.recommendation.errors import ImageProcessingError, InvalidAnswerError

# Uploads above this are rejected before decoding; phone photos are typically 2-5 MB
MAX_IMAGE_BYTES = 10 * 1024 * 1024
# Larger images cost more tokens without helping to recognise ingredients
MAX_IMAGE_SIDE = 1024

EXTRACTION_PROMPT = """List the food ingredients visible in this image. Name each one plainly, \
without quantities or brands, e.g. "tomatoes" or "chicken breast". If the image shows no food \
ingredients, return an empty list."""


class VisibleIngredients(BaseModel):
    """The vision model's reply, enforced with OpenAI structured outputs."""

    ingredients: list[str] = Field(description="Food ingredients visible in the image")


class OpenAIImageIngredientReader:
    """Recognises the ingredients in a photo with the configured OpenAI vision model."""

    def __init__(self, settings: Settings) -> None:
        """Create the reader.

        Args:
            settings: Supplies the API key and the vision model.
        """
        self._generator = OpenAIChatGenerator(
            api_key=Secret.from_token(settings.openai_api_key.get_secret_value()),
            model=settings.vision_model,
            generation_kwargs={"response_format": VisibleIngredients},
        )

    async def read(self, image: bytes) -> list[str]:
        """List the ingredients visible in an image.

        Args:
            image: The uploaded file's bytes, in any format Pillow can read (JPEG, PNG, WEBP, ...).

        Returns:
            The recognised ingredients; empty if the image shows none.

        Raises:
            ImageProcessingError: If the file is too large or not a readable image.
            InvalidAnswerError: If the model's reply is empty or malformed.
        """
        # The starter asked for "high" detail; kept, because ingredients are often small
        content = ImageContent(
            base64_image=to_jpeg_base64(image), mime_type="image/jpeg", detail="high"
        )
        message = ChatMessage.from_user(content_parts=[EXTRACTION_PROMPT, content])
        result = await self._generator.run_async(messages=[message])
        return parse_ingredients(result["replies"])

    async def close(self) -> None:
        await self._generator.close_async()


def to_jpeg_base64(image: bytes) -> str:
    # One format and a bounded size, whatever the user uploads: the data URL can always
    # declare image/jpeg, and a large photo cannot inflate the token cost
    if len(image) > MAX_IMAGE_BYTES:
        raise ImageProcessingError(
            f"The image is larger than {MAX_IMAGE_BYTES // (1024 * 1024)} MB"
        )

    try:
        with Image.open(io.BytesIO(image)) as opened:
            rgb_image = opened.convert("RGB")
    except (OSError, Image.DecompressionBombError) as error:
        # OSError covers Pillow's UnidentifiedImageError; the bomb error guards against
        # small files that decode to huge images
        raise ImageProcessingError("The file is not a readable image") from error

    rgb_image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    buffer = io.BytesIO()
    rgb_image.save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def parse_ingredients(replies: list[ChatMessage]) -> list[str]:
    text = replies[0].text if replies else None
    if not text or not text.strip():
        raise InvalidAnswerError("The vision model returned no answer")

    try:
        visible = VisibleIngredients.model_validate_json(text)
    except ValidationError as error:
        raise InvalidAnswerError("The vision model's answer did not match the schema") from error

    return [ingredient.strip() for ingredient in visible.ingredients if ingredient.strip()]
