from haystack import component
from PIL import Image

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
import base64
import io
import logging
from typing import TypedDict

logger = logging.getLogger(__name__)


class ImageProcessingError(Exception):
    pass


class ExtractedFoodItems(TypedDict):
    answer: str


@component()
class ExtractFoodItemsFromImage:
    """Extracts food ingredients visible in a given image"""

    def __init__(self, model: str = "gpt-4o", client: OpenAI | None = None) -> None:
        """Create the component.

        Args:
            model: OpenAI chat model with vision support.
            client: OpenAI client to use. Defaults to one configured from the environment
                (OPENAI_API_KEY), created on first use so constructing the component does not
                require credentials.
        """
        self.model = model
        self._client = client

    @component.output_types(answer=str)
    def run(
        self,
        image_path: str,
    ) -> ExtractedFoodItems:
        image_base64 = self.image_to_base64(image_path)

        messages: list[ChatCompletionMessageParam] = [
            {
                "role": "user",
                "content": [
                    {
                      "type": "text",
                      "text": "List the visible ingredients as a bullet list."
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_base64}",
                            "detail": "high",
                        },
                    }
                ],
            },
        ]

        client = self._client or OpenAI()

        response = client.chat.completions.create(model=self.model, messages=messages, stream=False)
        content = response.choices[0].message.content
        if not content:
            raise ImageProcessingError(f"Model {self.model} returned no ingredients for the image")

        return {
            "answer": content,
        }

    def image_to_base64(self, image_path: str) -> str:
        """
        Load an image from the given path and convert it to a base64 string.
        Supports various formats including WEBP, PNG, and JPEG.
        """
        try:
            # Open the image using PIL
            with Image.open(image_path) as img:
                # Convert to RGB if it's not already (e.g., for PNG with transparency)
                if img.mode != 'RGB':
                    img = img.convert('RGB')

                # Create a byte stream
                byte_arr = io.BytesIO()
                # Save as JPEG to the byte stream
                img.save(byte_arr, format='JPEG')
                # Get the byte string
                byte_arr = byte_arr.getvalue()

                # Encode to base64
                return base64.b64encode(byte_arr).decode('utf-8')
        except OSError as error:
            # Covers missing files and Pillow's UnidentifiedImageError (an OSError subclass).
            # Raising instead of returning None stops a broken image from reaching OpenAI.
            logger.warning("Could not read image", extra={"image_path": image_path})
            raise ImageProcessingError(f"Could not read image at {image_path}") from error
