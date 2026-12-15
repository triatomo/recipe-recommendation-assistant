import base64
import io

import pytest
from haystack.dataclasses import ChatMessage
from PIL import Image

from whats_for_dinner.recommendation.errors import ImageProcessingError, InvalidAnswerError
from whats_for_dinner.recommendation.image_ingredients import (
    MAX_IMAGE_BYTES,
    MAX_IMAGE_SIDE,
    parse_ingredients,
    to_jpeg_base64,
)


def encode(image: Image.Image, image_format: str) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


def decode(jpeg_base64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(jpeg_base64)))


@pytest.mark.parametrize("image_format", ["PNG", "WEBP", "JPEG"])
def test_any_readable_format_becomes_an_rgb_jpeg(image_format: str) -> None:
    mode = "RGBA" if image_format == "PNG" else "RGB"
    upload = encode(Image.new(mode, (40, 30), "red"), image_format)

    converted = decode(to_jpeg_base64(upload))

    assert converted.format == "JPEG"
    assert converted.mode == "RGB"
    assert converted.size == (40, 30)


def test_large_images_are_scaled_down_keeping_their_proportions() -> None:
    upload = encode(Image.new("RGB", (3000, 1500), "green"), "JPEG")

    converted = decode(to_jpeg_base64(upload))

    assert converted.size == (MAX_IMAGE_SIDE, MAX_IMAGE_SIDE // 2)


def test_non_image_files_are_rejected() -> None:
    with pytest.raises(ImageProcessingError, match="not a readable image"):
        to_jpeg_base64(b"%PDF-1.7 this is not an image")


def test_files_over_the_size_limit_are_rejected_before_decoding() -> None:
    with pytest.raises(ImageProcessingError, match="larger than"):
        to_jpeg_base64(b"x" * (MAX_IMAGE_BYTES + 1))


def test_ingredients_are_read_from_the_structured_reply() -> None:
    replies = [ChatMessage.from_assistant('{"ingredients": [" tomatoes ", "", "basil"]}')]

    assert parse_ingredients(replies) == ["tomatoes", "basil"]


def test_no_ingredients_in_the_image_is_a_valid_answer() -> None:
    assert parse_ingredients([ChatMessage.from_assistant('{"ingredients": []}')]) == []


@pytest.mark.parametrize(
    "replies",
    [[], [ChatMessage.from_assistant("")], [ChatMessage.from_assistant("tomatoes, basil")]],
)
def test_unusable_replies_are_errors(replies: list[ChatMessage]) -> None:
    with pytest.raises(InvalidAnswerError):
        parse_ingredients(replies)
