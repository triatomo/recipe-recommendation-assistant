from typing import Protocol

from haystack import Document
from haystack.components.embedders import OpenAIDocumentEmbedder, OpenAITextEmbedder
from haystack.utils import Secret

from whats_for_dinner.config import Settings


class DocumentEmbedder(Protocol):
    async def embed(self, documents: list[Document]) -> list[Document]: ...


class QueryEmbedder(Protocol):
    async def embed(self, text: str) -> list[float]: ...


class OpenAIRecipeEmbedder:
    """Embeds recipe documents with the configured OpenAI embedding model."""

    def __init__(self, settings: Settings) -> None:
        """Create the embedder.

        Args:
            settings: Supplies the API key, the embedding model and the dimension.
        """
        self._embedder = OpenAIDocumentEmbedder(
            api_key=Secret.from_token(settings.openai_api_key.get_secret_value()),
            model=settings.embedding_model,
            # Requested explicitly so the vectors always fit the store's vector column
            dimensions=settings.embedding_dimension,
            progress_bar=False,
            # Haystack's default only logs a failed batch and returns those documents
            # without embeddings; they would be stored and never found by a search
            raise_on_failure=True,
        )

    async def embed(self, documents: list[Document]) -> list[Document]:
        result = await self._embedder.run_async(documents=documents)
        embedded: list[Document] = result["documents"]
        return embedded

    async def close(self) -> None:
        await self._embedder.close_async()


class OpenAIQueryEmbedder:
    """Embeds a user's query with the same model and dimension as the stored recipes."""

    def __init__(self, settings: Settings) -> None:
        """Create the embedder.

        Args:
            settings: Supplies the API key, the embedding model and the dimension.
        """
        self._embedder = OpenAITextEmbedder(
            api_key=Secret.from_token(settings.openai_api_key.get_secret_value()),
            model=settings.embedding_model,
            dimensions=settings.embedding_dimension,
        )

    async def embed(self, text: str) -> list[float]:
        result = await self._embedder.run_async(text=text)
        embedding: list[float] = result["embedding"]
        return embedding

    async def close(self) -> None:
        await self._embedder.close_async()
