from haystack import Document
from haystack.document_stores.types import DuplicatePolicy
from haystack_integrations.components.retrievers.pgvector import PgvectorEmbeddingRetriever
from haystack_integrations.document_stores.pgvector import PgvectorDocumentStore

from whats_for_dinner.recipes.documents import to_match
from whats_for_dinner.recipes.models import RecipeMatch


class RecipeRepository:
    """Reads and writes recipe documents in the pgvector store."""

    def __init__(self, store: PgvectorDocumentStore) -> None:
        """Create the repository.

        Args:
            store: The document store holding the recipes, see `create_recipe_document_store`.
        """
        self._store = store
        self._retriever = PgvectorEmbeddingRetriever(document_store=store)

    async def save(self, documents: list[Document]) -> int:
        # Overwrite, so re-running ingestion updates recipes in place
        return await self._store.write_documents_async(documents, policy=DuplicatePolicy.OVERWRITE)

    async def count(self) -> int:
        return await self._store.count_documents_async()

    async def find_similar(self, query_embedding: list[float], top_k: int) -> list[RecipeMatch]:
        """Find the recipes closest to a query embedding, best match first.

        Args:
            query_embedding: Embedding of the user's ingredients, from the same model and
                dimension as the stored recipes.
            top_k: Maximum number of recipes to return.

        Returns:
            Up to `top_k` recipes with their cosine similarity to the query.
        """
        result = await self._retriever.run_async(query_embedding=query_embedding, top_k=top_k)
        return [to_match(document) for document in result["documents"]]
