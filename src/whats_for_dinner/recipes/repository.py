from haystack import Document
from haystack.document_stores.types import DuplicatePolicy
from haystack_integrations.document_stores.pgvector import PgvectorDocumentStore


class RecipeRepository:
    """Reads and writes recipe documents in the pgvector store."""

    def __init__(self, store: PgvectorDocumentStore) -> None:
        """Create the repository.

        Args:
            store: The document store holding the recipes, see `create_recipe_document_store`.
        """
        self._store = store

    async def save(self, documents: list[Document]) -> int:
        # Overwrite, so re-running ingestion updates recipes in place
        return await self._store.write_documents_async(documents, policy=DuplicatePolicy.OVERWRITE)

    async def count(self) -> int:
        return await self._store.count_documents_async()
