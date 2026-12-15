from haystack.utils import Secret
from haystack_integrations.document_stores.pgvector import PgvectorDocumentStore

from whats_for_dinner.config import Settings

RECIPES_TABLE = "recipes"


def create_recipe_document_store(
    settings: Settings, table_name: str = RECIPES_TABLE
) -> PgvectorDocumentStore:
    """Create the document store holding the recipes and their embeddings.

    Haystack owns this table's schema and creates it (and the pgvector extension) on first
    use, so there is no SQLModel model or Alembic migration for it.

    Args:
        settings: Supplies the connection string and the embedding dimension.
        table_name: Overridable so tests can use their own table.

    Returns:
        A store connected lazily: nothing touches the database until the first operation.
    """
    return PgvectorDocumentStore(
        connection_string=Secret.from_token(settings.database_url.get_secret_value()),
        table_name=table_name,
        # Haystack's default index names are global; tying them to the table lets the
        # test table and the real one coexist
        keyword_index_name=f"{table_name}_keyword_index",
        hnsw_index_name=f"{table_name}_hnsw_index",
        embedding_dimension=settings.embedding_dimension,
        vector_function="cosine_similarity",
        # Exact search over ~20 recipes is instant; an HNSW index only pays off at scale
        search_strategy="exact_nearest_neighbor",
    )
