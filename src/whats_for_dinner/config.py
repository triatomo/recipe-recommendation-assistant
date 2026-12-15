from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings, read from environment variables or a local `.env` file.

    Copy `.env.example` to `.env` for local development.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Secret, because the URL contains the database password
    database_url: SecretStr
    openai_api_key: SecretStr

    chat_model: str = "gpt-4o-mini"
    # Must accept image input; reads ingredients from uploaded photos
    vision_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    # Requested from the embedding model and used as the size of the vector column.
    # Changing it later means recreating the table and re-ingesting.
    embedding_dimension: int = 1536
    top_k: int = 3


@lru_cache
def get_settings() -> Settings:
    # model_validate instead of Settings(): pyright cannot see that BaseSettings fills
    # required fields from the environment and would flag the missing arguments
    return Settings.model_validate({})
