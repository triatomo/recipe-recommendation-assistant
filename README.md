# What's for Dinner

A FastAPI service that recommends a recipe for a list of ingredients. It finds the best-matching
recipes in a Postgres (pgvector) store and asks an OpenAI chat model to write the answer from them
(RAG).

## Running the application

_Full instructions follow once the API and ingestion command exist._ What works so far:

```bash
cp .env.example .env          # then fill in OPENAI_API_KEY
docker compose up -d          # Postgres with pgvector
uv sync                       # Python 3.12 and all dependencies
uv run pytest                 # the database test is skipped if Postgres is not running
```

Settings are read from environment variables or `.env` (see [`.env.example`](.env.example)):
the database URL and OpenAI key are required, while models and top-k have defaults.

## Solution architecture

_The full request flow follows once the pipeline is built._

### Framework: Haystack

The pipeline uses Haystack, which the challenge names as the default, with its pgvector
integration (`PgvectorDocumentStore`) as the recipe store. Recipes are kept in their own
`recipes` table with cosine similarity and exact nearest-neighbour search: with about
20 recipes an HNSW index adds nothing.

### Deviations from CONVENTIONS.md

| Convention | Deviation | Why, and how it is contained |
|---|---|---|
| Use SQLModel for database models; generate migrations with `alembic --autogenerate` | No SQLModel model and no Alembic. | Haystack's document store creates and owns its table (and the pgvector extension) on first use, so there is no schema of ours to model or migrate. Everything Haystack-specific about the store is created in one place, [`recipes/document_store.py`](src/whats_for_dinner/recipes/document_store.py). |
| Avoid `Any` | Haystack's `Document.meta` is a `dict[str, Any]`. | The plan is to convert it to typed Pydantic models in the recipe repository, so the service and API never handle raw Haystack documents. |
| Strict pyright | `reportMissingTypeStubs` is turned off. | `pgvector-haystack` has inline type annotations but ships no `py.typed` marker. Pyright still checks against those annotations; only the missing-stub report is silenced. |

## Assumptions

_To be written._

## API examples

_To be written._

## Notes on the starter code

The challenge treats the starter code as inherited from a colleague. These are the problems I found
and what I did about each.

### Fixed

| Where | Problem | Fix |
|---|---|---|
| `.gitignore` | • `*.json` would silently hide fixtures and config files.<br>• `scripts/` would hide any scripts added later.<br>• `.task` and most of the packaging boilerplate match nothing in this project. | Dropped those rules. |
| `tests/` | A separate `tests/` package goes against the convention of colocated `<module>_test.py` files. | Removed. pytest is configured to collect `*_test.py` under `src/`. |
| `pyproject.toml` | • `custom_components.py` imports `openai`, but the project only got it indirectly through Haystack.<br>• There was no description.<br>• The author was the placeholder `Your Name <you@example.com>`.<br>• `requires-python = ">=3.12"` with no pinned version let uv choose a newer Python (3.15), for which the locked `psycopg-binary` 3.2.6 has no wheel, so `uv sync` failed.<br>• There was no dev tooling, even though the conventions require ruff, pyright and pytest. | • Declared `openai` directly.<br>• Added a description.<br>• Filled in the author.<br>• Pinned Python 3.12 in `.python-version`.<br>• Added a `dev` dependency group (ruff, pyright, pytest, anyio, httpx) and config for each tool (pyright in strict mode). |
| `docker-compose.yml` | • The top-level `version:` key is obsolete and makes Compose print a warning.<br>• `ankane/pgvector` is unpinned and superseded by `pgvector/pgvector`.<br>• There was no volume, so data was lost whenever the container was recreated.<br>• There was no healthcheck. | • Removed `version:`.<br>• Switched to `pgvector/pgvector:pg17`, which pins the Postgres major version.<br>• Added a named volume.<br>• Added a `pg_isready` healthcheck. |
| `custom_components.py` | • `run` is annotated `-> str` but returns a dict.<br>• It reports errors with `print` and returns `None` where a `str` is declared, so failures are silently swallowed.<br>• It calls the global `openai` module instead of a configured client, and the model is hard-coded.<br>• An empty model response would be returned as `None` instead of being treated as an error. | • `run` returns a `TypedDict` matching its `output_types`.<br>• Unreadable images raise `ImageProcessingError` and are logged; no more `print`.<br>• The model and the OpenAI client are constructor parameters. The client defaults to one configured from the environment, created on first use.<br>• An empty response raises `ImageProcessingError`. |

### Known, not yet fixed

| Where | Problem | Plan |
|---|---|---|
| Database credentials | They are hard-coded in `docker-compose.yml`. | Acceptable for a local PoC. The app will read its connection string from settings/env, so nothing else depends on these values. |
| Dataset (`data.zip`) | • Some recipe files start with a blank line.<br>• Ingredient lines are indented.<br>• The text contains non-ASCII characters (`jalapeño`, `°F`).<br>• Recipes 01/14 (stir-fry) and 04/18 (shrimp) are near-duplicates. | • The parser will tolerate the formatting, with tests over all 20 files.<br>• The near-duplicates are kept: they are real data, and retrieval simply returns both. |
