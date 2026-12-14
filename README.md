# What's for Dinner

A FastAPI service that recommends a recipe for a list of ingredients. It finds the best-matching
recipes in a Postgres (pgvector) store and asks an OpenAI chat model to write the answer from them
(RAG).

## Running the application

_To be written once the API and ingestion command exist._

## Solution architecture

_To be written._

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
