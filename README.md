# What's for Dinner

A FastAPI service that recommends a recipe for a list of ingredients. It finds the best-matching
recipes in a Postgres (pgvector) store and asks an OpenAI chat model to write the answer from them
(RAG).

## Running the application

```bash
cp .env.example .env               # then fill in OPENAI_API_KEY
docker compose up -d               # Postgres with pgvector
uv sync                            # Python 3.12 and all dependencies
uv run whats-for-dinner ingest     # embed the recipes in data.zip and store them in Postgres
uv run uvicorn whats_for_dinner.main:app --reload   # API on http://127.0.0.1:8000
```

Interactive API docs are at http://127.0.0.1:8000/docs. To try the pipeline without the API:
`uv run python scripts/try_recommendation.py "chicken, rice and soy sauce"`.

Checks:

```bash
uv run pytest                      # database tests are skipped if Postgres is not running
uv run pyright                     # strict type checking
uv run ruff check . && uv run ruff format --check .
```

Ingestion reads `data.zip` directly, so there is no need to extract it. It can be re-run at
any time: each recipe has a stable id (`recipe-01` for `01.txt`), so a second run overwrites
instead of duplicating.

Settings are read from environment variables or `.env` (see [`.env.example`](.env.example)):
the database URL and OpenAI key are required, while models and top-k have defaults.

**Configuration per environment.** `.env` is only for local development. Every other environment
(CI, staging, production) sets its own environment variables, which always take precedence over
`.env`, so each environment has its own configuration without code changes or extra files. Tests
do not depend on either: they pass their settings explicitly.

## Solution architecture

### API

`POST /recommend_recipe` ([`api/routes.py`](src/whats_for_dinner/api/routes.py)) is a thin
controller: it validates the form field and calls the recommendation service. The app
([`main.py`](src/whats_for_dinner/main.py)) creates the database and OpenAI clients once at
startup, closes them on shutdown, and maps domain errors to HTTP responses:

| Situation | Status | Body |
|---|---|---|
| Missing, empty or over-long (> 1000 characters) `ingredients` | 422 | FastAPI's validation `detail` |
| Only whitespace | 400 | `{"error": "Describe at least one ingredient"}` |
| No recipes stored (ingestion has not run) | 503 | `{"error": "No recipes are stored; run ..."}` |
| Database unreachable | 503 | `{"error": "The recipe database is unavailable"}` |
| OpenAI call failed, e.g. a wrong key | 502 | `{"error": "The language model service failed"}` |
| Model answer unusable or based on a recipe it was not offered | 502 | `{"error": "..."}` |

Database and OpenAI failures are logged in full but returned generically, so connection details
and upstream messages do not leak to clients.

### Recommendation

```
ingredients text ─► embed (OpenAI) ─► top-k candidates (pgvector) ─► chat model picks one ─► Markdown recipe + source + candidates
```

Retrieval narrows the 20 recipes down to `TOP_K` (default 3) candidates; the chat model then
chooses one of them and writes it up. [`RecipeRecommender.recommend`](src/whats_for_dinner/recommendation/service.py)
reads top-down:

1. Reject blank input before any paid call.
2. Embed the ingredients with the same model and dimension as the stored recipes.
3. Retrieve the most similar recipes by cosine similarity. An empty result means ingestion has
   not run, which is reported as such.
4. Log the candidates with their scores.
5. Ask the chat model to choose the candidate whose **Ingredients list** contains the most of the
   user's ingredients (mentions in the instructions, such as "serve over rice", do not count) and
   to return it as Markdown ([`prompts.py`](src/whats_for_dinner/recommendation/prompts.py)).
6. Check that the recipe the model reports using is one of the candidates, then log it.

Both log lines make every answer traceable to the dataset:

```
INFO ...service: Candidate recipes: Banana Pancakes (15.txt, 0.49), Mushroom Risotto (09.txt, 0.34), Beef Stir-Fry (14.txt, 0.33)
INFO ...service: Answer based on: Mushroom Risotto (09.txt, 0.34)
```

The model reports its choice through OpenAI structured outputs: its reply must be JSON with a
`source_file` and the `recipe_markdown`, so the source is read from a field rather than parsed out
of free text. An answer based on a recipe that was not offered is rejected as `InvalidAnswerError`.

The service depends on small protocols (embed, find, write) rather than on Haystack or OpenAI
directly, so its tests run with fakes and the providers can be swapped.

### Ingestion

```
data.zip ─► read data/recipes/*.txt ─► parse ─► Haystack Document ─► embed (OpenAI) ─► recipes table
```

- **Parsing** ([`recipes/parser.py`](src/whats_for_dinner/recipes/parser.py)) turns each file into a
  typed `Recipe` (title, ingredients, instructions). It ignores blank lines and indentation and
  rejects files with a missing, empty or out-of-order section.
- **What gets embedded** ([`recipes/documents.py`](src/whats_for_dinner/recipes/documents.py)): only
  the title and ingredients. Queries are lists of ingredients, and the instructions would dilute
  that signal. The full recipe is kept in the document's metadata for the answer.
- **The repository** ([`recipes/repository.py`](src/whats_for_dinner/recipes/repository.py)) is the
  only code that talks to the document store.

### Framework: Haystack

The pipeline uses Haystack, which the challenge names as the default, with its pgvector
integration (`PgvectorDocumentStore`) as the recipe store. Recipes are kept in their own
`recipes` table with cosine similarity and exact nearest-neighbour search: with about
20 recipes an HNSW index adds nothing.

### Deviations from CONVENTIONS.md

| Convention | Deviation | Why, and how it is contained |
|---|---|---|
| Use SQLModel for database models; generate migrations with `alembic --autogenerate` | No SQLModel model and no Alembic. | Haystack's document store creates and owns its table (and the pgvector extension) on first use, so there is no schema of ours to model or migrate. Everything Haystack-specific about the store is created in one place, [`recipes/document_store.py`](src/whats_for_dinner/recipes/document_store.py). |
| Avoid `Any` | Haystack's `Document.meta` is a `dict[str, Any]`. | Converting between `Document` and the typed `Recipe` model happens in one module, [`recipes/documents.py`](src/whats_for_dinner/recipes/documents.py), so the service and API never handle raw metadata. |
| Strict pyright | `reportMissingTypeStubs` is turned off. | `pgvector-haystack` has inline type annotations but ships no `py.typed` marker. Pyright still checks against those annotations; only the missing-stub report is silenced. |

## Assumptions

- **Models: `gpt-4o-mini` for the answer, `text-embedding-3-small` for retrieval.** Small, low-cost
  models are enough for choosing among three short recipes, and both can be changed through `.env`
  (`CHAT_MODEL`, `EMBEDDING_MODEL`). Changing the embedding model or its dimension means
  re-running ingestion, because stored and query embeddings must come from the same model.
- **A malformed recipe file stops ingestion.** The dataset is small and curated, so a broken file
  is more likely a data problem worth fixing than noise worth skipping.
- **Recipes removed from `data.zip` are not removed from the database.** Ingestion only
  adds and overwrites. Fine for a fixed dataset; a real pipeline would sync deletions.
- **No similarity threshold.** The top-k recipes always go to the model, and the prompt tells it
  to say so when none fits. A threshold needs calibrating against real embeddings first;
  the logged scores are the data for that.
- **The answer does not list missing ingredients.** It shows the chosen recipe exactly as in the
  dataset. An earlier "You will also need" section was dropped: `gpt-4o-mini` got the comparison
  wrong in every test run (listing ingredients the user had, missing oil and garlic), and the
  challenge does not ask for it. Computing it in code is the reliable way to bring it back.
- **User input is untrusted.** The ingredients are wrapped in `<ingredients>` tags, and the system
  prompt tells the model to treat them only as a description of what the user has. This lowers,
  but does not remove, the risk of prompt injection.
- **Every run re-embeds all recipes.** With 20 recipes this costs a fraction of a cent, so skipping
  unchanged recipes was not worth the complexity.

## API examples

The endpoint takes a form field, so the bonus image upload can later be added as a second field
of the same request.

```bash
curl -X POST http://127.0.0.1:8000/recommend_recipe -F "ingredients=pasta, basil and pine nuts"
```

```json
{
  "recipe_markdown": "# Pesto Pasta\n## Ingredients\n- 8 oz pasta\n- 2 cups fresh basil leaves\n...\n## Instructions\n1. Cook pasta according to package instructions.\n...",
  "source": {"source_file": "13.txt", "title": "Pesto Pasta", "score": 0.708},
  "candidates": [
    {"source_file": "13.txt", "title": "Pesto Pasta", "score": 0.708},
    {"source_file": "02.txt", "title": "Easy Tomato Pasta", "score": 0.559},
    {"source_file": "16.txt", "title": "Caprese Chicken", "score": 0.442}
  ]
}
```

- `recipe_markdown`: the recipe as a Markdown string.
- `source`: the dataset recipe the answer is based on.
- `candidates`: every recipe retrieved and offered to the model, best match first, with its cosine
  similarity to the query.

The same request writes these lines to the server log:

```
INFO whats_for_dinner.recommendation.service: Candidate recipes: Pesto Pasta (13.txt, 0.71), Easy Tomato Pasta (02.txt, 0.56), Caprese Chicken (16.txt, 0.44)
INFO whats_for_dinner.recommendation.service: Answer based on: Pesto Pasta (13.txt, 0.71)
```

Any wording works, e.g. `-F "ingredients=I have some chicken, leftover rice and a bottle of soy sauce"`.
To print only the recipe: `curl -s ... | jq -r .recipe_markdown`.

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
| `custom_components.py` | • It still has comments that describe *what* the code does (`# Open the image using PIL`), the style CONVENTIONS.md calls bad.<br>• It is synchronous and takes a file path, while the API is async and receives uploads as bytes. | • Left as received on purpose, so the fix commit shows only the bug fixes.<br>• Both are addressed when the image input (bonus) uses this code. |
| Database credentials | They are hard-coded in `docker-compose.yml`. | Acceptable for a local PoC. The app reads its connection string from `DATABASE_URL`, so nothing else depends on these values. |
| Dataset (`data.zip`) | • Some recipe files start with a blank line.<br>• Ingredient lines are indented.<br>• The text contains non-ASCII characters (`jalapeño`, `°F`).<br>• Recipes 01/14 (stir-fry) and 04/18 (shrimp) are near-duplicates. | • The parser tolerates the formatting, tested against all 20 files ([`parser_test.py`](src/whats_for_dinner/recipes/parser_test.py)).<br>• The near-duplicates are kept: they are real data, and retrieval simply returns both. |
