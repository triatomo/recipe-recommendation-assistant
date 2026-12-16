# What's for Dinner

A FastAPI service that recommends a recipe for the ingredients you have, described as text, shown
in a photo, or both. It finds the best-matching recipes in a Postgres (pgvector) store and asks an
OpenAI chat model to write the answer from them (RAG).

## Running the application

Prerequisites: [Docker](https://docs.docker.com/get-docker/) (running, with port 5432 free),
[uv](https://docs.astral.sh/uv/getting-started/installation/) (it installs Python 3.12 itself),
and an OpenAI API key.

```bash
unzip python-eng-submission-Tria-Hertomo.zip -d whats-for-dinner && cd whats-for-dinner
cp .env.example .env
vi .env                            # set OPENAI_API_KEY (any editor works)
docker compose up -d --wait        # Postgres with pgvector; --wait returns once it is healthy
uv sync                            # Python 3.12 and all dependencies
uv run uvicorn whats_for_dinner.main:app --reload   # ingests data.zip, then serves on http://127.0.0.1:8000
```

The API ingests the recipes on every startup, before it accepts requests ("Ingested 20 recipes
from data.zip" in the log). To ingest without starting the API: `uv run whats-for-dinner ingest`.

Interactive API docs are at http://127.0.0.1:8000/docs. To try the pipeline without the API:
`uv run python scripts/try_recommendation.py "chicken, rice and soy sauce"` (add
`--image path/to/photo.webp` to include a photo).

Checks:

```bash
uv run pytest                      # database tests are skipped if Postgres is not running
uv run pyright                     # strict type checking
uv run ruff check . && uv run ruff format --check .
```

Ingestion reads `data.zip` directly, so there is no need to extract it. It can run any number of
times: each recipe has a stable id (`recipe-01` for `01.txt`), so a second run overwrites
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
controller: it validates the form fields (`ingredients` text and an optional `image` upload) and
calls the recommendation service. The app
([`main.py`](src/whats_for_dinner/main.py)) creates the database and OpenAI clients once at
startup, closes them on shutdown, and maps domain errors to HTTP responses:

| Situation | Status | Body |
|---|---|---|
| `ingredients` over 1000 characters | 422 | FastAPI's validation `detail` |
| No text and no image, only whitespace, or a photo with no recognisable ingredients | 400 | `{"error": "Describe at least one ingredient, or upload a photo that shows some"}` |
| Text that names no food (e.g. "car tyres", "hello"), and no photo with food | 400 | `{"error": "No food ingredients found; describe what you have, ..."}` |
| Upload over 10 MB, or not a readable image | 400 | `{"error": "The image is larger than 10 MB"}` or `{"error": "The file is not a readable image"}` |
| No recipes stored (e.g. the table was emptied while the API runs) | 503 | `{"error": "No recipes are stored; run ..."}` |
| Database unreachable | 503 | `{"error": "The recipe database is unavailable"}` |
| OpenAI call failed, e.g. a wrong key | 502 | `{"error": "The language model service failed"}` |
| Model answer unusable or based on a recipe it was not offered, or a malformed ingredient list from the photo or text check | 502 | `{"error": "..."}` |

Database and OpenAI failures are logged in full but returned generically, so connection details
and upstream messages do not leak to clients.

### Recommendation flow

```
POST /recommend_recipe  (ingredients text and/or image)                       api/routes.py
  │
  ├─ image ─► vision model lists the food in the photo                         image_ingredients.py
  │           (converted to JPEG, max 1024 px; > 10 MB or unreadable: 400)
  ├─ text ──► chat model lists the food in the text                            text_ingredients.py
  │           ("I have some chicken and car tyres" → chicken)
  ▼
food list = text food + photo food                    nothing given / no food at all: 400
  ▼
embed the food list (text-embedding-3-small)                                   recipes/embeddings.py
  ▼
top 3 recipes by cosine similarity (pgvector)         none stored: 503         recipes/repository.py
  ▼
chat model picks one candidate and writes it as Markdown                       prompts.py, writer.py
  (structured output: source_file, matched_ingredients, recipe_markdown)
  ▼
source must be one of the candidates                  otherwise: 502           service.py
no matched ingredients → add a "closest match" note under the title
  ▼
JSON: recipe_markdown, source, matched_ingredients, candidates, text_ingredients, image_ingredients
```

How the chat model chooses ([`prompts.py`](src/whats_for_dinner/recommendation/prompts.py)): the
candidate whose **Ingredients list** contains the most of the user's ingredients. Plain variants
and general lines count ("potatoes" for "mixed vegetables"); swaps ("quinoa" for rice) and mentions
in the instructions ("serve over rice") do not. Ties go to the recipe needing the fewest ingredients
the user did not mention.

Every step is logged, so each answer is traceable to the dataset:

```
INFO ...service: Food ingredients in the text: pasta, basil, pine nuts
INFO ...service: Searching for: pasta, basil, pine nuts
INFO ...service: Candidate recipes: Pesto Pasta (13.txt, 0.72), Easy Tomato Pasta (02.txt, 0.57), Caprese Chicken (16.txt, 0.45)
INFO ...service: Answer based on: Pesto Pasta (13.txt, 0.72)
INFO ...service: Matching ingredients: pasta, basil, pine nuts
```

The service ([`service.py`](src/whats_for_dinner/recommendation/service.py)) depends on small
protocols (embed, find, write, read image, read text) rather than on Haystack or OpenAI directly,
so its tests run with fakes and the providers can be swapped.

### Ingestion flow

```
data.zip ─► read data/recipes/*.txt ─► parse ─► Haystack Document ─► embed (OpenAI) ─► recipes table
```

Runs on every API startup ([`main.py`](src/whats_for_dinner/main.py)), and on demand with
`uv run whats-for-dinner ingest` ([`cli.py`](src/whats_for_dinner/cli.py)). If it fails (database
down, wrong API key, broken `data.zip`), the API does not start, instead of serving requests it
cannot answer.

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

- **Models:** `gpt-4o-mini` (answer, food check, photos) and `text-embedding-3-small`; small models
  suffice for 20 short recipes. All configurable in `.env`; a new embedding model needs re-ingestion.
- **Ingestion on every startup:** simpler than checking whether the data changed; it re-embeds all
  20 recipes (a fraction of a cent, a few seconds, also on each `--reload` restart). A malformed
  recipe file stops it (curated data, so likely a real problem); recipes removed from `data.zip`
  stay in the database.
- **Always a recipe for food input:** no similarity threshold, `TOP_K=3`. When nothing matches, the
  code adds a "closest match" note (see [Tuning](#tuning-the-recommendation)).
- **No "missing ingredients" list:** `gpt-4o-mini` got it wrong in every test run, and it is not
  required. It would need to be computed in code.
- **Non-food is rejected by a model check**, not a threshold: one extra cheap call per request. It is
  generous on purpose ("something spicy" passes; "chicken and car tyres" is searched as "chicken").
- **Untrusted input:** only the food check sees the raw text, inside `<ingredients>` tags; the recipe
  writer sees only the extracted list. This reduces but does not remove prompt injection.
- **Photos are approximate:** small items can be missed, absent ones added, and runs can differ;
  `image_ingredients` shows what was recognised.

## Tuning the recommendation

Each change was tested with real calls on the same queries and kept only if nothing regressed.

| Attempt | Result | Kept |
|---|---|---|
| Flexible counting and the tie rule (see above) | "potatoes": Banana Pancakes → Quick Vegetable Soup | ✅ |
| Temperature 0 for the recipe writer | Repeatable choices, but the model stopped writing its "none fits" sentence | ✅ |
| Required `matched_ingredients`; the code adds the note when it is empty | "Closest match" note shown every time nothing fits ("apple") | ✅ |
| Similarity threshold (≤ 0.20 → no recipe) | Cannot separate: "lime" (used) 0.20 < "lamb" 0.23, "chocolate" 0.25 (unused) | ❌ |
| `TOP_K=4` | Fixes "lime", but "potatoes" got Banana Pancakes in 1 of 3 runs | ❌ |
| Food check before searching | "car tyres", "hello" → 400 instead of a recipe | ✅ |
| Search only the extracted food | Chatty input searches like a clean list (0.46 → 0.57) | ✅ |
| Photo prompt: food only, each item once | Knife no longer listed; duplicates still possible | ✅ |

### Known limits

- **"lime"**: retrieval misses minor ingredients, because each recipe is one vector of what the dish
  is about. The guacamole ranks 4th, so the model never sees it. Fix: hybrid search (Haystack's
  `PgvectorKeywordRetriever`).
- **"rice"**: the model picks Beef Stir-Fry ("serve over rice") over Mushroom Risotto (Arborio rice),
  against the prompt. Fix: count matches in code.
- **`matched_ingredients` is inconsistent**: "carrots" counts for "mixed vegetables", "potatoes" does
  not.
- **Close ties can flip**: guacamole vs. stuffed peppers for avocado, tomatoes and bell peppers.

## API examples

The endpoint takes multipart form fields: `ingredients` (text), `image` (a photo), or both.

```bash
curl -X POST http://127.0.0.1:8000/recommend_recipe -F "ingredients=pasta, basil and pine nuts"
```

```json
{
  "recipe_markdown": "# Pesto Pasta\n## Ingredients\n- 8 oz pasta\n- 2 cups fresh basil leaves\n...\n## Instructions\n1. Cook pasta according to package instructions.\n...",
  "source": {"source_file": "13.txt", "title": "Pesto Pasta", "score": 0.721},
  "matched_ingredients": ["pasta", "basil", "pine nuts"],
  "candidates": [
    {"source_file": "13.txt", "title": "Pesto Pasta", "score": 0.721},
    {"source_file": "02.txt", "title": "Easy Tomato Pasta", "score": 0.571},
    {"source_file": "16.txt", "title": "Caprese Chicken", "score": 0.454}
  ],
  "text_ingredients": ["pasta", "basil", "pine nuts"],
  "image_ingredients": []
}
```

- `recipe_markdown`: the recipe as a Markdown string.
- `source`: the dataset recipe the answer is based on.
- `matched_ingredients`: the user's ingredients the model found in that recipe; when empty, the
  recipe carries a "closest match" note.
- `candidates`: every recipe retrieved and offered to the model, best match first, with its cosine
  similarity to the query.
- `text_ingredients`: the food found in the text. This list, not the text itself, is what gets
  searched, together with `image_ingredients`.
- `image_ingredients`: what the vision model recognised in the photo; empty without one.

The same request writes these lines to the server log:

```
INFO whats_for_dinner.recommendation.service: Food ingredients in the text: pasta, basil, pine nuts
INFO whats_for_dinner.recommendation.service: Searching for: pasta, basil, pine nuts
INFO whats_for_dinner.recommendation.service: Candidate recipes: Pesto Pasta (13.txt, 0.72), Easy Tomato Pasta (02.txt, 0.57), Caprese Chicken (16.txt, 0.45)
INFO whats_for_dinner.recommendation.service: Answer based on: Pesto Pasta (13.txt, 0.72)
INFO whats_for_dinner.recommendation.service: Matching ingredients: pasta, basil, pine nuts
```

Any wording works, e.g. `-F "ingredients=I have some chicken, leftover rice and a bottle of soy sauce"`:
only the food in it (`chicken, rice, soy sauce`) is searched, so it finds the same recipe as the
plain list.

The response is compact JSON, so the recipe arrives as one string with `\n` escapes. To read it in a
terminal, pipe it through [jq](https://jqlang.org) (preinstalled on macOS; `apt install jq` on
Debian/Ubuntu):

```bash
# The whole response, indented
curl -s -X POST http://127.0.0.1:8000/recommend_recipe -F "ingredients=pasta, basil" | jq

# Only the recipe, as plain Markdown
curl -s -X POST http://127.0.0.1:8000/recommend_recipe -F "ingredients=pasta, basil" | jq -r .recipe_markdown

# The recipe, then which dataset recipe it is based on
curl -s -X POST http://127.0.0.1:8000/recommend_recipe -F "ingredients=pasta, basil" \
  | jq -r '.recipe_markdown, "\nBased on: \(.source.title) (\(.source.source_file))"'
```

With a photo (example photos are in `data.zip`; extract them with
`unzip data.zip 'data/example_food_photos/*'`):

```bash
curl -X POST http://127.0.0.1:8000/recommend_recipe \
  -F "image=@data/example_food_photos/food1.webp" -F "ingredients=lime"
```

```
INFO ...service: Ingredients recognised in the image: avocado, broccoli, lettuce, tomatoes, yellow bell pepper, green bell pepper
INFO ...service: Food ingredients in the text: lime
INFO ...service: Searching for: lime, avocado, broccoli, lettuce, tomatoes, yellow bell pepper, green bell pepper
INFO ...service: Candidate recipes: Simple Guacamole (03.txt, 0.48), Quinoa Black Bean Salad (07.txt, 0.44), Stuffed Bell Peppers (19.txt, 0.41)
INFO ...service: Answer based on: Simple Guacamole (03.txt, 0.48)
INFO ...service: Matching ingredients: lime, avocado, tomatoes
```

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
| `custom_components.py` (later replaced by [`recommendation/image_ingredients.py`](src/whats_for_dinner/recommendation/image_ingredients.py)) | • `run` is annotated `-> str` but returns a dict.<br>• It reports errors with `print` and returns `None` where a `str` is declared, so failures are silently swallowed.<br>• It calls the global `openai` module instead of a configured client, and the model is hard-coded.<br>• An empty model response would be returned as `None` instead of being treated as an error. | • `run` returns a `TypedDict` matching its `output_types`.<br>• Unreadable images raise `ImageProcessingError` and are logged; no more `print`.<br>• The model and the OpenAI client are constructor parameters. The client defaults to one configured from the environment, created on first use.<br>• An empty response raises `ImageProcessingError`. |
| `custom_components.py`, after the fix | • It still had comments that describe *what* the code does (`# Open the image using PIL`), the style CONVENTIONS.md calls bad.<br>• It was synchronous and took a file path, while the API is async and receives uploads as bytes.<br>• It sent photos at full size, so a large photo cost more tokens without helping recognition. | Replaced by [`recommendation/image_ingredients.py`](src/whats_for_dinner/recommendation/image_ingredients.py) when the image input (bonus) was built: async, takes bytes, scales photos down to 1024 px, and asks for the ingredients as structured output. |

### Known, not yet fixed

| Where | Problem | Plan |
|---|---|---|
| Database credentials | They are hard-coded in `docker-compose.yml`. | Acceptable for a local PoC. The app reads its connection string from `DATABASE_URL`, so nothing else depends on these values. |
| Dataset (`data.zip`) | • Some recipe files start with a blank line.<br>• Ingredient lines are indented.<br>• The text contains non-ASCII characters (`jalapeño`, `°F`).<br>• Recipes 01/14 (stir-fry) and 04/18 (shrimp) are near-duplicates. | • The parser tolerates the formatting, tested against all 20 files ([`parser_test.py`](src/whats_for_dinner/recipes/parser_test.py)).<br>• The near-duplicates are kept: they are real data, and retrieval simply returns both. |
