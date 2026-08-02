# Grox Local Text Pipeline

This directory contains a local-only reconstruction of Grox. It intentionally
supports text posts and local compute only. The original Strato, thrift, Kafka,
gRPC, media, ASR, and production publishing integrations are not part of this
runtime.

## Runtime flow

```text
LocalJsonlTaskGenerator
        |
        v
Dispatcher process --task queue--> Engine process
        ^                              |
        |                              v
        +---------result queue---- PlanMaster
        |
        v
Local JSONL result sink

PlanMaster
    +-- Grok classifiers
    +-- FastEmbed text embedding
    +-- local result merge
```

`grox.main` creates a multiprocessing context and starts the engine and
dispatcher. The dispatcher reads text-only `TaskPayload` records from a JSONL
file. The engine runs every plan selected by each payload's eligibility and
returns one merged `TaskResult`. The dispatcher appends terminal results to a
local JSONL output file.

## Local plans

- `PlanInitialBanger`: original-post quality classification with Grok.
- `PlanSpamComment`: low-follower reply spam classification with Grok.
- `PlanReplyRanking`: high-visibility reply scoring with Grok.
- `PlanPostSafety`: optional text safety metadata classification with Grok.
- `PlanSafetyPtos`: optional text policy classification with Grok.
- `PlanTextEmbedding`: local open-source text embeddings through FastEmbed.

There are no production source or sink tasks in these plans. Results are
returned to the dispatcher, logged, and written to a local JSONL file. Nothing
is written to Kafka, Strato, Manhattan, or any external datastore.

## Models

Grok calls use LiteLLM and the xAI API. The default is `xai/grok-4.5`; set
`GROX_MODEL` to use another xAI model.

Text embeddings use FastEmbed with `BAAI/bge-small-en-v1.5` by default. It is a
384-dimensional text model executed locally with ONNX Runtime. The model is
downloaded on first use and then read from the local cache.

## Run locally

From the repository root:

```bash
cp .env.example .env.local
# Add your XAI_API_KEY to .env.local
uv sync --project grox
uv run --project grox python -m grox.main
```

`.env.local` is loaded automatically and ignored by Git. Stop the service with
Ctrl+C.

The sample input at `grox/fixtures/posts.jsonl` exercises:

1. original-post Banger classification plus a local text embedding;
2. low-follower reply spam classification;
3. high-visibility reply ranking.

Successful output includes the Grok categories or reply score and the local
embedding dimension.

## JSONL input

Set `GROX_INPUT_FILE` in `.env.local` to choose the input file. Relative paths
are resolved from the directory where Grox is launched. Each nonblank line must
contain one JSON object:

```json
{"payload_id":"my-post-1","post":{"id":"1","text":"A text-only post","user":{"id":42,"handle":"local_user","follower_count":100}},"eligibilities":["banger_initial_screen","text_embedding"],"deadline_secs":300}
```

`payload_id` is optional and defaults to `local-<post.id>`.
`deadline_secs` is optional and defaults to 300. `eligibilities` must contain at
least one of:

- `banger_initial_screen`
- `spam_comment`
- `reply_ranking`
- `post_safety`
- `safety_ptos`
- `text_embedding`

Reply classifiers need at least one parent post in `post.ancestors`. Grox
validates the complete file at startup, reports malformed records with their
line number, and rejects duplicate payload IDs.

## JSONL output

Set `GROX_OUTPUT_FILE` in `.env.local` to choose the result file. It defaults to
`grox/results/results.jsonl`; its parent directory is created automatically and
ignored by Git. Results are appended, so previous runs are preserved.

Each line contains `written_at` followed by the complete `TaskResult`, including
the original task, classifications, reply scores, safety annotations, full text
embedding vector, timing fields, and success or error details. Successful tasks
are written before acknowledgment. Failed attempts are retried without being
written; only the final failed result is appended after retries are exhausted.
