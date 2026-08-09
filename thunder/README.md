# Local Thunder

This directory contains a small, text-only local version of Thunder, X's
in-network candidate store. It loads recent posts from JSON, stores them in the
original thread-safe `PostStore`, retrieves posts from followed authors, and
writes the result as JSON.

The local crate intentionally excludes the production Kafka ingestion, Thrift
deserialization, generated protobufs, gRPC service, Strato client, and xAI
observability dependencies. Small local Rust models replace the unavailable
protobuf types, while a no-op metrics facade preserves the store's original
instrumentation call sites.

## Local flow

```text
Local request JSON
    -> convert relative post ages to timestamps
    -> insert posts into PostStore
    -> retrieve posts from followed authors
    -> exclude requested post IDs
    -> output in-network posts as JSON
```

## Run locally

From the repository root:

```bash
cargo run --manifest-path thunder/Cargo.toml --bin thunder-local -- \
  --input thunder/fixtures/local_request.json \
  --output thunder/results/in_network_posts.json
```

The input contains a request user, followed author IDs, excluded post IDs, and
text-only posts. Posts use `age_seconds` instead of fixed timestamps so the
fixture does not become stale as the store's retention window advances.

The output directory is created automatically. The output is a JSON array of
eligible `LightPost` values ordered according to the local `PostStore` lookup.

## Tests

Run formatting, tests, and strict linting from the repository root:

```bash
cargo fmt --manifest-path thunder/Cargo.toml --check
cargo test --manifest-path thunder/Cargo.toml
cargo clippy --manifest-path thunder/Cargo.toml --all-targets -- -D warnings
```

The tests cover post insertion, ordering, retention, exclusions, deletion
tombstones, replies, video filtering, local input conversion, and the complete
command-line path from fixture to output JSON.

## Current limitations

- Text posts only; media ingestion is not implemented.
- JSON fixtures replace live Kafka events.
- Followed author IDs are supplied by the request rather than Strato.
- No production server or external side effects.
- Metrics are no-ops in local mode.
