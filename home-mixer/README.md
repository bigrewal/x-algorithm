# Local Home Mixer

This directory contains a small, local Home Mixer implementation built on the
`xai-candidate-pipeline` crate. It reads the ranked candidates produced by the
local Phoenix pipeline and writes a selected For You feed as JSON.

The local MVP is intentionally text-only. The original production-oriented
Home Mixer source remains in the repository for reference, but it is not part
of this local executable.

## Pipeline

```text
Phoenix result JSON
    -> PhoenixSource
    -> MinimumScoreFilter
    -> AuthorDiversityScorer
    -> TopKSelector
    -> Local feed JSON
```

The source loads Phoenix's ranked candidates. The filter removes candidates
whose Phoenix weighted score is below the configured minimum. The scorer
penalizes repeated appearances from the same author, and the selector returns
the highest-scoring candidates up to the requested result size.

## Run locally

Run this command from the repository root:

```bash
cargo run --manifest-path home-mixer/Cargo.toml -- \
  --input phoenix/results/my_results.json \
  --output home-mixer/results/feed.json \
  --result-size 10 \
  --minimum-score 0.01 \
  --author-diversity-decay 0.5 \
  --author-diversity-floor 0.2
```

The output directory is created automatically. The generated JSON records the
number of retrieved, filtered, and selected candidates. Each selected candidate
includes its new Home Mixer rank and final score alongside its original Phoenix
rank, weighted score, retrieval score, and engagement probabilities.

The available command-line options are:

- `--input`: required Phoenix result JSON file.
- `--output`: output feed path; defaults to `home-mixer/results/feed.json`.
- `--result-size`: maximum selected candidates; defaults to `20`.
- `--minimum-score`: minimum Phoenix weighted score; defaults to `0.0`.
- `--author-diversity-decay`: repeated-author decay; defaults to `0.5`.
- `--author-diversity-floor`: minimum diversity multiplier; defaults to `0.2`.

## Author-diversity scoring

Candidates from an author are considered in descending Phoenix weighted-score
order. The first candidate from that author receives no penalty. Later
candidates use their zero-based position for that author:

```text
multiplier = (1 - floor) * decay^author_position + floor
final_score = phoenix_weighted_score * multiplier
```

For example, with a decay of `0.5` and floor of `0.2`, an author's second
candidate receives a multiplier of `0.6`.

## Tests

Run all Home Mixer tests from the repository root:

```bash
cargo test --manifest-path home-mixer/Cargo.toml
```

The test suite covers the local pipeline components, the public `run` boundary,
the compiled command-line program, JSON output, and rejection of invalid
configuration.

## Current limitations

This local MVP does not yet include:

- A production RPC or HTTP server.
- Live candidate sources.
- Candidate or query hydration.
- Media-specific processing.
- Ads blending.
- External side effects or production observability.
