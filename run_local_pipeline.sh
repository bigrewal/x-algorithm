#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

THUNDER_INPUT="${THUNDER_INPUT:-$ROOT_DIR/thunder/fixtures/local_request.json}"
THUNDER_OUTPUT="${THUNDER_OUTPUT:-$ROOT_DIR/thunder/results/in_network_posts.json}"
PHOENIX_ARTIFACTS="${PHOENIX_ARTIFACTS:-$ROOT_DIR/phoenix/artifacts/oss-phoenix-artifacts}"
PHOENIX_OUTPUT="${PHOENIX_OUTPUT:-$ROOT_DIR/phoenix/results/unified_results.json}"
FEED_OUTPUT="${FEED_OUTPUT:-$ROOT_DIR/home-mixer/results/feed.json}"

TOP_K_RETRIEVAL="${TOP_K_RETRIEVAL:-200}"
TOP_K_DISPLAY="${TOP_K_DISPLAY:-10}"
RESULT_SIZE="${RESULT_SIZE:-20}"
MINIMUM_SCORE="${MINIMUM_SCORE:-0.0}"
AUTHOR_DIVERSITY_DECAY="${AUTHOR_DIVERSITY_DECAY:-0.5}"
AUTHOR_DIVERSITY_FLOOR="${AUTHOR_DIVERSITY_FLOOR:-0.2}"

for command in cargo uv; do
    if ! command -v "$command" >/dev/null 2>&1; then
        echo "Missing required command: $command" >&2
        exit 1
    fi
done

if [[ ! -f "$THUNDER_INPUT" ]]; then
    echo "Thunder input not found: $THUNDER_INPUT" >&2
    exit 1
fi

if [[ ! -d "$PHOENIX_ARTIFACTS" ]]; then
    echo "Phoenix artifacts not found: $PHOENIX_ARTIFACTS" >&2
    exit 1
fi

echo "[1/3] Running Thunder in-network retrieval"
cargo run --quiet --manifest-path "$ROOT_DIR/thunder/Cargo.toml" --bin thunder-local -- \
    --input "$THUNDER_INPUT" \
    --output "$THUNDER_OUTPUT"

echo "[2/3] Running Phoenix retrieval and ranking"
uv --project "$ROOT_DIR/phoenix" run "$ROOT_DIR/phoenix/run_pipeline.py" \
    --artifacts_dir "$PHOENIX_ARTIFACTS" \
    --thunder_input "$THUNDER_OUTPUT" \
    --output_file "$PHOENIX_OUTPUT" \
    --top_k_retrieval "$TOP_K_RETRIEVAL" \
    --top_k_display "$TOP_K_DISPLAY"

echo "[3/3] Running Home Mixer"
cargo run --quiet --manifest-path "$ROOT_DIR/home-mixer/Cargo.toml" -- \
    --input "$PHOENIX_OUTPUT" \
    --output "$FEED_OUTPUT" \
    --result-size "$RESULT_SIZE" \
    --minimum-score "$MINIMUM_SCORE" \
    --author-diversity-decay "$AUTHOR_DIVERSITY_DECAY" \
    --author-diversity-floor "$AUTHOR_DIVERSITY_FLOOR"

echo "Local feed written to $FEED_OUTPUT"
