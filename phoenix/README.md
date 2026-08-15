# Phoenix: Recommendation System

This repository contains JAX example code for the Phoenix recommendation system, which powers content ranking and retrieval. Phoenix uses transformer-based architectures for both **retrieval** (finding relevant candidates from millions of items) and **ranking** (ordering a smaller set of candidates by predicted engagement).

> **Note:** The sample transformer implementation in this repository is ported from the [Grok-1 open source release](https://github.com/xai-org/grok-1) by xAI. The core transformer architecture comes from Grok-1, adapted here for recommendation system use cases with custom input embeddings and attention masking for candidate isolation. This code is representative of the model used internally with the exception of specific scaling optimizations.

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
  - [Two-Stage Recommendation Pipeline](#two-stage-recommendation-pipeline)
  - [Retrieval: Two-Tower Model](#retrieval-two-tower-model)
  - [Ranking: Transformer with Candidate Isolation](#ranking-transformer-with-candidate-isolation)
- [Key Design Decisions](#key-design-decisions)
- [Running the Code](#running-the-code)
- [License](#license)

---

## Overview

Phoenix is a recommendation system that predicts user engagement (likes, reposts, replies, etc.) for content. It operates in two stages:

1. **Retrieval**: Efficiently narrow down millions of candidates to hundreds using approximate nearest neighbor (ANN) search
2. **Ranking**: Score and order the retrieved candidates using a more expressive transformer model

### About This Release

- **Smaller model**: This is a mini version of the Phoenix model (128-dim, 4-layer transformer) trained on the same real-time engagement data as the production system. Production uses a larger model with more layers and wider embeddings.
- **Frozen checkpoint**: Production Phoenix is trained continuously on real-time data. This release is a frozen checkpoint from that continuous training process — a snapshot at a point in time.
- **Sports corpus**: The included retrieval corpus (`sports_corpus.npz`) contains 84,564 sports-related post IDs, filtered by the "Sports" topic. This serves as a demo corpus for the retrieval stage.

---

## Architecture

### Two-Stage Recommendation Pipeline

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                           RECOMMENDATION PIPELINE                               │
├─────────────────────────────────────────────────────────────────────────────────┤
│                                                                                 │
│   ┌──────────┐     ┌─────────────────────┐     ┌─────────────────────┐          │
│   │          │     │                     │     │                     │          │
│   │   User   │────▶│   STAGE 1:          │────▶│   STAGE 2:          │────▶ Feed│
│   │ Request  │     │   RETRIEVAL         │     │   RANKING           │          │
│   │          │     │   (Two-Tower)       │     │   (Transformer)     │          │
│   └──────────┘     │                     │     │                     │          │
│                    │   Millions → 1000s  │     │   1000s → Ranked    │          │
│                    └─────────────────────┘     └─────────────────────┘          │
│                                                                                 │
└─────────────────────────────────────────────────────────────────────────────────┘
```

---

### Retrieval: Two-Tower Model

The retrieval stage uses a **two-tower architecture** that enables efficient similarity search at scale.

#### How Retrieval Works

1. **User Tower**: Encodes user features and engagement history through a transformer to produce a normalized user embedding `[B, D]`
2. **Candidate Tower**: Computes normalized embeddings for all items in the corpus `[N, D]`
3. **Similarity Search**: Retrieves top-K candidates using dot product similarity

---

### Ranking: Transformer with Candidate Isolation

The ranking model uses a transformer architecture where **candidates cannot attend to each other** during inference. This is a critical design choice that ensures the score for a candidate doesn't depend on which other candidates are in the batch


#### Ranking Model Architecture

```
                              PHOENIX RANKING MODEL
    ┌────────────────────────────────────────────────────────────────────────────┐
    │                                                                            │
    │                              OUTPUT LOGITS                                 │
    │                        [B, num_candidates, num_actions]                    │
    │                                    │                                       │
    │                                    │ Unembedding                           │
    │                                    │ Projection                            │
    │                                    │                                       │
    │                    ┌───────────────┴───────────────┐                       │
    │                    │                               │                       │
    │                    │    Extract Candidate Outputs  │                       │
    │                    │    (positions after history)  │                       │
    │                    │                               │                       │
    │                    └───────────────┬───────────────┘                       │
    │                                    │                                       │
    │                    ┌───────────────┴───────────────┐                       │
    │                    │                               │                       │
    │                    │         Transformer           │                       │
    │                    │     (with special masking)    │                       │
    │                    │                               │                       │
    │                    │   Candidates CANNOT attend    │                       │
    │                    │   to each other               │                       │
    │                    │                               │                       │
    │                    └───────────────┬───────────────┘                       │
    │                                    │                                       │
    │    ┌───────────────────────────────┼───────────────────────────────┐       │
    │    │                               │                               │       │
    │    ▼                               ▼                               ▼       │
    │ ┌──────────┐              ┌─────────────────┐              ┌────────────┐  │
    │ │   User   │              │     History     │              │ Candidates │  │
    │ │Embedding │              │   Embeddings    │              │ Embeddings │  │
    │ │  [B, 1]  │              │    [B, S, D]    │              │  [B, C, D] │  │
    │ │          │              │                 │              │            │  │
    │ │ User     │              │ Posts + Authors │              │ Posts +    │  │
    │ │ Hashes   │              │ + Actions +     │              │ Authors +  │  │
    │ │          │              │ Product Surface │              │ Product    │  │
    │ └──────────┘              └─────────────────┘              │ Surface    │  │
    │                                                            └────────────┘  │
    │                                                                            │
    └────────────────────────────────────────────────────────────────────────────┘
```

#### Attention Mask: Candidate Isolation

A key detail is the **attention mask** that prevents candidates from attending to each other while still allowing them to attend to the user and history:

```
                    ATTENTION MASK VISUALIZATION

         Keys (what we attend TO)
         ─────────────────────────────────────────────▶

         │ User │    History (S positions)    │   Candidates (C positions)    │
    ┌────┼──────┼─────────────────────────────┼───────────────────────────────┤
    │    │      │                             │                               │
    │ U  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✗   ✗   ✗    │
    │    │      │                             │                               │
    ├────┼──────┼─────────────────────────────┼───────────────────────────────┤
 Q  │    │      │                             │                               │
 u  │ H  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✗   ✗   ✗    │
 e  │ i  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✗   ✗   ✗    │
 r  │ s  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✗   ✗   ✗    │
 i  │ t  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✗   ✗   ✗    │
 e  │    │      │                             │                               │
 s  ├────┼──────┼─────────────────────────────┼───────────────────────────────┤
    │    │      │                             │  DIAGONAL ONLY (self-attend)  │
 │  │ C  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✓   ✗   ✗   ✗   ✗   ✗   ✗    │
 │  │ a  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✓   ✗   ✗   ✗   ✗   ✗    │
 │  │ n  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✓   ✗   ✗   ✗   ✗    │
 │  │ d  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✓   ✗   ✗   ✗    │
 │  │ i  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✓   ✗   ✗    │
 │  │ d  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✗   ✓   ✗    │
 ▼  │ s  │  ✓   │  ✓   ✓   ✓   ✓   ✓   ✓   ✓  │  ✗   ✗   ✗   ✗   ✗   ✗   ✓    │
    │    │      │                             │                               │
    └────┴──────┴─────────────────────────────┴───────────────────────────────┘

    ✓ = Can attend (1)          ✗ = Cannot attend (0)

    Legend:
    ├─ User + History: Full bidirectional attention among themselves
    ├─ Candidates → User/History: Candidates CAN attend to user and history  
    └─ Candidates → Candidates: Candidates CANNOT attend to each other (only self)
```

---

## Key Design Decisions

### 1. Hash-Based Embeddings

Both models use multiple hash functions for embedding lookup

### 2. Shared Architecture

The retrieval user tower uses the same transformer architecture as the ranking model

### 3. Multi-Action Prediction

The ranking model predicts multiple engagement types simultaneously:

```
Output: [B, num_candidates, num_actions]
                              │
                              ▼
        ┌─────────────────────────────────────┐
        │ Like │ Repost │ Reply │ Click │ ... │
        └─────────────────────────────────────┘
```

---

## Running the Code

### Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then install dependencies:

```shell
uv sync
```

Or with pip:

```shell
pip install jax jaxlib dm-haiku numpy
```

### Running the End-to-End Pipeline

The pipeline runs retrieval followed by ranking on a pre-built sports corpus using exported model artifacts.

#### 1. Download and extract artifacts

Download `oss-phoenix-artifacts.zip` from the `phoenix/artifacts/` directory (stored via Git LFS), then extract:

```shell
cd phoenix
unzip artifacts/oss-phoenix-artifacts.zip -d artifacts/
```

This creates `artifacts/oss-phoenix-artifacts/` containing:

```
oss-phoenix-artifacts/
  retrieval/
    model_params.npz          # Retrieval transformer + candidate tower weights (3 MB)
    embedding_tables.npz      # User/item/author hash embeddings, 1M each (1.4 GB)
    config.json               # Model config + hash function parameters
  ranker/
    model_params.npz          # Ranking transformer + action head weights (3 MB)
    embedding_tables.npz      # User/item/author hash embeddings, 1M each (1.4 GB)
    config.json               # Model config + hash function parameters
  sports_corpus.npz           # 84,564 sports posts with pre-computed candidate representations
  example_sequence.json       # Example user action history (3 posts: NFL, NBA, NHL)
```

#### 2. Run the pipeline

```shell
uv run run_pipeline.py --artifacts_dir artifacts/oss-phoenix-artifacts
```

This will:
1. Load the retrieval and ranking models from the exported checkpoints
2. Load the example user history (3 sports posts the user liked and dwelled on)
3. **Retrieve** the top-200 most relevant posts from the 84,564-post sports corpus using dot-product similarity
4. **Rank** the retrieved posts by predicted engagement (favorite, reply, repost, dwell, video view)
5. Print the final ranked list and write every ranked candidate to `results/phoenix_results.json`

#### 3. Customize

- **Change the user history**: Pass `--sequence_file path/to/sequence.json`. Each history item needs a `post_id`, `author_id`, and `actions` (action index to numeric value mapping). Action indices follow the proto `ActionName` enum: `1` = favorite, `4` = reply, `5` = quote, `6` = repost, `11` = dwell, `13` = video quality view. Invalid IDs, action indices, and values are rejected with a contextual error.
- **Adjust retrieval depth**: Use `--top_k_retrieval 500` to retrieve more candidates before ranking.
- **Display more results**: Use `--top_k_display 50` to show more rows in the terminal. This does not limit the JSON output.
- **Change the output path**: Use `--output_file path/to/results.json`. The parent directory is created automatically and the file is replaced on each run.

Example local sequence:

```json
{
  "user_id": 12345,
  "history": [
    {
      "post_id": 2055082803453378718,
      "author_id": 19426551,
      "actions": {"1": 1.0, "11": 1.0},
      "label": "optional local note"
    }
  ]
}
```

The result JSON includes run metadata, score weights, and all retrieved
candidates in final rank order. Each candidate contains its retrieval rank,
post and author IDs, topics, URL, retrieval and weighted scores, and predicted
engagement probabilities.

### Model Architecture (Mini Config)

| Parameter | Value |
|---|---|
| Embedding dimension | 128 |
| Transformer layers | 4 |
| Attention heads | 4 |
| Key size | 32 |
| Widening factor | 2 |
| History sequence length | 127 |
| Candidate sequence length | 64 |
| User/Item/Author vocab | 1,000,000 each |
| Hashes per entity | 2 |
| Action types | 19 |

### Running Tests

```shell
uv run pytest
```


### Run locally:

```shell
cd phoenix

uv run run_pipeline.py \
  --artifacts_dir artifacts/oss-phoenix-artifacts \
  --output_file results/my_results.json \
  --top_k_retrieval 200 \
  --top_k_display 10

```
