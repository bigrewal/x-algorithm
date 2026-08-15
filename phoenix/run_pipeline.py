# Copyright 2026 X.AI Corp.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""End-to-end retrieval + ranking pipeline from exported artifacts.

Loads exported checkpoints, a pre-computed corpus, and a user action
sequence, then runs:
  1. Retrieval: encode user history → dot product with corpus → top-K
  2. Ranking: score top-K candidates with per-action engagement model

Usage:
    python run_pipeline.py \
        --artifacts_dir ./artifacts \
        --sequence_file ./artifacts/example_sequence.json \
        --corpus_file ./artifacts/sports_corpus.npz \
        --output_file ./results/phoenix_results.json \
        --top_k_retrieval 200 \
        --top_k_display 30

Artifacts directory structure:
    artifacts/
        retrieval/
            model_params.npz
            embedding_tables.npz
            config.json
        ranker/
            model_params.npz
            embedding_tables.npz
            config.json
        sports_corpus.npz           (pre-computed candidate representations)
        example_sequence.json       (user action history)
"""

import argparse
import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

from grok import TransformerConfig
from recsys_model import (
    HashConfig,
    PhoenixModelConfig,
    RecsysBatch,
    RecsysEmbeddings,
)
from recsys_retrieval_model import PhoenixRetrievalModelConfig
from runners import load_embedding_table, load_model_params

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logging.getLogger("jax").setLevel(logging.WARNING)
log = logging.getLogger(__name__)

IDX_FAV = 1  # SERVER_TWEET_FAV
IDX_REPLY = 4  # SERVER_TWEET_REPLY
IDX_QUOTE = 5  # SERVER_TWEET_QUOTE
IDX_RT = 6  # SERVER_TWEET_RETWEET
IDX_DWELL = 11  # CLIENT_TWEET_RECAP_DWELLED
IDX_VQV = 13  # CLIENT_TWEET_VIDEO_QUALITY_VIEW
DEFAULT_OUTPUT_FILE = Path(__file__).resolve().parent / "results" / "phoenix_results.json"


def _hash_ids(ids, scales, biases, modulus, num_buckets):
    """Hash IDs using the same linear congruential hash as training.

    Uses numpy int64 arithmetic (wrapping overflow) to match training.
    """
    ids = np.asarray(ids, dtype=np.int64).ravel()
    scales = np.array(scales, dtype=np.int64)
    biases = np.array(biases, dtype=np.int64)
    n, m = len(ids), len(scales)
    out = np.empty((n, m), dtype=np.int32)
    with np.errstate(over="ignore"):
        for i in range(n):
            for j in range(m):
                raw = (ids[i] * scales[j] + biases[j]) % np.int64(modulus)
                out[i, j] = (
                    0 if ids[i] == 0 else int((int(raw) % (num_buckets - 1)) + 1)
                )
    return out


def positive_int(value):
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return parsed


def map_thunder_posts_to_corpus_indices(thunder_posts, corpus_post_ids):
    """Validate Thunder posts and map their IDs to aligned corpus rows."""
    if not isinstance(thunder_posts, list):
        raise ValueError("Thunder input must be a JSON array")

    corpus_index_by_post_id = {
        int(post_id): index for index, post_id in enumerate(corpus_post_ids)
    }
    thunder_post_ids = []
    for item_number, post in enumerate(thunder_posts, start=1):
        if not isinstance(post, dict):
            raise ValueError(f"Thunder input item {item_number} must be an object")
        post_id = post.get("post_id")
        if isinstance(post_id, bool) or not isinstance(post_id, int):
            raise ValueError(
                f"Thunder input item {item_number} post_id must be an integer"
            )
        thunder_post_ids.append(post_id)

    missing_post_ids = [
        post_id
        for post_id in thunder_post_ids
        if post_id not in corpus_index_by_post_id
    ]
    if missing_post_ids:
        raise ValueError(
            f"{len(missing_post_ids)} Thunder post IDs are missing "
            f"from the Phoenix corpus: {missing_post_ids[:10]}"
        )

    return np.asarray(
        [corpus_index_by_post_id[post_id] for post_id in thunder_post_ids],
        dtype=np.int64,
    )


def union_candidate_indices(retrieval_indices, thunder_indices):
    """Preserve retrieval order and append only new Thunder corpus rows."""
    combined_indices = []
    seen = set()
    for raw_index in (*retrieval_indices, *thunder_indices):
        index = int(raw_index)
        if index not in seen:
            seen.add(index)
            combined_indices.append(index)
    return np.asarray(combined_indices, dtype=np.int64)


def build_candidate_sources(candidate_indices, retrieval_indices, thunder_indices):
    """Return every source that contributed each combined corpus row."""
    retrieval_set = set(map(int, retrieval_indices))
    thunder_set = set(map(int, thunder_indices))
    return [
        [
            source
            for source, source_indices in (
                ("phoenix_retrieval", retrieval_set),
                ("thunder", thunder_set),
            )
            if int(index) in source_indices
        ]
        for index in candidate_indices
    ]


def load_user_sequence(sequence_file, num_actions):
    """Load and validate a local Phoenix user-history JSON document."""
    path = Path(sequence_file).expanduser().resolve()
    try:
        with path.open(encoding="utf-8") as input_file:
            sequence = json.load(input_file)
    except FileNotFoundError as exc:
        raise ValueError(f"Phoenix sequence file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in Phoenix sequence file {path}:{exc.lineno}:{exc.colno}: {exc.msg}"
        ) from exc

    if not isinstance(sequence, dict):
        raise ValueError(f"Phoenix sequence must be a JSON object: {path}")
    user_id = sequence.get("user_id")
    if isinstance(user_id, bool) or not isinstance(user_id, int):
        raise ValueError(f"Phoenix sequence user_id must be an integer: {path}")
    history = sequence.get("history")
    if not isinstance(history, list):
        raise ValueError(f"Phoenix sequence history must be an array: {path}")

    normalized_history = []
    for item_number, item in enumerate(history, start=1):
        location = f"{path} history item {item_number}"
        if not isinstance(item, dict):
            raise ValueError(f"{location} must be an object")
        normalized_item = dict(item)
        for field in ("post_id", "author_id"):
            value = item.get(field)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{location} {field} must be an integer")
        actions = item.get("actions", {})
        if not isinstance(actions, dict):
            raise ValueError(f"{location} actions must be an object")

        normalized_actions = {}
        for raw_index, raw_value in actions.items():
            try:
                action_index = int(raw_index)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{location} has invalid action index {raw_index!r}"
                ) from exc
            if not 0 <= action_index < num_actions:
                raise ValueError(
                    f"{location} action index {action_index} is outside "
                    f"the supported range 0-{num_actions - 1}"
                )
            if isinstance(raw_value, bool):
                raise ValueError(f"{location} action {action_index} must be numeric")
            try:
                action_value = float(raw_value)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{location} action {action_index} must be numeric"
                ) from exc
            if not np.isfinite(action_value):
                raise ValueError(f"{location} action {action_index} must be finite")
            normalized_actions[str(action_index)] = action_value

        normalized_item["actions"] = normalized_actions
        normalized_history.append(normalized_item)

    return {"user_id": user_id, "history": normalized_history}


def build_pipeline_result(
    *,
    user_id,
    history_count,
    corpus_size,
    embedding_dimensions,
    ret_post_ids,
    ret_author_ids,
    ret_scores,
    ret_topics,
    probabilities,
    weighted_scores,
    ranked_indices,
    candidate_sources,
):
    """Build a JSON-serializable result containing every ranked candidate."""
    candidates = []
    for rank, raw_index in enumerate(ranked_indices, start=1):
        index = int(raw_index)
        topic_text = str(ret_topics[index])
        post_id = int(ret_post_ids[index])
        candidates.append(
            {
                "rank": rank,
                "retrieval_rank": index + 1,
                "post_id": post_id,
                "author_id": int(ret_author_ids[index]),
                "sources": candidate_sources[index],
                "topics": [
                    topic.strip()
                    for topic in topic_text.split(",")
                    if topic.strip()
                ],
                "post_url": f"https://x.com/a/status/{post_id}",
                "weighted_score": float(weighted_scores[index]),
                "retrieval_score": float(ret_scores[index]),
                "engagement_probabilities": {
                    "favorite": float(probabilities[index, IDX_FAV]),
                    "reply": float(probabilities[index, IDX_REPLY]),
                    "quote": float(probabilities[index, IDX_QUOTE]),
                    "repost": float(probabilities[index, IDX_RT]),
                    "dwell": float(probabilities[index, IDX_DWELL]),
                    "video_quality_view": float(probabilities[index, IDX_VQV]),
                },
            }
        )

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "user_id": int(user_id),
        "history_items": int(history_count),
        "corpus_size": int(corpus_size),
        "embedding_dimensions": int(embedding_dimensions),
        "retrieved_count": len(candidates),
        "score_weights": {
            "favorite": 1.0,
            "reply": 0.5,
            "repost": 0.3,
            "dwell": 0.2,
        },
        "ranked_candidates": candidates,
    }


def write_pipeline_result(output_file, result):
    """Write one Phoenix pipeline result as a formatted JSON document."""
    path = Path(output_file).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as result_file:
        json.dump(result, result_file, ensure_ascii=False, indent=2)
        result_file.write("\n")
    return path


def build_hash_functions(config):
    """Build hash functions from published config."""
    hp = config["hash_params"]
    pad = 65
    uv = config["user_vocab_size"]
    iv = config["item_vocab_size"]
    av = config["author_vocab_size"]

    def hash_user(user_ids):
        h = _hash_ids(user_ids, hp["user_hash_scales"], hp["user_biases"], hp["user_modulus"], uv)
        return np.where(h == 0, 0, h + pad)

    def hash_item(item_ids):
        h = _hash_ids(item_ids, hp["item_hash_scales"], hp["item_biases"], hp["item_modulus"], iv)
        return np.where(h == 0, 0, h + pad + uv)

    def hash_author(author_ids):
        h = _hash_ids(
            author_ids, hp["author_hash_scales"], hp["author_biases"], hp["author_modulus"], av
        )
        return np.where(h == 0, 0, h + pad + uv + iv)

    return hash_user, hash_item, hash_author


def build_unified_emb_table(emb_dict, config):
    """Reconstruct monolithic embedding table from split tables."""
    emb_size = config["emb_size"]
    uv = config["user_vocab_size"]
    iv = config["item_vocab_size"]
    av = config["author_vocab_size"]
    pad = 65
    table = np.zeros((pad + uv + iv + av, emb_size), dtype=np.float32)
    table[pad : pad + uv] = emb_dict["user_embeddings"]
    table[pad + uv : pad + uv + iv] = emb_dict["item_embeddings"]
    table[pad + uv + iv : pad + uv + iv + av] = emb_dict["author_embeddings"]
    return table


def build_model_config(config, config_class):
    """Build a model config from the published JSON config."""
    kwargs = dict(
        emb_size=config["emb_size"],
        history_seq_len=config["history_seq_len"],
        candidate_seq_len=config["candidate_seq_len"],
        hash_config=HashConfig(
            num_user_hashes=config["num_user_hashes"],
            num_item_hashes=config["num_item_hashes"],
            num_author_hashes=config["num_author_hashes"],
        ),
        product_surface_vocab_size=config.get("product_surface_vocab_size", 16),
        model=TransformerConfig(
            emb_size=config["emb_size"],
            key_size=config["key_size"],
            num_q_heads=config["num_heads"],
            num_kv_heads=config["num_heads"],
            num_layers=config["num_layers"],
            widening_factor=2.0,
            attn_output_multiplier=0.125,
        ),
    )
    if config_class == PhoenixModelConfig:
        kwargs["num_actions"] = config["num_actions"]
        kwargs["post_age_granularity_mins"] = config.get("post_age_granularity_mins", 60)
    elif config_class == PhoenixRetrievalModelConfig:
        kwargs["enable_linear_proj"] = True

    mc = config_class(**kwargs)
    mc.initialize()
    return mc


def main():
    parser = argparse.ArgumentParser(description="Run retrieval + ranking pipeline")
    parser.add_argument("--artifacts_dir", default="./artifacts")
    parser.add_argument(
        "--sequence_file",
        default=None,
        help="Path to user action sequence JSON. Default: artifacts_dir/example_sequence.json",
    )
    parser.add_argument(
        "--corpus_file",
        default=None,
        help="Path to corpus NPZ. Default: artifacts_dir/sports_corpus.npz",
    )
    parser.add_argument(
        "--output_file",
        default=str(DEFAULT_OUTPUT_FILE),
        help="Ranked-result JSON path. Default: phoenix/results/phoenix_results.json",
    )

    parser.add_argument(
        "--thunder_input",
        default=None,
        help="Optional Thunder in-network candidate JSON",
    )

    parser.add_argument("--top_k_retrieval", type=positive_int, default=200)
    parser.add_argument("--top_k_display", type=positive_int, default=30)
    args = parser.parse_args()

    artifacts = args.artifacts_dir
    seq_file = args.sequence_file or os.path.join(artifacts, "example_sequence.json")
    corpus_file = args.corpus_file or os.path.join(artifacts, "sports_corpus.npz")

    with open(os.path.join(artifacts, "retrieval", "config.json")) as f:
        ret_cfg = json.load(f)
    with open(os.path.join(artifacts, "ranker", "config.json")) as f:
        rank_cfg = json.load(f)

    emb_size = ret_cfg["emb_size"]
    num_actions = ret_cfg["num_actions"]
    hist_len = ret_cfg["history_seq_len"]
    cand_len = ret_cfg["candidate_seq_len"]

    log.info("Loading retrieval model...")
    ret_params = load_model_params(os.path.join(artifacts, "retrieval", "model_params.npz"))
    ret_emb = build_unified_emb_table(
        load_embedding_table(os.path.join(artifacts, "retrieval", "embedding_tables.npz")),
        ret_cfg,
    )

    log.info("Loading ranker model...")
    rank_params = load_model_params(os.path.join(artifacts, "ranker", "model_params.npz"))
    rank_emb = build_unified_emb_table(
        load_embedding_table(os.path.join(artifacts, "ranker", "embedding_tables.npz")),
        rank_cfg,
    )

    log.info("Loading corpus...")
    corpus = np.load(corpus_file, allow_pickle=True)
    corpus_post_ids = corpus["post_ids"]
    corpus_repr = corpus["candidate_representations"]
    corpus_author_ids = corpus["author_ids"]
    corpus_topics = corpus.get("topics", np.array([""] * len(corpus_post_ids)))
    log.info("  %d posts, repr shape %s", len(corpus_post_ids), corpus_repr.shape)

    thunder_indices = np.array([], dtype=np.int64)
    if args.thunder_input:
        log.info("Loading Thunder input from %s", args.thunder_input)
        with open(args.thunder_input, encoding="utf-8") as input_file:
            thunder_input = json.load(input_file)
        thunder_indices = map_thunder_posts_to_corpus_indices(
            thunder_input, corpus_post_ids
        )
        log.info("  Validated %d Thunder candidates", len(thunder_indices))

    log.info("Loading user sequence from %s", seq_file)
    seq = load_user_sequence(seq_file, num_actions)

    user_id = seq["user_id"]
    history = seq["history"]
    log.info("  User %d, %d history items", user_id, len(history))

    hash_user, hash_item, hash_author = build_hash_functions(ret_cfg)
    rank_hash_user, rank_hash_item, rank_hash_author = build_hash_functions(rank_cfg)

    history_post_ids = np.zeros(hist_len, dtype=np.uint64)
    history_author_ids = np.zeros(hist_len, dtype=np.uint64)
    history_actions = np.zeros((hist_len, num_actions), dtype=np.float32)

    for i, item in enumerate(history[:hist_len]):
        history_post_ids[i] = item["post_id"]
        history_author_ids[i] = item["author_id"]
        for act_idx_str, act_val in item.get("actions", {}).items():
            idx = int(act_idx_str)
            if idx < num_actions:
                history_actions[i, idx] = float(act_val)

    user_hashes = hash_user(np.array([user_id], dtype=np.uint64))
    hist_post_h = hash_item(history_post_ids).reshape(1, hist_len, -1)
    hist_author_h = hash_author(history_author_ids).reshape(1, hist_len, -1)

    log.info("Running retrieval...")
    ret_model_config = build_model_config(ret_cfg, PhoenixRetrievalModelConfig)

    N_neg = 64

    def ret_forward(batch, embeddings, gn_post, gn_auth):
        model = ret_model_config.make()
        user_repr, _ = model.build_user_representation(batch, embeddings)
        combined_post = jnp.concatenate([embeddings.candidate_post_embeddings, gn_post], axis=1)
        combined_auth = jnp.concatenate([embeddings.candidate_author_embeddings, gn_auth], axis=1)
        combined_emb = RecsysEmbeddings(
            user_embeddings=embeddings.user_embeddings,
            history_post_embeddings=embeddings.history_post_embeddings,
            candidate_post_embeddings=combined_post,
            history_author_embeddings=embeddings.history_author_embeddings,
            candidate_author_embeddings=combined_auth,
        )
        gn_ph = jnp.ones((1, N_neg, 2), dtype=jnp.int32)
        gn_ah = jnp.ones((1, N_neg, 2), dtype=jnp.int32)
        comb_ph = jnp.concatenate([batch.candidate_post_hashes, gn_ph], axis=1)
        comb_ah = jnp.concatenate([batch.candidate_author_hashes, gn_ah], axis=1)
        comb_ps = jnp.concatenate(
            [batch.candidate_product_surface, jnp.zeros((1, N_neg), dtype=jnp.int32)], axis=1
        )
        comb_batch = batch._replace(
            candidate_post_hashes=comb_ph,
            candidate_author_hashes=comb_ah,
            candidate_product_surface=comb_ps,
        )
        model.build_candidate_representation(comb_batch, combined_emb)
        _ = hk.get_parameter("log_temperature", [], init=hk.initializers.Constant(0.0))
        return user_repr

    ret_fn = hk.without_apply_rng(hk.transform(ret_forward))

    C = cand_len
    batch = RecsysBatch(
        user_hashes=jnp.asarray(user_hashes),
        history_post_hashes=jnp.asarray(hist_post_h),
        history_author_hashes=jnp.asarray(hist_author_h),
        history_actions=jnp.asarray(history_actions.reshape(1, hist_len, num_actions)),
        history_product_surface=jnp.zeros((1, hist_len), dtype=jnp.int32),
        candidate_post_hashes=jnp.zeros((1, C, 2), dtype=jnp.int32),
        candidate_author_hashes=jnp.zeros((1, C, 2), dtype=jnp.int32),
        candidate_product_surface=jnp.zeros((1, C), dtype=jnp.int32),
    )
    emb_batch = RecsysEmbeddings(
        user_embeddings=jnp.asarray(ret_emb[user_hashes]),
        history_post_embeddings=jnp.asarray(ret_emb[hist_post_h]),
        candidate_post_embeddings=jnp.zeros((1, C, 2, emb_size)),
        history_author_embeddings=jnp.asarray(ret_emb[hist_author_h]),
        candidate_author_embeddings=jnp.zeros((1, C, 2, emb_size)),
    )
    dummy_gn = jnp.zeros((1, N_neg, 2, emb_size))
    user_repr = ret_fn.apply(ret_params, batch, emb_batch, dummy_gn, dummy_gn)
    log.info("  User repr norm=%.4f", float(jnp.linalg.norm(user_repr)))

    retrieval_count = min(args.top_k_retrieval, len(corpus_post_ids))
    scores = corpus_repr @ np.asarray(user_repr[0])
    top_idx = np.argpartition(scores, -retrieval_count)[-retrieval_count:]
    top_idx = top_idx[np.argsort(-scores[top_idx])]
    retrieval_scores = scores[top_idx]
    log.info(
        "  Retrieved %d (score range: %.4f - %.4f)",
        retrieval_count,
        retrieval_scores[-1],
        retrieval_scores[0],
    )

    candidate_indices = union_candidate_indices(top_idx, thunder_indices)

    candidate_sources = build_candidate_sources(
        candidate_indices, top_idx, thunder_indices
    )
    candidate_count = len(candidate_indices)
    thunder_additions = candidate_count - retrieval_count
    ret_post_ids = corpus_post_ids[candidate_indices]
    ret_author_ids = corpus_author_ids[candidate_indices]
    ret_scores = scores[candidate_indices]
    ret_topics = [str(corpus_topics[i]) for i in candidate_indices]
    log.info("  Added %d unique Thunder candidates", thunder_additions)

    log.info("Ranking %d candidates...", candidate_count)
    rank_model_config = build_model_config(rank_cfg, PhoenixModelConfig)

    def rank_forward(b, e):
        return rank_model_config.make()(b, e)

    rank_fn = hk.without_apply_rng(hk.transform(rank_forward))

    rank_user_h = rank_hash_user(np.array([user_id], dtype=np.uint64))
    rank_hist_post_h = rank_hash_item(history_post_ids).reshape(1, hist_len, -1)
    rank_hist_author_h = rank_hash_author(history_author_ids).reshape(1, hist_len, -1)

    all_probs = []
    for i in range(0, candidate_count, cand_len):
        j = min(i + cand_len, candidate_count)
        cs = j - i
        cph = rank_hash_item(ret_post_ids[i:j]).reshape(1, cs, -1)
        cah = rank_hash_author(ret_author_ids[i:j]).reshape(1, cs, -1)
        if cs < cand_len:
            cph = np.pad(cph, ((0, 0), (0, cand_len - cs), (0, 0)))
            cah = np.pad(cah, ((0, 0), (0, cand_len - cs), (0, 0)))
        rb = RecsysBatch(
            user_hashes=jnp.asarray(rank_user_h),
            history_post_hashes=jnp.asarray(rank_hist_post_h),
            history_author_hashes=jnp.asarray(rank_hist_author_h),
            history_actions=jnp.asarray(history_actions.reshape(1, hist_len, num_actions)),
            history_product_surface=jnp.zeros((1, hist_len), dtype=jnp.int32),
            candidate_post_hashes=jnp.asarray(cph),
            candidate_author_hashes=jnp.asarray(cah),
            candidate_product_surface=jnp.zeros((1, cand_len), dtype=jnp.int32),
        )
        re = RecsysEmbeddings(
            user_embeddings=jnp.asarray(rank_emb[rank_user_h]),
            history_post_embeddings=jnp.asarray(rank_emb[rank_hist_post_h]),
            candidate_post_embeddings=jnp.asarray(rank_emb[cph]),
            history_author_embeddings=jnp.asarray(rank_emb[rank_hist_author_h]),
            candidate_author_embeddings=jnp.asarray(rank_emb[cah]),
        )
        out = rank_fn.apply(rank_params, rb, re)
        probs = jax.nn.sigmoid(out.logits)
        all_probs.append(np.asarray(probs[0, :cs, :]))

    all_probs = np.concatenate(all_probs)
    weighted = (
        all_probs[:, IDX_FAV] * 1.0
        + all_probs[:, IDX_REPLY] * 0.5
        + all_probs[:, IDX_RT] * 0.3
        + all_probs[:, IDX_DWELL] * 0.2
    )
    ranked = np.argsort(-weighted)

    pipeline_result = build_pipeline_result(
        user_id=user_id,
        history_count=len(history),
        corpus_size=len(corpus_post_ids),
        embedding_dimensions=emb_size,
        ret_post_ids=ret_post_ids,
        ret_author_ids=ret_author_ids,
        ret_scores=ret_scores,
        ret_topics=ret_topics,
        probabilities=all_probs,
        weighted_scores=weighted,
        ranked_indices=ranked,
        candidate_sources=candidate_sources,
    )
    output_path = write_pipeline_result(args.output_file, pipeline_result)
    log.info("Wrote %d ranked candidates to %s", candidate_count, output_path)

    DISPLAY = min(args.top_k_display, candidate_count)
    print("\n" + "=" * 120)
    print(f"PIPELINE RESULTS — User {user_id}")
    print(f"History: {len(history)} items | Corpus: {len(corpus_post_ids)} posts")
    print(
        f"Phoenix retrieval: {retrieval_count} | "
        f"Unique Thunder additions: {thunder_additions} | "
        f"Ranked: {candidate_count}"
    )
    print("=" * 120)
    print(
        f"{'Rank':<5} {'Score':<8} {'Ret':<7} {'Fav':<7} {'Reply':<7} "
        f"{'RT':<7} {'Dwell':<7} {'VQV':<7} {'Topics':<30} Post URL"
    )
    print("-" * 120)

    for candidate in pipeline_result["ranked_candidates"][:DISPLAY]:
        probabilities = candidate["engagement_probabilities"]
        topic_text = ",".join(candidate["topics"])
        print(
            f"{candidate['rank']:<5} {candidate['weighted_score']:<8.4f} "
            f"{candidate['retrieval_score']:<7.4f} {probabilities['favorite']:<7.4f} "
            f"{probabilities['reply']:<7.4f} {probabilities['repost']:<7.4f} "
            f"{probabilities['dwell']:<7.4f} {probabilities['video_quality_view']:<7.4f} "
            f"{topic_text[:28]:<30} {candidate['post_url']}"
        )

    print(
        f"\nWeighted score range: "
        f"[{float(weighted[ranked[-1]]):.4f}, {float(weighted[ranked[0]]):.4f}]"
    )
    print("=" * 120)


if __name__ == "__main__":
    main()
