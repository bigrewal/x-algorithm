import json
import warnings

import numpy as np
import pytest

from run_pipeline import (
    _hash_ids,
    build_candidate_sources,
    build_pipeline_result,
    load_user_sequence,
    map_thunder_posts_to_corpus_indices,
    union_candidate_indices,
    write_pipeline_result,
)


def test_hash_ids_suppresses_intentional_overflow_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        hashes = _hash_ids(
            ids=[2_055_082_803_453_378_718],
            scales=[2_161_410_491, 1_754_358_832],
            biases=[1_935_840_681, 167_407_236],
            modulus=2_361_375_383,
            num_buckets=1_000_000,
        )

    assert hashes.shape == (1, 2)
    assert np.all((hashes >= 1) & (hashes < 1_000_000))
    assert not any("overflow" in str(warning.message).lower() for warning in caught)


def test_load_user_sequence_validates_and_normalizes_actions(tmp_path):
    sequence_file = tmp_path / "sequence.json"
    sequence_file.write_text(
        json.dumps(
            {
                "user_id": 12345,
                "history": [
                    {
                        "post_id": 101,
                        "author_id": 202,
                        "actions": {"1": 1, "11": 0.5},
                        "label": "example",
                    }
                ],
            }
        )
    )

    sequence = load_user_sequence(sequence_file, num_actions=19)

    assert sequence["user_id"] == 12345
    assert sequence["history"][0]["actions"] == {"1": 1.0, "11": 0.5}
    assert sequence["history"][0]["label"] == "example"


def test_load_user_sequence_rejects_unsupported_action(tmp_path):
    sequence_file = tmp_path / "sequence.json"
    sequence_file.write_text(
        json.dumps(
            {
                "user_id": 12345,
                "history": [
                    {"post_id": 101, "author_id": 202, "actions": {"19": 1.0}}
                ],
            }
        )
    )

    with pytest.raises(ValueError, match="supported range 0-18"):
        load_user_sequence(sequence_file, num_actions=19)


def test_maps_thunder_post_ids_to_corpus_indices():
    corpus_post_ids = np.array([30, 10, 20], dtype=np.int64)
    thunder_posts = [{"post_id": 10}, {"post_id": 30}]

    indices = map_thunder_posts_to_corpus_indices(thunder_posts, corpus_post_ids)

    np.testing.assert_array_equal(indices, np.array([1, 0], dtype=np.int64))


def test_rejects_thunder_post_ids_missing_from_corpus():
    corpus_post_ids = np.array([10, 20], dtype=np.int64)
    thunder_posts = [{"post_id": 10}, {"post_id": 99}]

    with pytest.raises(ValueError, match=r"1 Thunder post IDs.*\[99\]"):
        map_thunder_posts_to_corpus_indices(thunder_posts, corpus_post_ids)


def test_empty_thunder_input_returns_empty_integer_indices():
    indices = map_thunder_posts_to_corpus_indices([], np.array([10, 20]))

    assert indices.dtype == np.int64
    assert indices.shape == (0,)


def test_unions_candidates_in_source_order_and_removes_duplicates():
    retrieval_indices = np.array([4, 2, 1], dtype=np.int64)
    thunder_indices = np.array([2, 3, 3], dtype=np.int64)

    combined = union_candidate_indices(retrieval_indices, thunder_indices)

    np.testing.assert_array_equal(combined, np.array([4, 2, 1, 3], dtype=np.int64))


def test_union_without_thunder_preserves_retrieval_indices():
    retrieval_indices = np.array([4, 2, 1], dtype=np.int64)

    combined = union_candidate_indices(
        retrieval_indices, np.array([], dtype=np.int64)
    )

    np.testing.assert_array_equal(combined, retrieval_indices)


def test_attributes_candidates_to_every_contributing_source():
    retrieval_indices = np.array([4, 2, 1], dtype=np.int64)
    thunder_indices = np.array([2, 3], dtype=np.int64)
    candidate_indices = union_candidate_indices(retrieval_indices, thunder_indices)

    sources = build_candidate_sources(
        candidate_indices, retrieval_indices, thunder_indices
    )

    assert sources == [
        ["phoenix_retrieval"],
        ["phoenix_retrieval", "thunder"],
        ["phoenix_retrieval"],
        ["thunder"],
    ]


def test_pipeline_result_contains_every_ranked_candidate_and_writes_json(tmp_path):
    probabilities = np.zeros((2, 19), dtype=np.float32)
    probabilities[0, [1, 4, 5, 6, 11, 13]] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    probabilities[1, [1, 4, 5, 6, 11, 13]] = [0.6, 0.5, 0.4, 0.3, 0.2, 0.1]

    result = build_pipeline_result(
        user_id=12345,
        history_count=3,
        corpus_size=84_564,
        embedding_dimensions=128,
        ret_post_ids=np.array([1001, 1002]),
        ret_author_ids=np.array([2001, 2002]),
        ret_scores=np.array([0.95, 0.90]),
        ret_topics=["Sports,NBA", "Sports,NHL"],
        probabilities=probabilities,
        weighted_scores=np.array([0.2, 0.4]),
        ranked_indices=np.array([1, 0]),
        candidate_sources=[["phoenix_retrieval"], ["thunder"]],
    )

    assert result["retrieved_count"] == 2
    assert [candidate["post_id"] for candidate in result["ranked_candidates"]] == [
        1002,
        1001,
    ]
    assert result["ranked_candidates"][0]["retrieval_rank"] == 2
    assert result["ranked_candidates"][0]["sources"] == ["thunder"]
    assert result["ranked_candidates"][1]["sources"] == ["phoenix_retrieval"]
    assert result["ranked_candidates"][1]["topics"] == ["Sports", "NBA"]

    output_path = write_pipeline_result(tmp_path / "nested" / "results.json", result)
    persisted = json.loads(output_path.read_text())
    assert persisted == result
