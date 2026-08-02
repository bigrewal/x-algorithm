import json
import warnings

import numpy as np
import pytest

from run_pipeline import (
    _hash_ids,
    build_pipeline_result,
    load_user_sequence,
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
    )

    assert result["retrieved_count"] == 2
    assert [candidate["post_id"] for candidate in result["ranked_candidates"]] == [
        1002,
        1001,
    ]
    assert result["ranked_candidates"][0]["retrieval_rank"] == 2
    assert result["ranked_candidates"][1]["topics"] == ["Sports", "NBA"]

    output_path = write_pipeline_result(tmp_path / "nested" / "results.json", result)
    persisted = json.loads(output_path.read_text())
    assert persisted == result
