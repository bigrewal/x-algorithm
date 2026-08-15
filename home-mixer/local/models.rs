use std::collections::HashSet;

use anyhow::ensure;
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct PhoenixPipelineResult {
    pub(super) generated_at: String,
    pub(super) user_id: u64,
    pub(super) history_items: usize,
    pub(super) corpus_size: usize,
    pub(super) embedding_dimensions: usize,
    pub(super) retrieved_count: usize,
    pub(super) score_weights: ScoreWeights,
    pub(super) ranked_candidates: Vec<PhoenixCandidate>,
}

impl PhoenixPipelineResult {
    pub(super) fn validate(&self) -> anyhow::Result<()> {
        ensure!(
            !self.generated_at.trim().is_empty(),
            "generated_at is empty"
        );
        ensure!(self.user_id > 0, "user_id must be greater than zero");
        ensure!(
            self.embedding_dimensions > 0,
            "embedding_dimensions must be greater than zero"
        );
        ensure!(
            self.retrieved_count == self.ranked_candidates.len(),
            "retrieved_count {} does not match ranked_candidates length {}",
            self.retrieved_count,
            self.ranked_candidates.len()
        );
        ensure!(
            self.corpus_size >= self.retrieved_count,
            "corpus_size cannot be smaller than retrieved_count"
        );
        self.score_weights.validate()?;

        let mut post_ids = HashSet::with_capacity(self.ranked_candidates.len());
        for (index, candidate) in self.ranked_candidates.iter().enumerate() {
            candidate.validate(index + 1, self.retrieved_count)?;
            ensure!(
                post_ids.insert(candidate.post_id),
                "duplicate candidate post_id {}",
                candidate.post_id
            );
        }

        Ok(())
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ScoreWeights {
    favorite: f64,
    reply: f64,
    repost: f64,
    dwell: f64,
}

impl ScoreWeights {
    fn validate(&self) -> anyhow::Result<()> {
        for (name, weight) in [
            ("favorite", self.favorite),
            ("reply", self.reply),
            ("repost", self.repost),
            ("dwell", self.dwell),
        ] {
            ensure!(
                weight.is_finite() && weight >= 0.0,
                "score weight {name} must be finite and non-negative"
            );
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct PhoenixCandidate {
    rank: usize,
    retrieval_rank: usize,
    pub(super) post_id: u64,
    pub(super) author_id: u64,
    topics: Vec<String>,
    sources: Vec<String>,
    post_url: String,
    pub(super) weighted_score: f64,
    #[serde(skip)]
    pub(super) score: Option<f64>,
    retrieval_score: f64,
    engagement_probabilities: EngagementProbabilities,
}

impl PhoenixCandidate {
    pub(super) fn final_score(&self) -> f64 {
        self.score.unwrap_or(self.weighted_score)
    }

    fn validate(&self, expected_rank: usize, retrieved_count: usize) -> anyhow::Result<()> {
        ensure!(
            self.rank == expected_rank,
            "candidate post {} has rank {}, expected {}",
            self.post_id,
            self.rank,
            expected_rank
        );
        ensure!(
            (1..=retrieved_count).contains(&self.retrieval_rank),
            "candidate post {} has invalid retrieval_rank {}",
            self.post_id,
            self.retrieval_rank
        );
        ensure!(
            self.post_id > 0,
            "candidate post_id must be greater than zero"
        );
        ensure!(
            self.author_id > 0,
            "candidate author_id must be greater than zero"
        );
        ensure!(
            self.topics.iter().all(|topic| !topic.trim().is_empty()),
            "candidate post {} contains an empty topic",
            self.post_id
        );
        ensure!(
            !self.sources.is_empty(),
            "candidate post {} has no sources",
            self.post_id
        );

        ensure!(
            self.sources
                .iter()
                .all(|source| matches!(source.as_str(), "phoenix_retrieval" | "thunder")),
            "candidate post {} contains an unsupported source",
            self.post_id
        );
        ensure!(
            !self.post_url.trim().is_empty(),
            "candidate post {} has an empty post_url",
            self.post_id
        );
        ensure!(
            self.weighted_score.is_finite(),
            "candidate post {} has a non-finite weighted_score",
            self.post_id
        );
        ensure!(
            self.retrieval_score.is_finite(),
            "candidate post {} has a non-finite retrieval_score",
            self.post_id
        );
        self.engagement_probabilities.validate(self.post_id)
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct EngagementProbabilities {
    favorite: f64,
    reply: f64,
    quote: f64,
    repost: f64,
    dwell: f64,
    video_quality_view: f64,
}

#[derive(Debug, Serialize)]
pub(super) struct LocalFeed {
    user_id: u64,
    retrieved_count: usize,
    filtered_count: usize,
    selected_count: usize,
    candidates: Vec<LocalFeedCandidate>,
}

impl LocalFeed {
    pub(super) fn new(
        user_id: u64,
        retrieved_count: usize,
        filtered_count: usize,
        candidates: &[PhoenixCandidate],
    ) -> Self {
        let candidates: Vec<LocalFeedCandidate> = candidates
            .iter()
            .enumerate()
            .map(|(index, candidate)| LocalFeedCandidate {
                rank: index + 1,
                phoenix_rank: candidate.rank,
                retrieval_rank: candidate.retrieval_rank,
                post_id: candidate.post_id,
                author_id: candidate.author_id,
                topics: candidate.topics.clone(),
                sources: candidate.sources.clone(),
                post_url: candidate.post_url.clone(),
                final_score: candidate.final_score(),
                phoenix_weighted_score: candidate.weighted_score,
                retrieval_score: candidate.retrieval_score,
                engagement_probabilities: candidate.engagement_probabilities.clone(),
            })
            .collect();

        Self {
            user_id,
            retrieved_count,
            filtered_count,
            selected_count: candidates.len(),
            candidates,
        }
    }
}

#[derive(Debug, Serialize)]
struct LocalFeedCandidate {
    rank: usize,
    phoenix_rank: usize,
    retrieval_rank: usize,
    post_id: u64,
    author_id: u64,
    topics: Vec<String>,
    sources: Vec<String>,
    post_url: String,
    final_score: f64,
    phoenix_weighted_score: f64,
    retrieval_score: f64,
    engagement_probabilities: EngagementProbabilities,
}

impl EngagementProbabilities {
    fn validate(&self, post_id: u64) -> anyhow::Result<()> {
        for (name, probability) in [
            ("favorite", self.favorite),
            ("reply", self.reply),
            ("quote", self.quote),
            ("repost", self.repost),
            ("dwell", self.dwell),
            ("video_quality_view", self.video_quality_view),
        ] {
            ensure!(
                probability.is_finite() && (0.0..=1.0).contains(&probability),
                "candidate post {post_id} probability {name} must be between 0 and 1"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{LocalFeed, PhoenixPipelineResult};

    const VALID_RESULT: &str = r#"
    {
      "generated_at": "2026-07-25T12:00:00+00:00",
      "user_id": 12345,
      "history_items": 3,
      "corpus_size": 84564,
      "embedding_dimensions": 128,
      "retrieved_count": 1,
      "score_weights": {
        "favorite": 1.0,
        "reply": 0.5,
        "repost": 0.3,
        "dwell": 0.2
      },
      "ranked_candidates": [
        {
          "rank": 1,
          "retrieval_rank": 1,
          "post_id": 1001,
          "author_id": 2001,
          "topics": ["Sports", "NBA"],
          "sources": ["phoenix_retrieval"],
          "post_url": "https://x.com/a/status/1001",
          "weighted_score": 0.42,
          "retrieval_score": 0.91,
          "engagement_probabilities": {
            "favorite": 0.3,
            "reply": 0.01,
            "quote": 0.02,
            "repost": 0.04,
            "dwell": 0.5,
            "video_quality_view": 0.1
          }
        }
      ]
    }
    "#;

    #[test]
    fn deserializes_and_validates_a_phoenix_result() {
        let result: PhoenixPipelineResult = serde_json::from_str(VALID_RESULT).unwrap();

        result.validate().unwrap();
        assert_eq!(result.ranked_candidates.len(), 1);
        assert_eq!(result.ranked_candidates[0].post_id, 1001);
    }

    #[test]
    fn rejects_a_mismatched_candidate_count() {
        let invalid = VALID_RESULT.replace("\"retrieved_count\": 1", "\"retrieved_count\": 2");
        let result: PhoenixPipelineResult = serde_json::from_str(&invalid).unwrap();

        let error = result.validate().unwrap_err();
        assert!(error.to_string().contains("does not match"));
    }

    #[test]
    fn rejects_unknown_fields() {
        let invalid = VALID_RESULT.replace(
            "\"history_items\": 3,",
            "\"history_items\": 3, \"unexpected\": true,",
        );

        let error = serde_json::from_str::<PhoenixPipelineResult>(&invalid).unwrap_err();
        assert!(error.to_string().contains("unknown field"));
    }

    #[test]
    fn serializes_home_mixer_rank_and_final_score() {
        let mut result: PhoenixPipelineResult = serde_json::from_str(VALID_RESULT).unwrap();
        result.ranked_candidates[0].score = Some(0.21);
        let feed = LocalFeed::new(12345, 1, 0, &result.ranked_candidates);

        let json = serde_json::to_value(feed).unwrap();

        assert_eq!(json["user_id"], 12345);
        assert_eq!(json["selected_count"], 1);
        assert_eq!(json["candidates"][0]["rank"], 1);
        assert_eq!(json["candidates"][0]["phoenix_rank"], 1);
        assert_eq!(json["candidates"][0]["final_score"], 0.21);
        assert_eq!(json["candidates"][0]["phoenix_weighted_score"], 0.42);
        assert_eq!(
            json["candidates"][0]["sources"],
            serde_json::json!(["phoenix_retrieval"])
        );
    }
}
