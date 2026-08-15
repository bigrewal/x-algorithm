use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use xai_candidate_pipeline::candidate_pipeline::{CandidatePipeline, PipelineQuery};
use xai_candidate_pipeline::filter::{Filter, FilterResult};
use xai_candidate_pipeline::hydrator::Hydrator;
use xai_candidate_pipeline::query_hydrator::QueryHydrator;
use xai_candidate_pipeline::scorer::Scorer;
use xai_candidate_pipeline::selector::Selector;
use xai_candidate_pipeline::side_effect::SideEffect;
use xai_candidate_pipeline::source::Source;

use super::models::PhoenixCandidate;

#[derive(Clone, Debug)]
pub(super) struct LocalQuery {
    pub(super) user_id: u64,
}

impl LocalQuery {
    pub(super) fn new(user_id: u64) -> Self {
        Self { user_id }
    }
}

impl PipelineQuery for LocalQuery {}

struct PhoenixSource {
    candidates: Vec<PhoenixCandidate>,
}

struct MinimumScoreFilter {
    threshold: f64,
}

impl MinimumScoreFilter {
    fn new(threshold: f64) -> Self {
        Self { threshold }
    }
}

impl Filter<LocalQuery, PhoenixCandidate> for MinimumScoreFilter {
    fn filter(
        &self,
        _query: &LocalQuery,
        candidates: Vec<PhoenixCandidate>,
    ) -> FilterResult<PhoenixCandidate> {
        let (kept, removed) = candidates
            .into_iter()
            .partition(|candidate| candidate.weighted_score >= self.threshold);
        FilterResult { kept, removed }
    }
}

struct AuthorDiversityScorer {
    decay_factor: f64,
    floor: f64,
}

impl AuthorDiversityScorer {
    fn new(decay_factor: f64, floor: f64) -> Self {
        Self {
            decay_factor,
            floor,
        }
    }

    fn multiplier(&self, position: usize) -> f64 {
        (1.0 - self.floor) * self.decay_factor.powf(position as f64) + self.floor
    }
}

#[async_trait]
impl Scorer<LocalQuery, PhoenixCandidate> for AuthorDiversityScorer {
    async fn score(
        &self,
        _query: &LocalQuery,
        candidates: &[PhoenixCandidate],
    ) -> Vec<Result<PhoenixCandidate, String>> {
        let mut author_counts: HashMap<u64, usize> = HashMap::new();
        let mut scored: Vec<_> = candidates.iter().cloned().map(Ok).collect();
        let mut ordered: Vec<_> = candidates.iter().enumerate().collect();
        ordered.sort_by(|(_, left), (_, right)| {
            right
                .weighted_score
                .partial_cmp(&left.weighted_score)
                .unwrap_or(Ordering::Equal)
        });

        for (original_index, candidate) in ordered {
            let author_position = author_counts.entry(candidate.author_id).or_default();
            let multiplier = self.multiplier(*author_position);
            *author_position += 1;

            let mut updated = candidate.clone();
            updated.score = Some(candidate.weighted_score * multiplier);
            scored[original_index] = Ok(updated);
        }

        scored
    }

    fn update(&self, candidate: &mut PhoenixCandidate, scored: PhoenixCandidate) {
        candidate.score = scored.score;
    }
}

impl PhoenixSource {
    fn new(candidates: Vec<PhoenixCandidate>) -> Self {
        Self { candidates }
    }
}

#[async_trait]
impl Source<LocalQuery, PhoenixCandidate> for PhoenixSource {
    async fn source(&self, _query: &LocalQuery) -> Result<Vec<PhoenixCandidate>, String> {
        Ok(self.candidates.clone())
    }
}

struct TopKSelector {
    size: usize,
}

impl TopKSelector {
    fn new(size: usize) -> Self {
        Self { size }
    }
}

impl Selector<LocalQuery, PhoenixCandidate> for TopKSelector {
    fn score(&self, candidate: &PhoenixCandidate) -> f64 {
        candidate.final_score()
    }

    fn size(&self) -> Option<usize> {
        Some(self.size)
    }
}

pub(super) struct LocalPipeline {
    sources: Vec<Box<dyn Source<LocalQuery, PhoenixCandidate>>>,
    filters: Vec<Box<dyn Filter<LocalQuery, PhoenixCandidate>>>,
    scorers: Vec<Box<dyn Scorer<LocalQuery, PhoenixCandidate>>>,
    selector: TopKSelector,
    result_size: usize,
}

impl LocalPipeline {
    pub(super) fn new(
        candidates: Vec<PhoenixCandidate>,
        result_size: usize,
        minimum_score: f64,
        author_diversity_decay: f64,
        author_diversity_floor: f64,
    ) -> Self {
        Self {
            sources: vec![Box::new(PhoenixSource::new(candidates))],
            filters: vec![Box::new(MinimumScoreFilter::new(minimum_score))],
            scorers: vec![Box::new(AuthorDiversityScorer::new(
                author_diversity_decay,
                author_diversity_floor,
            ))],
            selector: TopKSelector::new(result_size),
            result_size,
        }
    }
}

#[async_trait]
impl CandidatePipeline<LocalQuery, PhoenixCandidate> for LocalPipeline {
    fn query_hydrators(&self) -> &[Box<dyn QueryHydrator<LocalQuery>>] {
        &[]
    }

    fn sources(&self) -> &[Box<dyn Source<LocalQuery, PhoenixCandidate>>] {
        &self.sources
    }

    fn hydrators(&self) -> &[Box<dyn Hydrator<LocalQuery, PhoenixCandidate>>] {
        &[]
    }

    fn filters(&self) -> &[Box<dyn Filter<LocalQuery, PhoenixCandidate>>] {
        &self.filters
    }

    fn scorers(&self) -> &[Box<dyn Scorer<LocalQuery, PhoenixCandidate>>] {
        &self.scorers
    }

    fn selector(&self) -> &dyn Selector<LocalQuery, PhoenixCandidate> {
        &self.selector
    }

    fn post_selection_hydrators(&self) -> &[Box<dyn Hydrator<LocalQuery, PhoenixCandidate>>] {
        &[]
    }

    fn post_selection_filters(&self) -> &[Box<dyn Filter<LocalQuery, PhoenixCandidate>>] {
        &[]
    }

    fn side_effects(&self) -> Arc<Vec<Box<dyn SideEffect<LocalQuery, PhoenixCandidate>>>> {
        Arc::new(Vec::new())
    }

    fn result_size(&self) -> usize {
        self.result_size
    }
}

#[cfg(test)]
mod tests {
    use xai_candidate_pipeline::candidate_pipeline::CandidatePipeline;

    use super::{LocalPipeline, LocalQuery};
    use crate::local::models::PhoenixPipelineResult;

    const TWO_CANDIDATES: &str = r#"
    {
      "generated_at": "2026-07-26T12:00:00+00:00",
      "user_id": 12345,
      "history_items": 1,
      "corpus_size": 100,
      "embedding_dimensions": 128,
      "retrieved_count": 2,
      "score_weights": {
        "favorite": 1.0,
        "reply": 0.5,
        "repost": 0.3,
        "dwell": 0.2
      },
      "ranked_candidates": [
        {
          "rank": 1,
          "retrieval_rank": 2,
          "post_id": 1001,
          "author_id": 2001,
          "topics": ["Sports"],
          "sources": ["phoenix_retrieval"],
          "post_url": "https://x.com/a/status/1001",
          "weighted_score": 0.8,
          "retrieval_score": 0.7,
          "engagement_probabilities": {
            "favorite": 0.5,
            "reply": 0.1,
            "quote": 0.1,
            "repost": 0.1,
            "dwell": 0.5,
            "video_quality_view": 0.1
          }
        },
        {
          "rank": 2,
          "retrieval_rank": 1,
          "post_id": 1002,
          "author_id": 2002,
          "topics": ["Sports"],
          "sources": ["phoenix_retrieval"],
          "post_url": "https://x.com/a/status/1002",
          "weighted_score": 0.4,
          "retrieval_score": 0.9,
          "engagement_probabilities": {
            "favorite": 0.2,
            "reply": 0.1,
            "quote": 0.1,
            "repost": 0.1,
            "dwell": 0.5,
            "video_quality_view": 0.1
          }
        }
      ]
    }
    "#;

    #[tokio::test]
    async fn selects_top_k_by_weighted_score() {
        let mut phoenix_result: PhoenixPipelineResult =
            serde_json::from_str(TWO_CANDIDATES).unwrap();
        phoenix_result.validate().unwrap();
        phoenix_result.ranked_candidates.reverse();

        let pipeline = LocalPipeline::new(phoenix_result.ranked_candidates, 1, 0.0, 0.5, 0.2);
        let result = pipeline.execute(LocalQuery::new(12345)).await;

        assert_eq!(result.retrieved_candidates.len(), 2);
        assert_eq!(result.selected_candidates.len(), 1);
        assert_eq!(result.selected_candidates[0].post_id, 1001);
        assert_eq!(result.query.user_id, 12345);
    }

    #[tokio::test]
    async fn filters_candidates_below_the_minimum_score() {
        let phoenix_result: PhoenixPipelineResult = serde_json::from_str(TWO_CANDIDATES).unwrap();
        phoenix_result.validate().unwrap();

        let pipeline = LocalPipeline::new(phoenix_result.ranked_candidates, 10, 0.5, 0.5, 0.2);
        let result = pipeline.execute(LocalQuery::new(12345)).await;

        assert_eq!(result.filtered_candidates.len(), 1);
        assert_eq!(result.filtered_candidates[0].post_id, 1002);
        assert_eq!(result.selected_candidates.len(), 1);
    }

    #[tokio::test]
    async fn attenuates_repeated_authors_before_selection() {
        let phoenix_result: PhoenixPipelineResult = serde_json::from_str(TWO_CANDIDATES).unwrap();
        phoenix_result.validate().unwrap();
        let mut candidates = phoenix_result.ranked_candidates;

        candidates[1].author_id = candidates[0].author_id;
        candidates[1].weighted_score = 0.7;
        let mut other_author = candidates[1].clone();
        other_author.post_id = 1003;
        other_author.author_id = 3003;
        other_author.weighted_score = 0.5;
        candidates.push(other_author);

        let pipeline = LocalPipeline::new(candidates, 3, 0.0, 0.5, 0.2);
        let result = pipeline.execute(LocalQuery::new(12345)).await;
        let selected_ids: Vec<_> = result
            .selected_candidates
            .iter()
            .map(|candidate| candidate.post_id)
            .collect();

        assert_eq!(selected_ids, vec![1001, 1003, 1002]);
        assert_eq!(result.selected_candidates[0].final_score(), 0.8);
        assert_eq!(result.selected_candidates[1].final_score(), 0.5);
        assert!((result.selected_candidates[2].final_score() - 0.42).abs() < f64::EPSILON);
    }
}
