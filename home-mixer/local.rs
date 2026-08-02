mod models;
mod pipeline;

use std::path::{Path, PathBuf};

use anyhow::{Context, ensure};
use models::{LocalFeed, PhoenixPipelineResult};
use pipeline::{LocalPipeline, LocalQuery};
use xai_candidate_pipeline::candidate_pipeline::CandidatePipeline;

async fn write_feed_to_json(feed: &LocalFeed, path: impl AsRef<Path>) -> anyhow::Result<()> {
    let path = path.as_ref();

    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        tokio::fs::create_dir_all(parent)
            .await
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }

    let mut json = serde_json::to_vec_pretty(feed).context("failed to serialize local feed")?;
    json.push(b'\n');
    tokio::fs::write(path, json)
        .await
        .with_context(|| format!("failed to write JSON to {}", path.display()))?;

    Ok(())
}

#[derive(Debug)]
pub struct LocalConfig {
    pub input: PathBuf,
    pub output: PathBuf,
    pub result_size: usize,
    pub minimum_score: f64,
    pub author_diversity_decay: f64,
    pub author_diversity_floor: f64,
}

pub async fn run(config: LocalConfig) -> anyhow::Result<()> {
    ensure!(
        config.input.is_file(),
        "Phoenix result file doesn't exist: {}",
        config.input.display()
    );
    ensure!(
        config.result_size > 0,
        "result size must be greater than zero"
    );
    ensure!(
        config.minimum_score.is_finite(),
        "minimum score must be finite"
    );
    ensure!(
        (0.0..=1.0).contains(&config.author_diversity_decay),
        "author diversity decay must be between 0 and 1"
    );
    ensure!(
        (0.0..=1.0).contains(&config.author_diversity_floor),
        "author diversity floor must be between 0 and 1"
    );

    let input = config
        .input
        .canonicalize()
        .with_context(|| format!("failed to resolve {}", config.input.display()))?;
    let contents = tokio::fs::read_to_string(&input)
        .await
        .with_context(|| format!("failed to read {}", input.display()))?;
    let phoenix_result: PhoenixPipelineResult = serde_json::from_str(&contents)
        .with_context(|| format!("failed to parse Phoenix result JSON at {}", input.display()))?;
    phoenix_result.validate()?;

    println!("Local Home mixer config is valid!");
    println!("  input: {}", input.display());
    println!("  output: {}", config.output.display());
    println!("  result size: {}", config.result_size);
    println!("  minimum score: {}", config.minimum_score);
    println!(
        "  author diversity: decay={}, floor={}",
        config.author_diversity_decay, config.author_diversity_floor
    );
    println!(
        "Loaded {} ranked candidates for user {} from a corpus of {} posts",
        phoenix_result.ranked_candidates.len(),
        phoenix_result.user_id,
        phoenix_result.corpus_size
    );
    println!(
        "  history items: {}; embedding dimensions: {}",
        phoenix_result.history_items, phoenix_result.embedding_dimensions
    );
    if let Some(candidate) = phoenix_result.ranked_candidates.first() {
        println!(
            "  top candidate: post {} with weighted score {:.4}",
            candidate.post_id, candidate.weighted_score
        );
    }

    let query = LocalQuery::new(phoenix_result.user_id);
    let pipeline = LocalPipeline::new(
        phoenix_result.ranked_candidates,
        config.result_size,
        config.minimum_score,
        config.author_diversity_decay,
        config.author_diversity_floor,
    );
    let result = pipeline.execute(query).await;

    println!(
        "Home Mixer selected {} of {} candidates for user {} ({} filtered)",
        result.selected_candidates.len(),
        result.retrieved_candidates.len(),
        result.query.user_id,
        result.filtered_candidates.len()
    );

    if let Some(candidate) = result.selected_candidates.first() {
        println!(
            "  selected top candidate: post {} with final score {:.4}",
            candidate.post_id,
            candidate.final_score()
        );
    }

    let feed = LocalFeed::new(
        result.query.user_id,
        result.retrieved_candidates.len(),
        result.filtered_candidates.len(),
        &result.selected_candidates,
    );
    write_feed_to_json(&feed, &config.output).await?;
    println!("Wrote local feed to {}", config.output.display());

    Ok(())
}
