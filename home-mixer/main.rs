use std::path::PathBuf;

use clap::Parser;
use home_mixer::local::{LocalConfig, run};

#[derive(Debug, Parser)]
#[command(about = "Run Home Mixer locally")]
struct Args {
    /// Phoenix ranked-result JSON to use as the candidate source.
    #[arg(long)]
    input: PathBuf,

    /// JSON file that will receive the selected local feed.
    #[arg(long, default_value = "home-mixer/results/feed.json")]
    output: PathBuf,

    /// Maximum number of candidates to include in the feed.
    #[arg(long, default_value_t = 20)]
    result_size: usize,

    /// Drop candidates whose Phoenix weighted score is below this value.
    #[arg(long, default_value_t = 0.0)]
    minimum_score: f64,

    /// Exponential penalty applied to repeated authors.
    #[arg(long, default_value_t = 0.5)]
    author_diversity_decay: f64,

    /// Lower bound for the repeated-author score multiplier.
    #[arg(long, default_value_t = 0.2)]
    author_diversity_floor: f64,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    let config = LocalConfig {
        input: args.input,
        output: args.output,
        result_size: args.result_size,
        minimum_score: args.minimum_score,
        author_diversity_decay: args.author_diversity_decay,
        author_diversity_floor: args.author_diversity_floor,
    };

    run(config).await
}
