use clap::Parser;
use std::path::PathBuf;
use thunder::local::LocalRequest;
use thunder::posts::post_store::PostStore;
use tokio::fs::read_to_string;

#[derive(Parser, Debug)]
#[command(about = "Run Thunder locally")]
struct Args {
    #[arg(short, long)]
    input: PathBuf,

    #[arg(short, long)]
    output: PathBuf,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    // Print the input and output paths
    println!("Input path: {:?}", args.input);
    println!("Output path: {:?}", args.output);

    let input_path = args.input;
    let input_content = read_to_string(&input_path).await?;

    // Deserialize the input content into a LocalRequest
    let local_request: LocalRequest = serde_json::from_str(&input_content)?;

    let (request_user_id, following_user_ids, excluded_post_ids, posts) =
        local_request.into_parts();

    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_secs() as i64;

    let posts = posts
        .into_iter()
        .map(|post| post.into_light_post(now))
        .collect::<anyhow::Result<Vec<_>>>()?;

    let post_store = PostStore::default();
    post_store.insert_posts(posts);

    let excluded_post_ids = excluded_post_ids.into_iter().collect();

    let selected_posts = post_store.get_all_posts_by_users(
        &following_user_ids,
        &excluded_post_ids,
        std::time::Instant::now(),
        request_user_id,
    );

    if let Some(parent) = args.output.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }

    let mut json = serde_json::to_vec_pretty(&selected_posts)?;
    json.push(b'\n');

    tokio::fs::write(&args.output, json).await?;

    println!(
        "Thunder returned {} posts from {} followed users",
        selected_posts.len(),
        following_user_ids.len()
    );
    println!("Wrote {}", args.output.display());

    Ok(())
}
