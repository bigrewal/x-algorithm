use home_mixer::local::{LocalConfig, run};
use std::process::Command;

#[cfg(test)]
mod tests {

    use super::*;

    #[tokio::test]
    async fn home_mixer_with_result_size_three() {
        let temp_dir = tempfile::tempdir().unwrap();
        let output = temp_dir.path().join("local_feed.json");

        let config = LocalConfig {
            input: "tests/fixtures/phoenix_results.json".into(),
            output: output.clone(),
            result_size: 3,
            minimum_score: 0.2,
            author_diversity_decay: 0.5,
            author_diversity_floor: 0.2,
        };
        let result = run(config).await;

        assert!(result.is_ok(), "Home Mixer failed: {result:?}");

        let contents = std::fs::read_to_string(output).unwrap();
        let feed: serde_json::Value = serde_json::from_str(&contents).unwrap();

        assert_eq!(feed["retrieved_count"].as_u64(), Some(4));
        assert_eq!(feed["filtered_count"].as_u64(), Some(1));
        assert_eq!(feed["selected_count"].as_u64(), Some(3));
    }

    #[tokio::test]
    async fn home_mixer_cmd_line_test() {
        let temp_dir = tempfile::tempdir().unwrap();
        let output_path = temp_dir.path().join("local_feed.json");

        let command_output = Command::new(env!("CARGO_BIN_EXE_home-mixer"))
            .arg("--input")
            .arg("tests/fixtures/phoenix_results.json")
            .arg("--output")
            .arg(&output_path)
            .arg("--result-size")
            .arg("3")
            // Add the remaining arguments.
            .output()
            .unwrap();

        assert!(
            command_output.status.success(),
            "stdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&command_output.stdout),
            String::from_utf8_lossy(&command_output.stderr),
        );
    }

    #[tokio::test]
    async fn cli_rejects_zero_result_size() {
        let temp_dir = tempfile::tempdir().unwrap();
        let output_path = temp_dir.path().join("local_feed.json");

        let command_output = Command::new(env!("CARGO_BIN_EXE_home-mixer"))
            .arg("--input")
            .arg("tests/fixtures/phoenix_results.json")
            .arg("--output")
            .arg(&output_path)
            .arg("--result-size")
            .arg("0")
            // Add the remaining arguments.
            .output()
            .unwrap();

        assert!(!command_output.status.success());

        let stderr = String::from_utf8_lossy(&command_output.stderr);
        assert!(stderr.contains("result size must be greater than zero"));

        assert!(!output_path.exists())
    }
}
