use std::path::PathBuf;
use std::process::Command;

#[test]
fn local_cli_writes_in_network_posts() {
    let temp_dir = tempfile::tempdir().unwrap();
    let output_path = temp_dir.path().join("nested/in_network_posts.json");
    let input_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/local_request.json");

    let command_output = Command::new(env!("CARGO_BIN_EXE_thunder-local"))
        .arg("--input")
        .arg(input_path)
        .arg("--output")
        .arg(&output_path)
        .output()
        .unwrap();

    assert!(
        command_output.status.success(),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&command_output.stdout),
        String::from_utf8_lossy(&command_output.stderr),
    );

    let contents = std::fs::read_to_string(output_path).unwrap();
    let posts: serde_json::Value = serde_json::from_str(&contents).unwrap();
    let posts = posts.as_array().unwrap();
    let post_ids: Vec<_> = posts
        .iter()
        .map(|post| post["post_id"].as_i64().unwrap())
        .collect();

    assert_eq!(post_ids, vec![2055371034010726771, 2055373931960246693]);
    assert!(posts.iter().all(|post| post["has_video"] == false));
}
