use crate::models::LightPost;
use anyhow::{Context, ensure};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct LocalPost {
    post_id: i64,
    author_id: i64,
    age_seconds: u64,
    #[serde(default)]
    is_reply: bool,
    #[serde(default)]
    is_retweet: bool,
    in_reply_to_post_id: Option<i64>,
    in_reply_to_user_id: Option<i64>,
    source_post_id: Option<i64>,
    source_user_id: Option<i64>,
    conversation_id: Option<i64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LocalRequest {
    request_user_id: i64,
    following_user_ids: Vec<i64>,
    excluded_post_ids: Vec<i64>,
    posts: Vec<LocalPost>,
}

// Resolve the LocalRequest dead-code warning by adding a consuming accessor:

impl LocalRequest {
    pub fn into_parts(self) -> (i64, Vec<i64>, Vec<i64>, Vec<LocalPost>) {
        (
            self.request_user_id,
            self.following_user_ids,
            self.excluded_post_ids,
            self.posts,
        )
    }
}

impl LocalPost {
    pub fn into_light_post(self, now: i64) -> anyhow::Result<LightPost> {
        ensure!(self.post_id > 0, "post_id must be greater than zero");
        ensure!(self.author_id > 0, "author_id must be greater than zero");

        // Require age_seconds > 0
        let age_seconds =
            i64::try_from(self.age_seconds).context("age_seconds exceeds i64::MAX")?;
        ensure!(age_seconds > 0, "age_seconds must be greater than zero");

        let created_at = now
            .checked_sub(age_seconds)
            .context("age_seconds produces an invalid timestamp")?;
        Ok(LightPost {
            post_id: self.post_id,
            author_id: self.author_id,
            created_at,
            is_reply: self.is_reply
                || self.in_reply_to_post_id.is_some()
                || self.in_reply_to_user_id.is_some(),
            is_retweet: self.is_retweet,
            in_reply_to_post_id: self.in_reply_to_post_id,
            in_reply_to_user_id: self.in_reply_to_user_id,
            source_post_id: self.source_post_id,
            source_user_id: self.source_user_id,
            conversation_id: self.conversation_id,
            has_video: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convert_local_post_to_light_post() {
        let local_post = LocalPost {
            post_id: 1,
            author_id: 2,
            age_seconds: 5,
            is_reply: false,
            is_retweet: false,
            in_reply_to_post_id: None,
            in_reply_to_user_id: None,
            source_post_id: None,
            source_user_id: None,
            conversation_id: None,
        };

        let now = 1000;
        let light_post = local_post.into_light_post(now).unwrap();

        assert_eq!(light_post.post_id, 1);
        assert_eq!(light_post.author_id, 2);
        assert_eq!(light_post.created_at, 995);
        assert!(!light_post.is_reply);
        assert!(!light_post.is_retweet);
        assert!(!light_post.has_video);
    }

    #[test]
    fn rejects_zero_post_id() {
        let local_post = LocalPost {
            post_id: 0,
            author_id: 2,
            age_seconds: 5,
            is_reply: false,
            is_retweet: false,
            in_reply_to_post_id: None,
            in_reply_to_user_id: None,
            source_post_id: None,
            source_user_id: None,
            conversation_id: None,
        };

        let now = 1000;
        let result = local_post.into_light_post(now).unwrap_err();
        assert!(
            result
                .to_string()
                .contains("post_id must be greater than zero")
        );
    }

    #[test]
    fn rejects_zero_author_id() {
        let local_post = LocalPost {
            post_id: 1,
            author_id: 0,
            age_seconds: 5,
            is_reply: false,
            is_retweet: false,
            in_reply_to_post_id: None,
            in_reply_to_user_id: None,
            source_post_id: None,
            source_user_id: None,
            conversation_id: None,
        };

        let now = 1000;
        let result = local_post.into_light_post(now).unwrap_err();
        assert!(
            result
                .to_string()
                .contains("author_id must be greater than zero")
        );
    }

    #[test]
    fn rejects_zero_age_seconds() {
        let local_post = LocalPost {
            post_id: 1,
            author_id: 2,
            age_seconds: 0,
            is_reply: false,
            is_retweet: false,
            in_reply_to_post_id: None,
            in_reply_to_user_id: None,
            source_post_id: None,
            source_user_id: None,
            conversation_id: None,
        };

        let now = 1000;
        let result = local_post.into_light_post(now).unwrap_err();
        assert!(
            result
                .to_string()
                .contains("age_seconds must be greater than zero")
        );
    }
}
