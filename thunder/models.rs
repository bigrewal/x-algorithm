use serde::Serialize;

/// Text-only post metadata required by the local in-memory Thunder store.
///
/// This replaces the unavailable `xai_thunder_proto::LightPost` generated
/// protobuf type while keeping the fields used by the original store logic.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct LightPost {
    pub post_id: i64,
    pub author_id: i64,
    pub created_at: i64,
    pub in_reply_to_post_id: Option<i64>,
    pub in_reply_to_user_id: Option<i64>,
    pub is_retweet: bool,
    pub is_reply: bool,
    pub source_post_id: Option<i64>,
    pub source_user_id: Option<i64>,
    pub has_video: bool,
    pub conversation_id: Option<i64>,
}

/// Deletion metadata required by `PostStore::mark_as_deleted`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct TweetDeleteEvent {
    pub post_id: i64,
    pub deleted_at: i64,
}
