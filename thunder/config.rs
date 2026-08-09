/// Reserved timeline key used to retain deletion markers until they expire.
/// X post and user IDs are positive, so this cannot collide with an author ID.
pub const DELETE_EVENT_KEY: i64 = -1;

pub const MAX_INPUT_LIST_SIZE: usize = 1000;
pub const MAX_POSTS_TO_RETURN: usize = 50;
pub const MAX_VIDEOS_TO_RETURN: usize = 10;

/// Local per-author limits used while assembling an in-network response.
pub const MAX_ORIGINAL_POSTS_PER_AUTHOR: usize = MAX_POSTS_TO_RETURN;
pub const MAX_REPLY_POSTS_PER_AUTHOR: usize = MAX_POSTS_TO_RETURN;
pub const MAX_VIDEO_POSTS_PER_AUTHOR: usize = MAX_VIDEOS_TO_RETURN;

/// Bounds the number of timeline references inspected for a single author.
pub const MAX_TINY_POSTS_PER_USER_SCAN: usize = MAX_INPUT_LIST_SIZE;
