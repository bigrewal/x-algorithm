//! No-op local replacements for the production Prometheus metrics.
//!
//! Keeping the same small API means the original `PostStore` instrumentation
//! call sites remain intact without pulling in xAI's observability stack.

pub struct Counter;

impl Counter {
    pub fn inc(&self) {}
}

pub struct Gauge;

impl Gauge {
    pub fn set(&self, _value: f64) {}
}

pub struct Histogram;

impl Histogram {
    pub fn observe(&self, _value: f64) {}
}

pub struct GaugeVec;

impl GaugeVec {
    pub fn with_label_values(&self, _labels: &[&str]) -> Gauge {
        Gauge
    }
}

pub static POST_STORE_DELETED_POSTS: Gauge = Gauge;
pub static POST_STORE_DELETED_POSTS_FILTERED: Counter = Counter;
pub static POST_STORE_ENTITY_COUNT: GaugeVec = GaugeVec;
pub static POST_STORE_POSTS_RETURNED: Histogram = Histogram;
pub static POST_STORE_POSTS_RETURNED_RATIO: Histogram = Histogram;
pub static POST_STORE_REQUEST_TIMEOUTS: Counter = Counter;
pub static POST_STORE_REQUESTS: Counter = Counter;
pub static POST_STORE_TOTAL_POSTS: Gauge = Gauge;
pub static POST_STORE_USER_COUNT: Gauge = Gauge;
