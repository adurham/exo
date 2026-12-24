//! The link between two nodes: over which of the networks they share it runs, and how it outlives
//! the loss of any one of them, and a drop of all.
//!
//! Without it, zenoh connects two nodes over whichever interface discovery's answer came first,
//! and a connection that is cut, or silent for zenoh's lease, takes the node out of the cluster
//! with everything that runs on it. With it (`EXO_LINK_PATHS` lists the paths, the best first),
//! zenoh talks to the link layer on its own machine, and the link layer to the other node, over all
//! the paths at once ([`layer`]). It uses the best one that works, and goes over to another without
//! zenoh noticing ([`session`]). When none works it waits, for `EXO_LINK_GRACE_SECONDS`, before the
//! node is lost. The requests that nodes send each other's APIs can use it, too.
//!
//! Without `EXO_LINK_PATHS` there is no link layer, and nothing changes. A node with it and one
//! without don't join: they count as two builds.

use std::time::Duration;

use zenoh::Result;

mod frame;
mod layer;
mod paths;
mod session;

pub use layer::{CallZenoh, Link, NodeLink, PathLink, Settings};
pub use paths::{GRACE_ENV, LinkConfig, PATHS_ENV, PEERS_ENV};
pub use session::Why;

/// How much longer than the grace zenoh waits for a silent connection. The link layer notices a
/// lost node, not zenoh; this is for a link layer that is itself stuck.
const LEASE_BEYOND_GRACE: Duration = Duration::from_secs(20);

/// What a node with the link layer adds to its build: the two kinds can't talk to each other
pub const BUILD_SUFFIX: &str = ", link 1";

/// Changes zenoh's settings for a node whose connections run over the link layer
pub fn set_up_zenoh(cfg: &mut zenoh::Config, grace: Duration) -> Result<()> {
    // Only the link layer connects to it, and it only to the link layer
    cfg.insert_json5("listen/endpoints", "[\"tcp/127.0.0.1:0\"]")?;
    if cfg.get_json("connect/endpoints")? != "[]" {
        log::warn!("EXO_ZENOH_CONNECT is ignored: {PATHS_ENV} says how nodes connect");
        cfg.insert_json5("connect/endpoints", "[]")?;
    }
    let lease = grace + LEASE_BEYOND_GRACE;
    cfg.insert_json5("transport/link/tx/lease", &lease.as_millis().to_string())?;
    // zenoh closes a connection that has taken nothing for this long (5 s, if not set) while a
    // message that mustn't be dropped waits, which is what a drop looks like to it
    cfg.insert_json5(
        "transport/link/tx/queue/congestion_control/block/wait_before_close",
        &lease.as_micros().to_string(),
    )?;
    Ok(())
}
