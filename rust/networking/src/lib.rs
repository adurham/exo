use std::sync::Arc;

use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use zenoh::{Result, Session as ZSession, config::Locator};

pub use zenoh::{Config, config::ZenohId};

use crate::discovery::Discovery;
use crate::link::{CallZenoh, Link, LinkConfig};
use crate::wire::{ClusterKey, OtherVersions};

pub mod discovery;
pub mod link;
pub mod membership;
pub mod swarm;
pub mod wire;

pub fn is_valid_zid(identity: &str) -> bool {
    let mut iter = identity.chars();
    iter.next()
        .is_some_and(|c| ('1'..='9').contains(&c) || ('a'..='f').contains(&c))
        && iter.all(|c| ('0'..='9').contains(&c) || ('a'..='f').contains(&c))
        && identity.len() <= 32
}

pub fn cfg(identity: &str, listen_port: u16) -> Result<zenoh::Config> {
    assert!(is_valid_zid(identity));
    assert!(identity.len() <= 32);
    assert!(listen_port != 0, "must used defined listen port");
    let mut cfg = zenoh::Config::default();
    // todo: cleanup
    cfg.insert_json5("id", &format!("\"{identity}\""))?;
    cfg.insert_json5("mode", "\"router\"")?;
    cfg.insert_json5("listen/endpoints", &format!("[\"tcp/[::]:{listen_port}\"]"))?;
    cfg.insert_json5("scouting/multicast/enabled", "false")?;
    cfg.insert_json5("scouting/multicast/autoconnect", "[]")?;
    cfg.insert_json5("scouting/gossip/multihop", "true")?;
    cfg.insert_json5("adminspace/enabled", "true")?;
    //cfg.insert_json5("transport/link/tx/batch_size", "9216")?;
    cfg.insert_json5("transport/link/rx/buffer_size", "16777216")?;
    // Multi-fragment command delivery. Commands whose serialised form is a few MB (the 1M row's
    // TextGeneration is 6.69 MB) are pushed as many fragments by CongestionControl::Drop
    // publishers (swarm.rs declares every publisher that way). Zenoh's defaults are a 2-batch
    // queue per priority (2 x 65,535 B) and a 50 ms deadline for fragments of one message: at
    // ~1 Gbps over the Thunderbolt control link a 6 MB message takes about that long, so trailing
    // fragments were dropped and the peer never reassembled the command -- silently, with no
    // error on either end, which surfaced only as "the cluster didn't accept the request".
    // Measured boundary before this change: 6.00 MB delivered, 6.20 MB lost (REPRO-RUN-2026-10-18
    // §11.12). Deepen the queue and give a whole message 2 s to clear.
    cfg.insert_json5(
        "transport/link/tx/queue/size",
        "{control:8,real_time:8,interactive_high:8,interactive_low:8,data_high:8,data:8,data_low:8,background:8}",
    )?;
    cfg.insert_json5(
        "transport/link/tx/queue/congestion_control/drop/max_wait_before_drop_fragments",
        "2000000",
    )?;
    // How long a silent connection is kept (see `membership::LEASE`)
    cfg.insert_json5(
        "transport/link/tx/lease",
        &membership::LEASE.as_millis().to_string(),
    )?;
    // Static peering escape hatch (env-gated; unset == previous behaviour).
    //
    // exo's only peering path is the custom IPv6 multicast beacon in
    // discovery.rs (group ff12::e0a1:de89). On macOS 26/27 that beacon never
    // reaches the peer, so both nodes elect themselves Master and split-brain.
    //
    // Root cause (proven 2026-09-10): TCC's LocalNetwork restriction denies a
    // DETACHED process (screen -dmS / nohup / ppid==1 -- how exo is launched)
    // all access to every LOCAL subnet, unicast and multicast alike, for both
    // IPv4 and IPv6. The identical binary run from an interactive ssh session
    // is permitted, which is why in-session probes kept passing while the live
    // daemon failed. Loopback, WAN and Tailscale/utun are NOT treated as local
    // and work normally from a detached process.
    //
    // EXO_ZENOH_CONNECT holds a comma-separated list of host:port zenoh
    // endpoints to dial directly, e.g. "192.168.86.202:52414". zenoh's
    // connect/retry defaults (period_init_ms 1000, period_max_ms 4000,
    // timeout_ms router:-1, exit_on_failure router:false) mean a node started
    // before its peer retries forever instead of failing at startup, so launch
    // order does not matter.
    if let Ok(raw) = std::env::var("EXO_ZENOH_CONNECT") {
        let endpoints: Vec<String> = raw
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| format!("\"tcp/{s}\""))
            .collect();
        if !endpoints.is_empty() {
            log::info!("EXO_ZENOH_CONNECT static peers: {endpoints:?}");
            cfg.insert_json5("connect/endpoints", &format!("[{}]", endpoints.join(",")))?;
        }
    }
    //cfg.insert_json5("timestamping/enabled", "true")?;
    Ok(cfg)
}

/// What a node's connections to the others run over, instead of zenoh's own (see `link`)
pub struct OverLink {
    pub config: LinkConfig,
    /// This node's API, which the others may call over it
    pub api_port: Option<u16>,
}

/// Opens this node's session. It connects only to nodes with the same `namespace`,
/// `wire_version` (exo's WIRE_VERSION) and `build_id`: see `wire`. Exos from before wire
/// versions are recognised under `namespace`, and under `pre_gate_namespace` if given.
#[allow(clippy::too_many_arguments)]
pub async fn open(
    mut cfg: zenoh::Config,
    namespace: &str,
    wire_version: u16,
    build_id: &str,
    pre_gate_namespace: Option<&str>,
    listen_port: u16,
    discovery_service_port: u16,
    over: Option<OverLink>,
) -> Result<Session> {
    assert!(listen_port != 0, "must used defined listen port");
    let build_id = match &over {
        Some(_) => format!("{build_id}{}", link::BUILD_SUFFIX),
        None => build_id.to_owned(),
    };
    let cluster = ClusterKey::new(namespace, wire_version, &build_id, pre_gate_namespace);
    if let Some(over) = &over {
        link::set_up_zenoh(&mut cfg, over.config.grace)?;
    }
    let other_versions = OtherVersions::default();
    let mut runtime = zenoh::internal::runtime::RuntimeBuilder::new(cfg)
        .build()
        .await?;
    let z = zenoh::session::init(runtime.clone().into()).await?;
    runtime.start().await?;
    let link = match over {
        Some(over) => {
            let zenoh = runtime
                .get_locators()
                .iter()
                .find_map(|locator| loopback_port(locator.as_str()))
                .ok_or("zenoh doesn't listen on the loopback")?;
            let (call_zenoh, calls) = mpsc::unbounded_channel();
            tokio::spawn(connect_zenoh(runtime.clone(), calls));
            Some(Link::start(
                link::Settings {
                    own: z.zid(),
                    cluster: cluster.hash(),
                    config: over.config,
                    port: listen_port,
                    zenoh,
                    api: over.api_port,
                },
                call_zenoh,
            )?)
        }
        None => None,
    };
    let discovered_by = link.clone();
    let mut discovery = Discovery::new(
        z.zid(),
        cluster,
        other_versions.clone(),
        listen_port,
        discovery_service_port,
    )
    .await?;
    let _jh = Arc::new(AbortOnDrop(tokio::task::spawn(async move {
        loop {
            let Ok(discovered) = discovery.next().await.inspect_err(|e| {
                log::warn!("discovery error {e}");
            }) else {
                continue;
            };

            if let Some(link) = &discovered_by {
                link.heard(discovered.zid, discovered.addr);
                continue;
            }

            if discovered.zid > runtime.zid() {
                log::debug!("not connecting to peer with greater zid");
                continue;
            }

            // Unmap ::ffff:a.b.c.d -> a.b.c.d so zenoh dials a native v4
            // locator rather than a v4-mapped one.
            //
            // (An earlier comment blamed macOS 27 for "refusing v4-mapped
            // destinations". That was wrong -- v4-mapped sends succeed fine;
            // the real blocker was TCC LocalNetwork denying the detached
            // process every local-subnet destination. Emitting a native v4
            // locator is still preferable for readability.)
            let addr_str = match discovered.addr.ip().to_ipv4_mapped() {
                Some(v4) => std::net::SocketAddrV4::new(v4, discovered.addr.port()).to_string(),
                None => discovered.addr.to_string(),
            };
            let Ok(locator) = Locator::new("tcp", addr_str, "").inspect_err(|e| {
                log::warn!("failed to parse locator from addr: {e}");
            }) else {
                continue;
            };

            // Don't wait for the connection here: a slow dial would stall discovery
            // (and look like this node stalling). zenoh ignores dials to a peer it is
            // already connecting to.
            let runtime = runtime.clone();
            tokio::task::spawn(async move {
                runtime
                    .connect_peer(&discovered.zid.into(), &[locator])
                    .await;
            });
        }
    })));
    Ok(Session {
        z,
        other_versions,
        link,
        _jh,
    })
}

fn loopback_port(locator: &str) -> Option<u16> {
    let address: std::net::SocketAddr = locator.strip_prefix("tcp/")?.parse().ok()?;
    address.ip().is_loopback().then(|| address.port())
}

/// Has zenoh connect to each node the link layer names, at this machine's end of the link
async fn connect_zenoh(
    runtime: zenoh::internal::runtime::Runtime,
    mut calls: mpsc::UnboundedReceiver<CallZenoh>,
) {
    while let Some(CallZenoh { node, port }) = calls.recv().await {
        let Ok(locator) = Locator::new("tcp", format!("127.0.0.1:{port}"), "") else {
            continue;
        };
        // zenoh ignores a call to a node it is connected or connecting to
        let runtime = runtime.clone();
        tokio::spawn(async move { runtime.connect_peer(&node.into(), &[locator]).await });
    }
}

struct AbortOnDrop(JoinHandle<()>);
impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

#[derive(Clone)]
pub struct Session {
    pub z: ZSession,
    /// Devices discovery hears in this namespace that can't join: another wire version or
    /// build, or an exo from before wire versions.
    pub other_versions: OtherVersions,
    /// The link layer, if this node's connections run over it
    pub link: Option<Link>,
    _jh: Arc<AbortOnDrop>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lease_is_the_one_membership_times_from() {
        let cfg = cfg("1f", 52414).expect("config");
        // The setting zenoh's transport reads its lease from
        let lease = *cfg.transport().link().tx().lease();
        assert_eq!(
            u128::from(lease),
            membership::LEASE.as_millis(),
            "zenoh's lease, in ms"
        );
    }

    /// Over the link layer zenoh talks to its own machine only, and waits longer than the grace:
    /// the link layer decides when a node is lost
    #[test]
    fn zenoh_over_the_link_layer_waits_out_a_drop() {
        let mut cfg = cfg("1f", 52414).expect("config");
        let grace = std::time::Duration::from_secs(20);
        link::set_up_zenoh(&mut cfg, grace).expect("valid settings");
        let listens = cfg.get_json("listen/endpoints").expect("a key");
        assert_eq!(listens, "[\"tcp/127.0.0.1:0\"]");
        let tx = cfg.transport().link().tx();
        assert!(u128::from(*tx.lease()) > grace.as_millis());
        let block = *tx.queue().congestion_control().block().wait_before_close();
        assert!(u128::try_from(block).expect("a time") > grace.as_micros());
    }

    #[test]
    fn finds_zenohs_port() {
        assert_eq!(loopback_port("tcp/127.0.0.1:4711"), Some(4711));
        assert_eq!(loopback_port("tcp/10.0.0.1:4711"), None);
        assert_eq!(loopback_port("udp/127.0.0.1:4711"), None);
    }

    /// exo uses zenoh for pub/sub and liveliness only. A plugin marked required that fails to
    /// start makes zenoh panic, taking the whole node down, so none is configured.
    #[test]
    fn the_session_config_has_no_plugins() {
        let config = cfg("1234abcd", 52414).expect("a valid config");
        let plugins = config.get_json("plugins").expect("plugins is a config key");
        assert_eq!(plugins, "{}");
    }
}
