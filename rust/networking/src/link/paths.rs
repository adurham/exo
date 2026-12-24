//! Which networks two nodes may talk over, best first, and which of this node's addresses are on
//! which of them.
//!
//! `EXO_LINK_PATHS` names them: `thunderbolt=10.0.1.0/24,lan=en0,vpn=100.64.0.0/10`. A path is
//! the interface that has an address in the network given, or the interface named. Everything on
//! that interface belongs to it, its link-local addresses too: those are often the only ones a
//! background process may use on macOS. Naming the network rather than the interface keeps the
//! same setting right on every node, and when an adapter gets another name. An interface that is
//! on no path is never used: nothing is dialled over it, and who calls over it is turned away.

use std::collections::HashMap;
use std::fmt;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV6};
use std::time::Duration;

use netwatcher::Interface;

use crate::membership::WEDGE_TIMEOUT;

pub const PATHS_ENV: &str = "EXO_LINK_PATHS";
pub const PEERS_ENV: &str = "EXO_LINK_PEERS";
pub const GRACE_ENV: &str = "EXO_LINK_GRACE_SECONDS";

/// How long a peer that gives no sign of life on any path is waited for. Everything above waits
/// with it: a request in flight on a machine that lost power hangs for this long.
pub const DEFAULT_GRACE: Duration = Duration::from_secs(20);
/// The longest it can be set to. Several of exo's timers run out after 30 s of silence (the
/// membership's wedge timeout, the election's master silence, a request's stream, a cancellation
/// no rank takes). A drop that is ridden out must not set one off: a busy node's reports are up
/// to 6.3 s apart, and after a drop it takes up to 3 s until they come again.
pub const MAX_GRACE: Duration = Duration::from_secs(20);
/// Shorter than it takes to notice a silent path and to try the others, it would be no grace
const MIN_GRACE: Duration = Duration::from_secs(5);

const _: () = assert!(MAX_GRACE.as_secs() + 7 + 3 <= WEDGE_TIMEOUT.as_secs());

/// A path's place in the list: 0 is the one that should be used
pub type Rank = usize;

/// The longest name of a path: it is sent in a fixed number of bytes
pub const MAX_NAME: usize = 32;

#[derive(Debug, Clone, PartialEq, Eq)]
enum Matcher {
    Network(IpAddr, u8),
    Interface(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Path {
    pub name: String,
    matcher: Matcher,
}

/// A peer's address given by hand, for a path
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KnownAddress {
    pub path: Rank,
    pub ip: IpAddr,
    /// `None`: the port this node itself listens on, as every node of a cluster does
    pub port: Option<u16>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkConfig {
    pub paths: Vec<Path>,
    pub peers: Vec<KnownAddress>,
    pub grace: Duration,
}

/// A setting that can't be used, and why. exo doesn't start with one: without the paths meant it
/// would run over any.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BadSetting(String);

impl fmt::Display for BadSetting {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for BadSetting {}

fn bad<T>(message: String) -> Result<T, BadSetting> {
    Err(BadSetting(message))
}

impl LinkConfig {
    /// `None` without `EXO_LINK_PATHS`: the link layer is off
    pub fn from_env() -> Result<Option<Self>, BadSetting> {
        let read = |name: &str| std::env::var(name).unwrap_or_default();
        Self::parse(&read(PATHS_ENV), &read(PEERS_ENV), &read(GRACE_ENV))
    }

    pub fn parse(paths: &str, peers: &str, grace: &str) -> Result<Option<Self>, BadSetting> {
        let entries = |text: &str| -> Vec<String> {
            text.split(',')
                .map(|part| part.trim().to_owned())
                .filter(|part| !part.is_empty())
                .collect()
        };
        let mut found: Vec<Path> = Vec::new();
        for entry in entries(paths) {
            let path = parse_path(&entry)?;
            if found.iter().any(|other| other.name == path.name) {
                return bad(format!("{PATHS_ENV}: {} is there twice", path.name));
            }
            found.push(path);
        }
        if found.is_empty() {
            return if entries(peers).is_empty() {
                Ok(None)
            } else {
                bad(format!("{PEERS_ENV} needs {PATHS_ENV}"))
            };
        }
        let mut known = Vec::new();
        for entry in entries(peers) {
            known.push(parse_peer(&entry, &found)?);
        }
        Ok(Some(Self {
            paths: found,
            peers: known,
            grace: parse_grace(grace.trim())?,
        }))
    }

    pub fn name(&self, path: Rank) -> &str {
        self.paths.get(path).map_or("?", |path| &path.name)
    }

    pub fn rank(&self, name: &str) -> Option<Rank> {
        self.paths.iter().position(|path| path.name == name)
    }
}

fn parse_path(entry: &str) -> Result<Path, BadSetting> {
    let Some((name, value)) = entry.split_once('=') else {
        return bad(format!(
            "{PATHS_ENV}: {entry:?} isn't NAME=NETWORK or NAME=INTERFACE"
        ));
    };
    let (name, value) = (name.trim(), value.trim());
    let is_plain = |c: char| c.is_ascii_alphanumeric() || c == '-' || c == '_';
    if name.is_empty() || name.len() > MAX_NAME || !name.chars().all(is_plain) {
        return bad(format!(
            "{PATHS_ENV}: {name:?} can't be a path's name (letters, digits, - and _, {MAX_NAME} at most)"
        ));
    }
    let matcher = if let Some((address, length)) = value.split_once('/') {
        let network = address
            .parse::<IpAddr>()
            .ok()
            .zip(length.parse::<u8>().ok())
            .filter(|(ip, length)| *length <= if ip.is_ipv4() { 32 } else { 128 });
        match network {
            Some((ip, length)) => Matcher::Network(ip, length),
            None => return bad(format!("{PATHS_ENV}: {value:?} isn't a network")),
        }
    } else if !value.is_empty() && value.chars().all(is_plain) {
        Matcher::Interface(value.to_owned())
    } else {
        return bad(format!(
            "{PATHS_ENV}: {value:?} is neither a network (10.0.1.0/24) nor an interface (en0)"
        ));
    };
    Ok(Path {
        name: name.to_owned(),
        matcher,
    })
}

fn parse_peer(entry: &str, paths: &[Path]) -> Result<KnownAddress, BadSetting> {
    let Some((name, address)) = entry.split_once('=') else {
        return bad(format!("{PEERS_ENV}: {entry:?} isn't PATH=ADDRESS"));
    };
    let Some(path) = paths.iter().position(|path| path.name == name.trim()) else {
        return bad(format!("{PEERS_ENV}: {PATHS_ENV} has no {name:?}"));
    };
    let address = address.trim();
    if let Ok(ip) = address.parse::<IpAddr>() {
        return Ok(KnownAddress {
            path,
            ip,
            port: None,
        });
    }
    match address.parse::<SocketAddr>() {
        Ok(address) => Ok(KnownAddress {
            path,
            ip: address.ip(),
            port: Some(address.port()),
        }),
        Err(_) => bad(format!("{PEERS_ENV}: {address:?} isn't an address")),
    }
}

fn parse_grace(text: &str) -> Result<Duration, BadSetting> {
    if text.is_empty() {
        return Ok(DEFAULT_GRACE);
    }
    match text.parse::<f64>().map(Duration::try_from_secs_f64) {
        Ok(Ok(grace)) if (MIN_GRACE..=MAX_GRACE).contains(&grace) => Ok(grace),
        _ => bad(format!(
            "{GRACE_ENV}: {text:?} isn't a number of seconds from {} to {} (exo gives up on \
             other things after 30 s of silence, so a drop has to be over well before)",
            MIN_GRACE.as_secs(),
            MAX_GRACE.as_secs()
        )),
    }
}

fn contains(network: IpAddr, length: u8, ip: IpAddr) -> bool {
    match (network, ip) {
        (IpAddr::V4(network), IpAddr::V4(ip)) => {
            let mask = u32::MAX
                .checked_shl(32 - u32::from(length.min(32)))
                .unwrap_or(0);
            u32::from(network) & mask == u32::from(ip) & mask
        }
        (IpAddr::V6(network), IpAddr::V6(ip)) => {
            let mask = u128::MAX
                .checked_shl(128 - u32::from(length.min(128)))
                .unwrap_or(0);
            u128::from(network) & mask == u128::from(ip) & mask
        }
        _ => false,
    }
}

const fn is_link_local(ip: Ipv6Addr) -> bool {
    ip.segments()[0] & 0xffc0 == 0xfe80
}

/// `::ffff:a.b.c.d` as the IPv4 address it is
pub fn unmapped(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V6(v6) => v6.to_ipv4_mapped().map_or(ip, IpAddr::V4),
        IpAddr::V4(_) => ip,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Own {
    path: Rank,
    interface: String,
    index: u32,
    ip: IpAddr,
    prefix: u8,
}

/// How to dial an address of a peer over a path
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Way {
    /// This node's own address to call from. The system then can't take another way there, by
    /// the default route, say, while the path's own interface is down. A link-local address
    /// names its interface instead.
    pub from: Option<IpAddr>,
    pub to: SocketAddr,
}

/// This node's addresses that are on a path, now
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Here {
    own: Vec<Own>,
    /// The networks the paths are named by
    networks: Vec<Option<(IpAddr, u8)>>,
}

impl Here {
    pub fn new(paths: &[Path], interfaces: &HashMap<u32, Interface>) -> Self {
        let matches = |interface: &Interface, path: &Path| match &path.matcher {
            Matcher::Network(network, length) => interface
                .ips
                .iter()
                .any(|record| contains(*network, *length, record.ip)),
            Matcher::Interface(name) => interface.name == *name,
        };
        let mut own = Vec::new();
        for (&index, interface) in interfaces {
            // On the best path that has it
            let Some(path) = paths.iter().position(|path| matches(interface, path)) else {
                continue;
            };
            own.extend(interface.ips.iter().map(|record| Own {
                path,
                interface: interface.name.clone(),
                index,
                ip: record.ip,
                prefix: record.prefix_len,
            }));
        }
        let networks = paths
            .iter()
            .map(|path| match path.matcher {
                Matcher::Network(network, length) => Some((network, length)),
                Matcher::Interface(_) => None,
            })
            .collect();
        let mut here = Self { own, networks };
        // Those in the path's own network first, then IPv4: the likeliest to work
        let place = |it: &Own| {
            (
                it.path,
                !here.in_network(it.path, it.ip),
                it.ip.is_ipv6(),
                it.index,
                it.ip,
            )
        };
        let mut own = here.own.clone();
        own.sort_by_key(place);
        here.own = own;
        here
    }

    fn in_network(&self, path: Rank, ip: IpAddr) -> bool {
        self.networks
            .get(path)
            .copied()
            .flatten()
            .is_some_and(|(network, length)| contains(network, length, ip))
    }

    /// Whether the path's interface is there and has an address
    pub fn has(&self, path: Rank) -> bool {
        self.interface(path).is_some()
    }

    /// The path's interface, if it has an address now
    pub fn interface(&self, path: Rank) -> Option<&str> {
        self.own
            .iter()
            .find(|it| it.path == path)
            .map(|it| it.interface.as_str())
    }

    /// The path a connection runs over, by its address at this end
    pub fn path_of(&self, local: SocketAddr) -> Option<Rank> {
        if let SocketAddr::V6(v6) = local
            && is_link_local(*v6.ip())
        {
            return self
                .own
                .iter()
                .find(|it| it.index == v6.scope_id())
                .map(|it| it.path);
        }
        let ip = unmapped(local.ip());
        self.own.iter().find(|it| it.ip == ip).map(|it| it.path)
    }

    /// The path an address of a peer that was heard is on
    pub fn path_to(&self, peer: SocketAddrV6) -> Option<Rank> {
        if is_link_local(*peer.ip()) {
            return self.path_of(SocketAddr::V6(peer));
        }
        let ip = unmapped(IpAddr::V6(*peer.ip()));
        (0..self.networks.len()).find(|&path| self.own_towards(path, ip).is_some())
    }

    /// Whether this node has the address, on a path
    pub fn is_own(&self, ip: IpAddr) -> bool {
        self.own.iter().any(|it| it.ip == ip)
    }

    /// This node's address on the path in the same network as this one
    fn own_towards(&self, path: Rank, ip: IpAddr) -> Option<&Own> {
        self.global(path, ip).find(|it| {
            contains(it.ip, it.prefix, ip)
                || self.in_network(path, ip) && self.in_network(path, it.ip)
        })
    }

    /// This node's addresses on the path of the same kind as this one, but for link-local ones
    fn global(&self, path: Rank, ip: IpAddr) -> impl Iterator<Item = &Own> {
        self.own.iter().filter(move |it| {
            it.path == path
                && it.ip.is_ipv4() == ip.is_ipv4()
                && !matches!(it.ip, IpAddr::V6(own) if is_link_local(own))
        })
    }

    /// How to reach an address that a peer has on this path; `None` if it can't be reached that
    /// way now
    pub fn way(&self, path: Rank, ip: IpAddr, port: u16) -> Option<Way> {
        if let IpAddr::V6(v6) = ip
            && is_link_local(v6)
        {
            let mut mine = self.own.iter().filter(|it| it.path == path);
            let own = mine.find(|it| matches!(it.ip, IpAddr::V6(own) if is_link_local(own)))?;
            return Some(Way {
                from: None,
                to: SocketAddr::V6(SocketAddrV6::new(v6, port, 0, own.index)),
            });
        }
        // A VPN's interface has an address, and no network of its own: whatever is on the path is
        // reached from there
        let is_alone = |it: &&Own| it.prefix == if it.ip.is_ipv4() { 32 } else { 128 };
        let own = self
            .own_towards(path, ip)
            .or_else(|| self.global(path, ip).find(is_alone))?;
        Some(Way {
            from: Some(own.ip),
            to: SocketAddr::new(ip, port),
        })
    }

    /// This node's addresses on each path, for the peer to dial. (A loopback address means
    /// nothing to it.)
    pub fn to_tell(&self) -> Vec<(Rank, IpAddr)> {
        self.own
            .iter()
            .filter(|it| !it.ip.is_loopback())
            .map(|it| (it.path, it.ip))
            .collect()
    }
}

/// An address a peer told that nobody can dial
pub fn is_dialable(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => !(v4.is_unspecified() || v4.is_multicast() || v4 == Ipv4Addr::BROADCAST),
        IpAddr::V6(v6) => !(v6.is_unspecified() || v6.is_multicast()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use netwatcher::IpRecord;

    const PATHS: &str = "thunderbolt=10.0.1.0/24, lan=10.0.86.0/24 ,vpn=100.64.0.0/10";

    fn config(paths: &str) -> LinkConfig {
        LinkConfig::parse(paths, "", "")
            .expect("valid")
            .expect("on")
    }

    fn interface(index: u32, name: &str, ips: &[(&str, u8)]) -> (u32, Interface) {
        (
            index,
            Interface {
                index,
                name: name.to_owned(),
                hw_addr: String::new(),
                ips: ips
                    .iter()
                    .map(|(ip, prefix_len)| IpRecord {
                        ip: ip.parse().expect("ip"),
                        prefix_len: *prefix_len,
                    })
                    .collect(),
            },
        )
    }

    /// A Mac with a Thunderbolt cable, a wired port, two slow adapters and a VPN
    fn mac() -> HashMap<u32, Interface> {
        HashMap::from([
            interface(1, "lo0", &[("127.0.0.1", 8), ("::1", 128), ("fe80::1", 64)]),
            interface(14, "en4", &[("fe80::14", 64), ("10.0.1.1", 24)]),
            interface(
                20,
                "en0",
                &[("fe80::20", 64), ("fd00:1::20", 64), ("10.0.86.77", 24)],
            ),
            interface(9, "en7", &[("fe80::9", 64), ("169.254.1.9", 16)]),
            interface(10, "en8", &[("169.254.1.10", 16), ("fe80::10", 64)]),
            interface(21, "utun0", &[("100.70.0.1", 32), ("fe80::21", 64)]),
        ])
    }

    fn address(text: &str, scope: u32) -> SocketAddrV6 {
        SocketAddrV6::new(text.parse().expect("ip"), 7, 0, scope)
    }

    #[test]
    fn off_without_paths() {
        assert_eq!(LinkConfig::parse("", "", ""), Ok(None));
        assert_eq!(LinkConfig::parse(" , ", "", "20"), Ok(None));
    }

    #[test]
    fn paths_keep_the_order_they_are_given_in() {
        let config = config(PATHS);
        assert_eq!(
            config
                .paths
                .iter()
                .map(|path| path.name.as_str())
                .collect::<Vec<_>>(),
            ["thunderbolt", "lan", "vpn"]
        );
        assert_eq!(config.grace, DEFAULT_GRACE);
        assert_eq!(config.rank("vpn"), Some(2));
    }

    #[test]
    fn a_setting_with_a_mistake_is_refused_with_the_reason() {
        for (paths, peers, grace, said) in [
            ("thunderbolt", "", "", "isn't NAME=NETWORK"),
            ("a=10.0.0.0/33", "", "", "isn't a network"),
            ("a=10.0.0.256/24", "", "", "isn't a network"),
            ("a=", "", "", "neither a network"),
            ("a b=en0", "", "", "can't be a path's name"),
            ("a=en0,a=en1", "", "", "is there twice"),
            ("a=en0", "b=10.0.0.1", "", "has no \"b\""),
            ("a=en0", "a=nowhere", "", "isn't an address"),
            ("", "a=10.0.0.1", "", "needs EXO_LINK_PATHS"),
            ("a=en0", "", "soon", "isn't a number of seconds"),
            ("a=en0", "", "21", "isn't a number of seconds"),
            ("a=en0", "", "1", "isn't a number of seconds"),
            ("a=en0", "", "-1", "isn't a number of seconds"),
        ] {
            let error = LinkConfig::parse(paths, peers, grace)
                .expect_err(&format!("{paths} {peers} {grace}"))
                .to_string();
            assert!(error.contains(said), "{error}");
        }
    }

    #[test]
    fn peers_can_be_given_by_hand() {
        let config = LinkConfig::parse(PATHS, "lan=10.0.86.27,vpn=100.70.0.2:99", "12.5")
            .expect("valid")
            .expect("on");
        assert_eq!(
            config.peers,
            [
                KnownAddress {
                    path: 1,
                    ip: "10.0.86.27".parse().expect("ip"),
                    port: None
                },
                KnownAddress {
                    path: 2,
                    ip: "100.70.0.2".parse().expect("ip"),
                    port: Some(99)
                },
            ]
        );
        assert_eq!(config.grace, Duration::from_millis(12_500));
    }

    #[test]
    fn a_connection_is_on_the_path_of_its_interface() {
        let here = Here::new(&config(PATHS).paths, &mac());
        for (local, path) in [
            (SocketAddr::V6(address("fe80::14", 14)), Some(0)),
            (SocketAddr::V6(address("::ffff:10.0.1.1", 0)), Some(0)),
            ("10.0.86.77:7".parse().expect("address"), Some(1)),
            (SocketAddr::V6(address("fd00:1::20", 0)), Some(1)),
            (SocketAddr::V6(address("fe80::20", 20)), Some(1)),
            ("100.70.0.1:7".parse().expect("address"), Some(2)),
            // The slow adapters, and loopback
            (SocketAddr::V6(address("fe80::10", 10)), None),
            ("169.254.1.9:7".parse().expect("address"), None),
            ("127.0.0.1:7".parse().expect("address"), None),
        ] {
            assert_eq!(here.path_of(local), path, "{local}");
        }
    }

    #[test]
    fn what_discovery_hears_is_on_a_path_or_ignored() {
        let here = Here::new(&config(PATHS).paths, &mac());
        assert_eq!(here.path_to(address("fe80::abcd", 14)), Some(0));
        assert_eq!(here.path_to(address("fe80::abcd", 10)), None, "en8");
        assert_eq!(here.path_to(address("::ffff:10.0.86.27", 0)), Some(1));
        assert_eq!(here.path_to(address("::ffff:100.99.1.2", 0)), Some(2));
        assert_eq!(here.path_to(address("::ffff:169.254.1.77", 0)), None);
        assert_eq!(here.path_to(address("::ffff:8.8.8.8", 0)), None);
        assert_eq!(here.path_to(address("fd00:1::27", 0)), Some(1));
    }

    #[test]
    fn dials_from_the_paths_own_address() {
        let here = Here::new(&config(PATHS).paths, &mac());
        let way = |path, ip: &str| here.way(path, ip.parse().expect("ip"), 5);
        assert_eq!(
            way(0, "10.0.1.2"),
            Some(Way {
                from: Some("10.0.1.1".parse().expect("ip")),
                to: "10.0.1.2:5".parse().expect("address"),
            })
        );
        // A VPN gives its interface a /32
        assert_eq!(
            way(2, "100.70.0.2").and_then(|way| way.from),
            Some("100.70.0.1".parse().expect("ip"))
        );
        assert_eq!(
            way(0, "fe80::2"),
            Some(Way {
                from: None,
                to: SocketAddr::V6(SocketAddrV6::new("fe80::2".parse().expect("ip"), 5, 0, 14)),
            })
        );
        // A VPN that is given by its interface
        let named = Here::new(&config("vpn=utun0").paths, &mac());
        let over = named.way(0, "100.70.0.2".parse().expect("ip"), 5);
        assert_eq!(
            over.and_then(|way| way.from),
            way(2, "100.70.0.2").and_then(|way| way.from)
        );
        assert_eq!(named.path_to(address("::ffff:100.70.0.2", 0)), None);
        // Not over a path that isn't its own, and not when the interface is gone
        assert_eq!(way(0, "10.0.86.27"), None);
        let mut unplugged = mac();
        unplugged.remove(&14);
        let here = Here::new(&config(PATHS).paths, &unplugged);
        assert!(!here.has(0));
        assert_eq!(here.way(0, "10.0.1.2".parse().expect("ip"), 5), None);
    }

    #[test]
    fn tells_its_addresses_the_likeliest_first() {
        let here = Here::new(&config(PATHS).paths, &mac());
        let told: Vec<_> = here
            .to_tell()
            .into_iter()
            .map(|(path, ip)| (path, ip.to_string()))
            .collect();
        let expected = [
            (0, "10.0.1.1"),
            (0, "fe80::14"),
            (1, "10.0.86.77"),
            (1, "fd00:1::20"),
            (1, "fe80::20"),
            (2, "100.70.0.1"),
            (2, "fe80::21"),
        ];
        assert_eq!(told, expected.map(|(path, ip)| (path, ip.to_owned())));
    }

    #[test]
    fn an_interface_can_be_named() {
        let here = Here::new(&config("slow=en8,lan=10.0.86.0/24").paths, &mac());
        assert_eq!(
            here.path_of(SocketAddr::V6(address("fe80::10", 10))),
            Some(0)
        );
        assert_eq!(
            here.path_to(address("::ffff:169.254.1.77", 0)),
            Some(0),
            "by the interface's own network"
        );
    }

    #[test]
    fn networks_of_every_length() {
        let contains = |network: &str, length, ip: &str| {
            contains(
                network.parse().expect("ip"),
                length,
                ip.parse().expect("ip"),
            )
        };
        assert!(contains("0.0.0.0", 0, "8.8.8.8"));
        assert!(contains("10.1.2.3", 32, "10.1.2.3"));
        assert!(!contains("10.1.2.3", 32, "10.1.2.4"));
        assert!(contains("::", 0, "fe80::1"));
        assert!(contains("::1", 128, "::1"));
        assert!(!contains("::1", 128, "::2"));
        assert!(!contains("::", 0, "10.0.0.1"));
    }
}
