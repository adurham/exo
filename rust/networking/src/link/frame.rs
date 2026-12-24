//! What two link layers send each other over one connection: a greeting of fixed size, then
//! frames.
//!
//! Changing any of it is a wire change: give `MAGIC` its next number, and nodes of the two kinds
//! turn each other away.

use std::io;
use std::net::IpAddr;

use bytes::{BufMut, Bytes, BytesMut};
use tokio::io::{AsyncRead, AsyncReadExt as _};
use zenoh::config::ZenohId;

use super::paths::MAX_NAME;
use crate::wire::NamespaceHash;

const MAGIC: [u8; 8] = *b"exolink1";
pub const GREETING_SIZE: usize = 8 + 8 + 16 + 2 + 1 + MAX_NAME;
/// kind (1), nothing (3), length of what follows (4)
const HEADER_SIZE: usize = 8;
/// The most data one frame carries
pub const MAX_DATA: usize = 64 * 1024;
/// ... and the most that can follow a header: data with its stream and offset, or a long list of
/// addresses
const MAX_BODY: usize = MAX_DATA + 64;

/// The first thing either side of a connection says. Each tells who it is, so whoever dialled an
/// address learns which node is there now: exo has a new id each time it starts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Greeting {
    /// Cluster name, wire version and build, as discovery's Hellos have them
    pub cluster: NamespaceHash,
    pub from: ZenohId,
    /// Where it can be dialled itself
    pub port: u16,
    /// The path this connection is meant to run over, by name: the two lists may be written
    /// differently, but have to agree on what a name means
    pub path: String,
}

#[derive(Debug, PartialEq, Eq)]
pub enum NotAGreeting {
    /// Another program, or an exo without this layer
    Stranger,
    Malformed,
}

impl Greeting {
    pub fn encode(&self) -> [u8; GREETING_SIZE] {
        let mut out = [0; GREETING_SIZE];
        let name = self.path.as_bytes();
        let name = &name[..name.len().min(MAX_NAME)];
        let mut rest = &mut out[..];
        rest.put_slice(&MAGIC);
        rest.put_slice(&self.cluster);
        rest.put_slice(&self.from.to_le_bytes());
        rest.put_u16_le(self.port);
        rest.put_u8(u8::try_from(name.len()).unwrap_or(0));
        rest.put_slice(name);
        out
    }

    pub fn decode(bytes: &[u8; GREETING_SIZE]) -> Result<Self, NotAGreeting> {
        let mut body = Body(&bytes[..]);
        if body.array::<8>() != Some(MAGIC) {
            return Err(NotAGreeting::Stranger);
        }
        let read = |body: &mut Body<'_>| -> Option<Self> {
            let cluster = body.array()?;
            let id: [u8; 16] = body.array()?;
            let from = ZenohId::try_from(&id[..]).ok().filter(|_| id != [0; 16])?;
            let port = u16::from_le_bytes(body.array()?);
            let [length] = body.array()?;
            let name = body.take(usize::from(length))?;
            Some(Self {
                cluster,
                from,
                port,
                path: std::str::from_utf8(name).ok()?.to_owned(),
            })
        };
        read(&mut body).ok_or(NotAGreeting::Malformed)
    }
}

/// What a stream is connected to at the end that didn't open it
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StreamKind {
    /// zenoh, which carries exo's messages: one stream at a time
    Zenoh,
    /// The node's API, for the requests one node sends another: a stream for each connection
    Api,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Frame {
    Ping(u64),
    /// The answer to a ping, at once
    Pong(u64),
    /// From the side that leads: the session it is in
    Session(u64),
    /// ... and the other side is in it, too
    Agreed(u64),
    /// ... or has given it up
    GivenUp(u64),
    /// The sender's addresses, with the name of the path of each
    Addresses(Vec<(String, IpAddr)>),
    Open {
        stream: u64,
        kind: StreamKind,
    },
    Data {
        stream: u64,
        offset: u64,
        bytes: Bytes,
    },
    /// Everything before `offset` has reached the program at the sender's end. The end of a
    /// stream counts as one more byte.
    Ack {
        stream: u64,
        offset: u64,
    },
    /// Nothing comes after `offset`
    End {
        stream: u64,
        offset: u64,
    },
    /// The sender has dropped the stream; repeated until it is answered with `Gone`
    Reset(u64),
    /// The sender has no such stream (any more). Never answered.
    Gone(u64),
}

const PING: u8 = 1;
const PONG: u8 = 2;
const SESSION: u8 = 3;
const AGREED: u8 = 4;
const GIVEN_UP: u8 = 5;
const ADDRESSES: u8 = 6;
const OPEN: u8 = 7;
const DATA: u8 = 8;
const ACK: u8 = 9;
const END: u8 = 10;
const RESET: u8 = 11;
const GONE: u8 = 12;

impl Frame {
    /// The frame's first part, and the data that follows it, which isn't copied
    pub fn encode(&self) -> (BytesMut, Option<Bytes>) {
        let mut out = BytesMut::with_capacity(HEADER_SIZE + 24);
        out.put_bytes(0, HEADER_SIZE);
        let mut data = None;
        let kind = match self {
            Self::Ping(number) => {
                out.put_u64_le(*number);
                PING
            }
            Self::Pong(number) => {
                out.put_u64_le(*number);
                PONG
            }
            Self::Session(number) => {
                out.put_u64_le(*number);
                SESSION
            }
            Self::Agreed(number) => {
                out.put_u64_le(*number);
                AGREED
            }
            Self::GivenUp(number) => {
                out.put_u64_le(*number);
                GIVEN_UP
            }
            Self::Addresses(addresses) => {
                for (name, ip) in addresses {
                    let text = ip.to_string();
                    for part in [name.as_bytes(), text.as_bytes()] {
                        let part = &part[..part.len().min(usize::from(u8::MAX))];
                        out.put_u8(u8::try_from(part.len()).unwrap_or(0));
                        out.put_slice(part);
                    }
                }
                ADDRESSES
            }
            Self::Open { stream, kind } => {
                out.put_u64_le(*stream);
                out.put_u8(match kind {
                    StreamKind::Zenoh => 0,
                    StreamKind::Api => 1,
                });
                OPEN
            }
            Self::Data {
                stream,
                offset,
                bytes,
            } => {
                out.put_u64_le(*stream);
                out.put_u64_le(*offset);
                data = Some(bytes.clone());
                DATA
            }
            Self::Ack { stream, offset } => {
                out.put_u64_le(*stream);
                out.put_u64_le(*offset);
                ACK
            }
            Self::End { stream, offset } => {
                out.put_u64_le(*stream);
                out.put_u64_le(*offset);
                END
            }
            Self::Reset(stream) => {
                out.put_u64_le(*stream);
                RESET
            }
            Self::Gone(stream) => {
                out.put_u64_le(*stream);
                GONE
            }
        };
        let length = out.len() - HEADER_SIZE + data.as_ref().map_or(0, Bytes::len);
        out[0] = kind;
        out[4..HEADER_SIZE].copy_from_slice(&u32::try_from(length).unwrap_or(0).to_le_bytes());
        (out, data)
    }

    /// About how much it takes on the wire
    pub fn size(&self) -> usize {
        HEADER_SIZE
            + 16
            + match self {
                Self::Data { bytes, .. } => bytes.len(),
                _ => 0,
            }
    }

    fn decode(kind: u8, bytes: &Bytes) -> Option<Self> {
        let mut body = Body(bytes);
        let frame = match kind {
            PING => Self::Ping(body.u64()?),
            PONG => Self::Pong(body.u64()?),
            SESSION => Self::Session(body.u64()?),
            AGREED => Self::Agreed(body.u64()?),
            GIVEN_UP => Self::GivenUp(body.u64()?),
            ADDRESSES => {
                let mut addresses = Vec::new();
                while !body.0.is_empty() {
                    let name = body.text()?.to_owned();
                    addresses.push((name, body.text()?.parse().ok()?));
                }
                Self::Addresses(addresses)
            }
            OPEN => Self::Open {
                stream: body.u64()?,
                kind: match body.array()? {
                    [0] => StreamKind::Zenoh,
                    [1] => StreamKind::Api,
                    _ => return None,
                },
            },
            DATA => {
                let (stream, offset) = (body.u64()?, body.u64()?);
                return Some(Self::Data {
                    stream,
                    offset,
                    bytes: bytes.slice(16..),
                });
            }
            ACK => Self::Ack {
                stream: body.u64()?,
                offset: body.u64()?,
            },
            END => Self::End {
                stream: body.u64()?,
                offset: body.u64()?,
            },
            RESET => Self::Reset(body.u64()?),
            GONE => Self::Gone(body.u64()?),
            _ => return None,
        };
        body.0.is_empty().then_some(frame)
    }

    /// The next frame; an error once the connection has ended, or for anything that isn't one
    pub async fn read(from: &mut (impl AsyncRead + Unpin)) -> io::Result<Self> {
        let mut header = [0; HEADER_SIZE];
        from.read_exact(&mut header).await?;
        let [kind, _, _, _, length @ ..] = header;
        let length = u32::from_le_bytes(length);
        let bad = |what: String| io::Error::new(io::ErrorKind::InvalidData, what);
        let length = usize::try_from(length)
            .ok()
            .filter(|length| *length <= MAX_BODY)
            .ok_or_else(|| bad(format!("a frame of {length} bytes")))?;
        let mut body = BytesMut::zeroed(length);
        from.read_exact(&mut body).await?;
        Self::decode(kind, &body.freeze())
            .ok_or_else(|| bad(format!("a frame of kind {kind} that makes no sense")))
    }
}

struct Body<'a>(&'a [u8]);

impl<'a> Body<'a> {
    fn take(&mut self, length: usize) -> Option<&'a [u8]> {
        let (taken, rest) = self.0.split_at_checked(length)?;
        self.0 = rest;
        Some(taken)
    }

    fn array<const N: usize>(&mut self) -> Option<[u8; N]> {
        self.take(N)?.try_into().ok()
    }

    fn u64(&mut self) -> Option<u64> {
        self.array().map(u64::from_le_bytes)
    }

    fn text(&mut self) -> Option<&'a str> {
        let [length] = self.array()?;
        std::str::from_utf8(self.take(usize::from(length))?).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wire(frame: &Frame) -> Vec<u8> {
        let (first, data) = frame.encode();
        [&first[..], data.as_deref().unwrap_or_default()].concat()
    }

    fn greeting() -> Greeting {
        Greeting {
            cluster: [7; 8],
            from: "1234abcd".parse().expect("id"),
            port: 52_614,
            path: "thunderbolt".to_owned(),
        }
    }

    #[test]
    fn a_greeting_comes_back_as_it_was() {
        for greeting in [
            greeting(),
            Greeting {
                path: "x".repeat(MAX_NAME),
                ..greeting()
            },
        ] {
            assert_eq!(Greeting::decode(&greeting.encode()), Ok(greeting));
        }
    }

    #[test]
    fn anything_else_is_no_greeting() {
        let mut bytes = greeting().encode();
        bytes[3] = b'X';
        assert_eq!(Greeting::decode(&bytes), Err(NotAGreeting::Stranger));
        let mut nobody = greeting().encode();
        nobody[16..32].fill(0);
        assert_eq!(Greeting::decode(&nobody), Err(NotAGreeting::Malformed));
        let mut long = greeting().encode();
        long[34] = 200;
        assert_eq!(Greeting::decode(&long), Err(NotAGreeting::Malformed));
    }

    #[tokio::test]
    async fn every_frame_comes_back_as_it_was() {
        let frames = [
            Frame::Ping(1),
            Frame::Pong(u64::MAX),
            Frame::Session(3),
            Frame::Agreed(4),
            Frame::GivenUp(5),
            Frame::Addresses(vec![]),
            Frame::Addresses(vec![
                ("lan".to_owned(), "10.0.0.1".parse().expect("ip")),
                ("vpn".to_owned(), "fe80::1".parse().expect("ip")),
            ]),
            Frame::Open {
                stream: 6,
                kind: StreamKind::Zenoh,
            },
            Frame::Open {
                stream: 7,
                kind: StreamKind::Api,
            },
            Frame::Data {
                stream: 8,
                offset: 9,
                bytes: Bytes::from(vec![42; MAX_DATA]),
            },
            Frame::Data {
                stream: 8,
                offset: 9,
                bytes: Bytes::new(),
            },
            Frame::Ack {
                stream: 10,
                offset: 11,
            },
            Frame::End {
                stream: 12,
                offset: 13,
            },
            Frame::Reset(14),
            Frame::Gone(15),
        ];
        let all: Vec<u8> = frames.iter().flat_map(wire).collect();
        let mut from = &all[..];
        for frame in frames {
            assert_eq!(Frame::read(&mut from).await.expect("a frame"), frame);
        }
        assert_eq!(
            Frame::read(&mut from)
                .await
                .expect_err("nothing more")
                .kind(),
            io::ErrorKind::UnexpectedEof
        );
    }

    #[tokio::test]
    async fn nonsense_ends_the_connection() {
        for bytes in [
            vec![99, 0, 0, 0, 0, 0, 0, 0],
            vec![SESSION, 0, 0, 0, 1, 0, 0, 0, 5],
            vec![RESET, 0, 0, 0, 9, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            vec![DATA, 0, 0, 0, 255, 255, 255, 255],
            vec![ADDRESSES, 0, 0, 0, 2, 0, 0, 0, 9, 9],
        ] {
            let error = Frame::read(&mut &bytes[..]).await.expect_err("no frame");
            assert_eq!(error.kind(), io::ErrorKind::InvalidData, "{bytes:?}");
        }
    }

    /// Nodes of one build talk to each other, but a build is named by its versions, not by its
    /// commit: a change here needs a new `MAGIC`
    #[test]
    fn the_first_bytes_are_pinned() {
        assert_eq!(&greeting().encode()[..9], b"exolink1\x07");
        assert_eq!(GREETING_SIZE, 67);
        assert_eq!(
            wire(&Frame::Data {
                stream: 1,
                offset: 2,
                bytes: Bytes::from_static(b"hi"),
            }),
            [
                8, 0, 0, 0, 18, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, b'h', b'i'
            ]
        );
    }
}
