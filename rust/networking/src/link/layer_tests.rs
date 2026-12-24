//! Two link layers in one process, over the loopback. (What happens when a path fails is tested
//! with whole nodes in network namespaces, and in `session_tests` in made-up time.)

use super::*;

const LOOPBACK: &str = if cfg!(target_os = "macos") {
    "lo0"
} else {
    "lo"
};

struct Side {
    id: ZenohId,
    link: Link,
    calls: mpsc::UnboundedReceiver<CallZenoh>,
    address: SocketAddrV6,
}

/// A port nothing listens on now
fn free_port() -> u16 {
    std::net::TcpListener::bind((Ipv6Addr::LOCALHOST, 0))
        .and_then(|it| it.local_addr())
        .expect("a loopback")
        .port()
}

/// A program that sends back whatever it is sent, until the other side ends
async fn echo() -> u16 {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .expect("a loopback");
    let port = listener.local_addr().expect("an address").port();
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            tokio::spawn(async move {
                let (mut from, mut to) = stream.split();
                _ = tokio::io::copy(&mut from, &mut to).await;
                _ = to.shutdown().await;
            });
        }
    });
    port
}

async fn side(id: &str, cluster: u8) -> Side {
    let id: ZenohId = id.parse().expect("an id");
    let port = free_port();
    let (call_zenoh, calls) = mpsc::unbounded_channel();
    let config = LinkConfig::parse(&format!("only={LOOPBACK}"), "", "5")
        .expect("valid")
        .expect("on");
    let settings = Settings {
        own: id,
        cluster: [cluster; 8],
        config,
        port,
        zenoh: echo().await,
        api: Some(echo().await),
    };
    Side {
        id,
        link: Link::start(settings, call_zenoh).expect("a link layer"),
        calls,
        address: SocketAddrV6::new(Ipv6Addr::LOCALHOST, port, 0, 0),
    }
}

/// The greater id first, as discovery finds them
async fn pair() -> (Side, Side) {
    let (a, b) = (side("f2", 1).await, side("a1", 1).await);
    a.link.heard(b.id, b.address);
    b.link.heard(a.id, a.address);
    (a, b)
}

async fn until<T>(what: &str, within: Duration, mut check: impl FnMut() -> Option<T>) -> T {
    let waited = timeout(within, async {
        loop {
            if let Some(found) = check() {
                return found;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    });
    waited.await.unwrap_or_else(|_| panic!("{what}"))
}

async fn echoes(port: u16, size: usize) {
    let stream = TcpStream::connect((Ipv4Addr::LOCALHOST, port))
        .await
        .expect("a relay");
    let (mut from, mut to) = stream.into_split();
    let sent: Vec<u8> = (0..size).map(|at| (at * 31 % 251) as u8).collect();
    let expected = sent.clone();
    let sending = tokio::spawn(async move {
        to.write_all(&sent).await.expect("sent");
        to.shutdown().await.expect("ended");
        to
    });
    let mut got = Vec::new();
    from.read_to_end(&mut got).await.expect("an answer");
    assert!(got == expected, "{} bytes of {size}", got.len());
    drop(sending.await);
}

#[tokio::test]
async fn programs_of_two_nodes_talk_over_the_link() {
    let (mut a, b) = pair().await;
    // zenoh is to connect from the side with the greater id
    let call = timeout(Duration::from_secs(5), a.calls.recv())
        .await
        .expect("in time")
        .expect("a call");
    assert_eq!(call.node, b.id);
    echoes(call.port, 20_000_000).await;
    for (from, to) in [(&a, &b), (&b, &a)] {
        let link = until("a link", Duration::from_secs(2), || {
            from.link
                .links()
                .into_iter()
                .find(|link| link.path.is_some())
        })
        .await;
        assert_eq!(link.node, to.id);
        assert!(link.up);
        assert_eq!(link.path.as_deref(), Some("only"));
        assert!(link.paths[0].works && link.paths[0].here);
        assert_eq!(link.paths[0].interface.as_deref(), Some(LOOPBACK));
        let port = link.api_port.expect("a port for the API");
        echoes(port, 0).await;
        // Several at a time, as requests are
        tokio::join!(
            echoes(port, 10),
            echoes(port, 5_000_000),
            echoes(port, 300_000)
        );
    }
    // zenoh isn't asked to connect while it is connected
    let mut zenoh = TcpStream::connect((Ipv4Addr::LOCALHOST, call.port))
        .await
        .expect("a relay");
    zenoh.write_all(b"hello").await.expect("sent");
    let mut back = [0; 5];
    zenoh.read_exact(&mut back).await.expect("an answer");
    while a.calls.try_recv().is_ok() {}
    tokio::time::sleep(Duration::from_millis(1_500)).await;
    assert!(a.calls.try_recv().is_err());
    drop(zenoh);
    let again = timeout(Duration::from_secs(3), a.calls.recv()).await;
    assert!(again.expect("in time").is_some());
}

#[tokio::test]
async fn what_runs_to_a_stopped_exo_ends_at_once() {
    let (mut a, b) = pair().await;
    let call = timeout(Duration::from_secs(5), a.calls.recv())
        .await
        .expect("in time")
        .expect("a call");
    let mut program = TcpStream::connect((Ipv4Addr::LOCALHOST, call.port))
        .await
        .expect("a relay");
    program.write_all(b"hello").await.expect("sent");
    let mut back = [0; 5];
    program.read_exact(&mut back).await.expect("an answer");
    let stopped = Instant::now();
    drop(b);
    let mut rest = [0; 1];
    let ended = timeout(Duration::from_secs(4), program.read(&mut rest)).await;
    assert!(
        matches!(ended, Ok(Ok(0) | Err(_))),
        "{ended:?} after {:?}",
        stopped.elapsed()
    );
    assert!(stopped.elapsed() < Duration::from_millis(2_500));
    until("no link any more", Duration::from_secs(1), || {
        a.link
            .links()
            .iter()
            .all(|link| !link.up && link.path.is_none() && link.api_port.is_none())
            .then_some(())
    })
    .await;
}

#[tokio::test]
async fn an_exo_that_starts_again_at_the_same_address_is_found_again() {
    let (a, b) = pair().await;
    until("a link", Duration::from_secs(5), || {
        a.link.links().iter().find(|link| link.up).map(|_| ())
    })
    .await;
    let port = b.address.port();
    drop(b);
    let (call_zenoh, _calls) = mpsc::unbounded_channel();
    let id: ZenohId = "b3".parse().expect("an id");
    let settings = |port, call_zenoh| {
        let config = LinkConfig::parse(&format!("only={LOOPBACK}"), "", "5")
            .expect("valid")
            .expect("on");
        Link::start(
            Settings {
                own: id,
                cluster: [1; 8],
                config,
                port,
                zenoh: 1,
                api: None,
            },
            call_zenoh,
        )
    };
    let again = loop {
        // Its tasks take a moment to end
        match settings(port, call_zenoh.clone()) {
            Ok(link) => break link,
            Err(_) => tokio::time::sleep(Duration::from_millis(5)).await,
        }
    };
    // Nobody tells either of the other: the one that stayed calls where it was
    until("a link to the new one", Duration::from_secs(5), || {
        let links = a.link.links();
        let old = links.iter().any(|link| link.node != id && link.up);
        (!old && links.iter().any(|link| link.node == id && link.up)).then_some(())
    })
    .await;
    drop(again);
}

#[tokio::test]
async fn who_doesnt_belong_is_turned_away() {
    let (a, other) = (side("f2", 1).await, side("a1", 2).await);
    a.link.heard(other.id, other.address);
    other.link.heard(a.id, a.address);
    // Not an exo at all
    let mut stranger = TcpStream::connect(SocketAddr::V6(a.address))
        .await
        .expect("it listens");
    stranger
        .write_all(&[b'x'; GREETING_SIZE])
        .await
        .expect("sent");
    let mut answer = Vec::new();
    _ = stranger.read_to_end(&mut answer).await;
    assert!(answer.is_empty());
    tokio::time::sleep(Duration::from_millis(1_500)).await;
    for side in [&a, &other] {
        assert!(side.link.links().iter().all(|link| !link.up));
    }
}

#[tokio::test]
async fn addresses_given_by_hand_are_called_and_its_own_is_left_alone() {
    let a = side("f2", 1).await;
    let port = free_port();
    let config = LinkConfig::parse(
        &format!("only={LOOPBACK}"),
        &format!("only=[::1]:{},only=[::1]:{port}", a.address.port()),
        "",
    )
    .expect("valid")
    .expect("on");
    let (call_zenoh, _calls) = mpsc::unbounded_channel();
    let settings = Settings {
        own: "a1".parse().expect("an id"),
        cluster: [1; 8],
        config,
        port,
        zenoh: 1,
        api: None,
    };
    let b = Link::start(settings, call_zenoh).expect("a link layer");
    until("a link", Duration::from_secs(5), || {
        b.links().iter().find(|link| link.up).map(|_| ())
    })
    .await;
    assert_eq!(b.links().len(), 1);
    assert_eq!(b.links()[0].node, a.id);
}
