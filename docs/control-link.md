# The link between two nodes

How exo's nodes talk to each other when there are several networks between them (adurham fork). It is
off unless `EXO_LINK_PATHS` is set; without that, zenoh connects two nodes over whichever network
discovery's answer came over first, and a connection that breaks, or is silent for 10 s, takes the
node out of the cluster.

With it, zenoh talks to a small layer on its own machine (`rust/networking/src/link`), and that one to
the other node: over the best network that works, and over another one when it fails, without anything
above noticing more than a pause.

## Settings

The same on every node. A mistake in one stops exo as it starts. Nodes with and without them don't
join: they count as two builds.

| | |
|---|---|
| `EXO_LINK_PATHS` | The networks, best first: `thunderbolt=10.0.1.0/24,lan=en0,vpn=100.64.0.0/10`. A path is the interface with an address in that network, or the one named. Nothing else is ever used: not dialled, and turned away when it calls. If a slow adapter can get an address in the LAN's network, name the interface instead. |
| `EXO_LINK_PEERS` | Optional: the nodes' addresses, `thunderbolt=10.0.1.1,thunderbolt=10.0.1.2,lan=...`. The list can be the same everywhere, a node leaves out itself. Discovery, and the other node itself, tell the same; with the list two nodes also find each other when discovery doesn't work. |
| `EXO_LINK_GRACE_SECONDS` | How long no path may work before a node is lost: 20 at the most, 5 at the least (other things in exo give up after 30 s of silence). |
| `node_away_s` | A timer in the residency file. A node is out of reach only once the link has waited for it, so 5 is enough, in place of 15. |

## What it does

- Both nodes call each other over every path, all the time, so there are two connections on each. All
  are kept and asked for a sign of life every second. What runs over them has numbered bytes: when it
  goes over to another connection it goes on from the last byte the other side has, and nothing is
  lost or repeated.
- A background process on macOS may lose the connections it made to its local network about a minute
  after its start, and make no new ones (Local Network privacy; there is no word of it to the other
  side). Those the other node made to it stay, and one is enough.
- The nodes also reach each other's API over it: to hand a request to the other ranks of a model, or
  to cancel it. (Directly, as without the link, only if that fails.)
- Like zenoh's own connections these aren't authenticated: whoever can reach the port over one of the
  networks listed, and speaks the protocol, counts as a node.
- A model's ranks have their own connection (RDMA, or MLX's ring), which this doesn't replace. A reply
  goes on through a drop of the link. If the network that the ranks use has no address on one of the
  two (its cable is out), the requests that need it end at once, the model can't be placed there, and
  the residency controller loads it in the form that works.

| what happens | what follows |
|---|---|
| a connection breaks | another one carries on at once |
| a path is silent (a switch hangs, say) | the next one after 3 s; after 6 s if only what this node sends is lost |
| a better path works again | back to it after 5 s; longer each time if it keeps failing, up to 5 min |
| every path is out for less than the grace | what runs over the link waits, and goes on within 1 to 3 s of the end |
| the other exo has stopped, or was killed | lost after 1 s; 5 s if this node can't make calls |
| the other machine is gone, or its exo is frozen | lost after the grace |
| the ranks' cable is pulled | the link goes on over the next path; the requests end 1 s after the interface has lost its address |

Once a node is lost, exo's membership may ask it once more, for 2 s. Then the requests that need it end
with a 503 (inside a stream: an error whose `code` is 503 and whose `type` is `device_unreachable` or
`device_left`), and after `node_away_s` the residency controller loads its home model on what is left.
A request to that model whose client has nothing of the answer yet doesn't end: it is answered by what
is loaded then. The controller also gives a model up whose device goes out of reach for the third time
within ten minutes.

## Seeing what it does

- The log says which path is used, and why not the first: `control link to ...: runs over lan (...),
  which isn't the first choice (thunderbolt: this node has no address on it)`.
- `GET /residency` has it under `links`, and `/metrics` under `exo_link_*` ([metrics](metrics.md)).
- The residency controller's journal has an alert, once each time, for a node that was lost though
  its exo hadn't stopped, for a link that hasn't run over its first path for `link_off_first_s`
  (60 s), and for one that has left it six times within an hour.

`src/exo/testkit/tests/test_links.py` runs all of this between two network namespaces.
