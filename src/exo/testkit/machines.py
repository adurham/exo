"""Machines with a real network between them, for a test cluster (Linux only).

`exo.testkit.netsim` passes every connection between two nodes through one proxy, so there is one
way between them, and it works or it doesn't. Here each node has a network namespace of its own,
with its own interfaces and addresses, and several links to the other one: exo's discovery, its
link layer and its reachability probe run as they do on two machines, over several paths that
fail one by one or all at once.

It needs no root, but a namespace to be root in: `unshare -Urn pytest src/exo/testkit/tests/test_links.py`
(or run the tests as root).

The links are those of two Mac Studios: a Thunderbolt cable, a wired LAN, a slow USB adapter on
the same switch that has only link-local addresses, and a VPN. What happens to them:

- `unplug`: a pulled cable. macOS takes the addresses from the interface at once, and so does this.
- `silence`: packets vanish and nobody is told, as behind a switch that hangs.
- `deny_local_network`: what macOS does to a process that was started in the background, about a
  minute after its start: the connections it made to its local network break, with no word to the
  other side, and it can make no new ones. Those made to it stay. A VPN isn't a local network.
"""

import contextlib
import os
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, final

from exo.shared.types.profiling import InterfaceType

# 1: the nodes have a real network between them: no proxies, probes and addresses as they are
REAL_NETWORK_ENV: Final = "EXO_TESTKIT_REAL_NETWORK"


@final
@dataclass(frozen=True)
class Wire:
    """A link between the two machines"""

    # The interface at each end, and its address
    interfaces: tuple[str, str]
    addresses: tuple[str, str]
    # Set for a VPN, whose addresses are on no network: what is routed to it
    routed: str | None = None
    # For `tc`
    rate: str | None = None


# What macOS's `networksetup` says of such interfaces (exo.utils.info_gatherer.system_info)
INTERFACE_TYPES: Final[dict[str, InterfaceType]] = {
    "en0": "ethernet",
    "en3": "maybe_ethernet",
    "en4": "maybe_ethernet",
    "en8": "maybe_ethernet",
    "en12": "maybe_ethernet",
}
THUNDERBOLT, LAN, USB, VPN = "thunderbolt", "lan", "usb", "vpn"
WIRES: Final = {
    THUNDERBOLT: Wire(("en4", "en3"), ("10.0.1.1/24", "10.0.1.2/24")),
    LAN: Wire(("en0", "en0"), ("10.0.86.77/24", "10.0.86.27/24")),
    USB: Wire(("en8", "en12"), ("169.254.7.1/16", "169.254.7.2/16"), rate="100mbit"),
    VPN: Wire(
        ("utun0", "utun0"), ("100.64.0.1/32", "100.64.0.2/32"), routed="100.64.0.0/10"
    ),
}
# As the role that sets up the Studios says it
PATHS: Final = "thunderbolt=10.0.1.0/24,lan=en0,vpn=100.64.0.0/10"
# The ranks of a model over both machines use the cable or nothing, as RDMA does
RANKS_NETWORK: Final = "10.0.1."


class MachinesError(Exception):
    """The namespaces couldn't be set up, or changed"""


def why_not() -> str | None:
    """Why there can't be machines here; None if there can"""
    if os.uname().sysname != "Linux":
        return "needs Linux"
    if os.geteuid() != 0:
        return "needs a namespace to be root in: run it under `unshare -Urn`"
    missing = [
        tool
        for tool in ("ip", "nft", "tc", "ss", "nsenter", "unshare")
        if subprocess.run(["which", tool], capture_output=True, check=False).returncode
    ]
    return f"needs {', '.join(missing)}" if missing else None


@final
class Machines:
    """Two machines and the links between them"""

    SIZE: Final = 2

    def __init__(self, names: tuple[str, str] = ("studio-1", "studio-2")) -> None:
        self._names = names
        self._holders: list[subprocess.Popen[bytes]] = []
        self._down: set[str] = set()

    # --- set up ----------------------------------------------------------------------------

    def start(self, *, without: Sequence[str] = ()) -> None:
        """`without`: links that aren't there yet (`plug` them)"""
        own = os.readlink("/proc/self/ns/net")
        for index, name in enumerate(self._names):
            holder = subprocess.Popen(
                ["unshare", "-n", "-u", "sh", "-c", f"hostname {name}; exec sleep inf"]
            )
            self._holders.append(holder)
            deadline = time.monotonic() + 5
            while (
                _namespace(holder.pid) in (None, own)
                or self.on(index, "hostname").strip() != name
            ):
                if time.monotonic() > deadline:
                    raise MachinesError("no network namespace")
                time.sleep(0.01)
            # An address is there as soon as it is set, not after a second of asking around
            self.on(
                index, "sh", "-c", "echo 0 > /proc/sys/net/ipv6/conf/default/accept_dad"
            )
            self.on(index, "ip", "link", "set", "lo", "up")
            # Where the tests reach the machine. The two can't reach each other this way.
            _run(
                *("ip", "link", "add", f"host{index}", "type", "veth"),
                *("peer", "name", "mgmt", "netns", str(holder.pid)),
            )
            _run("ip", "addr", "add", f"10.200.{index}.1/30", "dev", f"host{index}")
            _run("ip", "link", "set", f"host{index}", "up")
            self.on(
                index, "ip", "addr", "add", f"{self.address(index)}/30", "dev", "mgmt"
            )
            self.on(index, "ip", "link", "set", "mgmt", "up", "multicast", "off")
        a, b = (str(holder.pid) for holder in self._holders)
        for name, wire in WIRES.items():
            _run(
                *("ip", "link", "add", "name", wire.interfaces[0], "netns", a),
                *("type", "veth", "peer", "name", wire.interfaces[1], "netns", b),
            )
            self._down.add(name)
            if name not in without:
                self.plug(name)

    def stop(self) -> None:
        for index, holder in enumerate(self._holders):
            # The namespace goes a moment after the last process in it, and its links with it
            with contextlib.suppress(MachinesError):
                _run("ip", "link", "del", f"host{index}")
            holder.kill()
            holder.wait()
        self._holders.clear()

    def address(self, index: int) -> str:
        """Where the tests reach the machine"""
        return f"10.200.{index}.2"

    def enter(self, index: int) -> list[str]:
        """What a command has to start with to run on the machine"""
        return ["nsenter", "-t", str(self._holders[index].pid), "-n", "-u"]

    def on(self, index: int, *command: str) -> str:
        return _run(*self.enter(index), *command)

    # --- what happens to the links ---------------------------------------------------------

    def plug(self, name: str) -> None:
        wire = WIRES[name]
        for index, interface in enumerate(wire.interfaces):
            self.on(index, "ip", "link", "set", interface, "up")
            self.on(index, "ip", "addr", "add", wire.addresses[index], "dev", interface)
            if wire.routed is not None:
                self.on(index, "ip", "route", "add", wire.routed, "dev", interface)
            if wire.rate is not None:
                self.on(
                    index,
                    *("tc", "qdisc", "replace", "dev", interface, "root", "tbf"),
                    *("rate", wire.rate, "burst", "32kbit", "latency", "400ms"),
                )
        self._down.discard(name)

    def unplug(self, name: str) -> None:
        for index, interface in enumerate(WIRES[name].interfaces):
            self.on(index, "ip", "addr", "flush", "dev", interface)
            self.on(index, "ip", "link", "set", interface, "down")
        self._down.add(name)

    def silence(
        self, *names: str, ports: Sequence[int] = (), at: Sequence[int] = (0, 1)
    ) -> None:
        """Nothing arrives over these links from now on (at these machines); with `ports`,
        nothing to or from those, and no datagram: the ranks' own connections go on, as RDMA
        does when exo's connections fail"""
        which = [""]
        if ports:
            wanted = f"{{ {', '.join(map(str, ports))} }}"
            which = [f"tcp dport {wanted}", f"tcp sport {wanted}", "meta l4proto udp"]
        for index in at:
            rules = "".join(
                f"add rule inet silence arriving iifname {WIRES[name].interfaces[index]} "
                f"{what} drop\n"
                for name in names
                for what in which
            )
            self._rules(
                index,
                "add table inet silence\n"
                "add chain inet silence arriving "
                "{ type filter hook input priority -10; }\n" + rules,
            )

    def restore(self) -> None:
        """Every link that was silenced carries again"""
        for index in range(self.SIZE):
            with contextlib.suppress(MachinesError):
                self.on(index, "nft", "delete", "table", "inet", "silence")

    def stop_discovery(self) -> None:
        """No datagram arrives at either machine any more, over any link"""
        for index in range(self.SIZE):
            self._rules(
                index,
                "add table inet undiscovered\n"
                "add chain inet undiscovered arriving "
                "{ type filter hook input priority -20; }\n"
                "add rule inet undiscovered arriving meta l4proto udp drop\n",
            )

    def slow(self, name: str, delay_ms: int, rate: str = "10gbit") -> None:
        for index, interface in enumerate(WIRES[name].interfaces):
            self.on(
                index,
                *("tc", "qdisc", "replace", "dev", interface, "root", "netem"),
                *("delay", f"{delay_ms}ms", "rate", rate),
            )

    def deny_local_network(self, index: int, ports: Sequence[int]) -> None:
        """What macOS does to a background process that calls these ports of others"""
        local = [
            wire.interfaces[index] for wire in WIRES.values() if wire.routed is None
        ]
        interfaces = f"{{ {', '.join(local)} }}"
        wanted = f"{{ {', '.join(map(str, ports))} }}"
        self._rules(
            index,
            "add table inet denied\n"
            "add chain inet denied leaving { type filter hook output priority -10; }\n"
            f"add rule inet denied leaving oifname {interfaces} tcp dport {wanted} "
            "tcp flags & (syn|ack) == syn reject with icmpx type host-unreachable\n"
            f"add rule inet denied leaving oifname {interfaces} tcp dport {wanted} drop\n"
            f"add rule inet denied leaving oifname {interfaces} udp dport 1-65535 drop\n",
        )
        for port in ports:
            for interface in local:
                self.on(
                    index,
                    *("ss", "-K", "dport", "=", str(port), "and"),
                    f"dev = {interface}",
                )

    def _rules(self, index: int, rules: str) -> None:
        done = subprocess.run(
            [*self.enter(index), "nft", "-f", "-"],
            input=rules.encode(),
            capture_output=True,
            check=False,
        )
        if done.returncode:
            raise MachinesError(done.stderr.decode())


def _namespace(pid: int) -> str | None:
    try:
        return str(Path(f"/proc/{pid}/ns/net").readlink())
    except OSError:
        return None


def _run(*command: str) -> str:
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode:
        raise MachinesError(f"{' '.join(command)}: {done.stderr.strip()}")
    return done.stdout
