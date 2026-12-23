"""Socket-independent dissemination strategies."""

import ipaddress
import random
from dataclasses import dataclass

from ..transport import Address, DATA, QUERY


@dataclass(frozen=True, slots=True)
class Group:
    ip: str
    members: tuple[Address, ...]


def multicast_groups(receivers: tuple[Address, ...], group_size: int) -> tuple[Group, ...]:
    first = int(ipaddress.IPv4Address("239.192.0.1"))
    return tuple(
        Group(str(ipaddress.IPv4Address(first + index)), receivers[offset:offset + group_size])
        for index, offset in enumerate(range(0, len(receivers), group_size))
    )


@dataclass(frozen=True, slots=True)
class Action:
    target: Address | Group
    kind: bytes


@dataclass(slots=True)
class State:
    node_id: int
    informed: bool
    receivers: tuple[Address, ...]
    neighbors: tuple[Address, ...]
    fanout: int
    rng: random.Random
    groups: tuple[Group, ...] = ()

    @property
    def is_source(self) -> bool:
        return self.node_id == 0

    def sample_neighbors(self, kind: bytes) -> list[Action]:
        return [Action(peer, kind) for peer in self.rng.sample(self.neighbors, self.fanout)]


class Strategy:
    group_kind: str | None = None
    group_fallback = False

    def on_start(self, state: State) -> list[Action]:
        return []

    def on_tick(self, state: State) -> list[Action]:
        return []

    def on_message(self, state: State, message: bytes, sender: Address) -> list[Action]:
        return []


class Singlecast(Strategy):
    def on_start(self, state: State) -> list[Action]:
        return [Action(receiver, DATA) for receiver in state.receivers] if state.is_source else []


class GroupSend(Strategy):
    def on_start(self, state: State) -> list[Action]:
        return [Action(group, DATA) for group in state.groups] if state.is_source else []


class Multicast(GroupSend):
    group_kind = "multicast"


class Broadcast(GroupSend):
    group_kind = "broadcast"


class Push(Strategy):
    def on_tick(self, state: State) -> list[Action]:
        return state.sample_neighbors(DATA) if state.informed else []


class Pull(Strategy):
    def on_tick(self, state: State) -> list[Action]:
        return [] if state.informed else state.sample_neighbors(QUERY)

    def on_message(self, state: State, message: bytes, sender: Address) -> list[Action]:
        return [Action(sender, DATA)] if message == QUERY and state.informed else []


class PushPull(Pull):
    def on_tick(self, state: State) -> list[Action]:
        return state.sample_neighbors(DATA if state.informed else QUERY)


class BroadcastPull(Broadcast, Pull):
    group_fallback = True


STRATEGIES: dict[str, type[Strategy]] = {
    "singlecast": Singlecast,
    "multicast": Multicast,
    "broadcast": Broadcast,
    "push": Push,
    "pull": Pull,
    "push_pull": PushPull,
    "broadcast_pull": BroadcastPull,
}
