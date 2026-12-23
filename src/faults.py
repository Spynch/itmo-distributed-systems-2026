"""Reproducible, separate random streams for the experiment."""

import random


def disabled_nodes(nodes: int, down: int, seed: int) -> list[int]:
    return sorted(random.Random(f"{seed}:down").sample(range(1, nodes), down))


def algorithm_order(algorithms: tuple[str, ...], seed: int) -> list[str]:
    order = list(algorithms)
    random.Random(f"{seed}:order").shuffle(order)
    return order


def neighbor_rng(seed: int, node_id: int) -> random.Random:
    return random.Random(f"{seed}:neighbors:{node_id}")


def loss_rng(seed: int, node_id: int) -> random.Random:
    return random.Random(f"{seed}:loss:{node_id}")
