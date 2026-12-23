"""Run parameters shared by the CLI and the controller."""

import math
from dataclasses import dataclass, fields

from .algorithms import STRATEGIES


@dataclass(frozen=True, slots=True)
class RunConfig:
    nodes: int = 101
    loss: float = 0.0
    down: int = 0
    fanout: int = 3
    interval_ms: float = 100.0
    group_size: int = 10
    delay_ms: float = 0.0
    seconds: float = 3.0
    repeat: int = 1
    seed: int = 42
    groups: str = "native"
    algorithms: tuple[str, ...] = tuple(STRATEGIES)
    step_ms: float = 25.0
    retries: int = 2
    registration_timeout: float = 30.0
    control_timeout: float = 5.0

    def validate(self) -> None:
        for name in ("nodes", "down", "fanout", "group_size", "repeat", "seed", "retries"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"--{name.replace('_', '-')} must be an integer")
        for name in ("loss", "interval_ms", "delay_ms", "seconds", "step_ms", "registration_timeout", "control_timeout"):
            value = getattr(self, name)
            if type(value) not in (float, int) or not math.isfinite(value):
                raise ValueError(f"--{name.replace('_', '-')} must be finite")
        if self.nodes < 2:
            raise ValueError("--nodes must be at least 2")
        if not 0 <= self.down <= self.nodes - 2:
            raise ValueError("--down must be between 0 and nodes - 2")
        if not 1 <= self.fanout < self.nodes:
            raise ValueError("--fanout must be between 1 and nodes - 1")
        if not 0 <= self.loss <= 1:
            raise ValueError("--loss must be between 0 and 1")
        if self.delay_ms < 0 or self.retries < 0:
            raise ValueError("--delay-ms and --retries must be nonnegative")
        for name in ("group_size", "interval_ms", "seconds", "repeat", "step_ms", "registration_timeout", "control_timeout"):
            if getattr(self, name) <= 0:
                raise ValueError(f"--{name.replace('_', '-')} must be positive")
        if not math.isfinite(self.seconds * 1000):
            raise ValueError("--seconds must be representable in milliseconds")
        if self.groups not in ("native", "emulated"):
            raise ValueError("--groups must be native or emulated")
        if not self.algorithms or any(type(name) is not str or name not in STRATEGIES for name in self.algorithms):
            raise ValueError("--algorithms must contain known strategy names")
        if len(set(self.algorithms)) != len(self.algorithms):
            raise ValueError("--algorithms must not contain duplicates")

    @classmethod
    def from_message(cls, values: dict) -> "RunConfig":
        if not isinstance(values, dict):
            raise ValueError("expected an experiment configuration object")
        allowed = {field.name for field in fields(cls)}
        if unknown := values.keys() - allowed:
            raise ValueError(f"unknown configuration fields: {', '.join(sorted(unknown))}")
        if "algorithms" in values:
            if not isinstance(values["algorithms"], (list, tuple)):
                raise ValueError("expected a list of algorithms")
            values = {**values, "algorithms": tuple(values["algorithms"])}
        config = cls(**values)
        config.validate()
        return config
