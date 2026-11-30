"""Data exchanged by the runner and parser adapters."""
from dataclasses import dataclass

DEVICES = ("cpu", "cuda", "auto")


class BackendError(RuntimeError):
    pass


@dataclass(frozen=True)
class ParseOptions:
    timeout: float = 1800
    threads: int = 4
    formula: bool = True
    table_structure: bool = False
    device: str = "cpu"

    def __post_init__(self):
        if self.device not in DEVICES:
            raise ValueError(f"Unsupported parser device: {self.device}")


@dataclass(frozen=True)
class BackendInfo:
    available: bool
    version: str | None
    models: str | None
    reason: str | None = None
    device: str | None = "cpu"
    runtime: dict | None = None
