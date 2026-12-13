"""Serializable results for the static checks."""

import json
from dataclasses import asdict, dataclass, field
from enum import Enum


class Severity(str, Enum):
    P0_CRITICAL = "P0_CRITICAL"
    P1_HIGH = "P1_HIGH"
    P2_INFO = "P2_INFO"


@dataclass
class Finding:
    code: str
    severity: Severity
    message: str
    line: int
    kernel: str
    path: str = ""
    counterexample: dict[str, int | str | bool] = field(default_factory=dict)
    tracks: list[str] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


@dataclass
class KernelReport:
    kernel: str
    path: str = ""
    findings: list[Finding] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


@dataclass
class AuditReport:
    findings: list[Finding] = field(default_factory=list)
    files_scanned: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    base: str = ""
    files_unsupported: dict[str, int] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)
