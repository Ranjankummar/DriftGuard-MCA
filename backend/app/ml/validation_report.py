"""
A common, explainable format for every validation result.

Each problem found is a `ValidationIssue` with:
    code     - stable machine-readable id (used by tests and the UI)
    severity - "error"   : analysis cannot run (or would be wrong)
               "warning" : analysis can run, but the user must know
               "info"    : useful observation, no action needed
    message  - plain-English explanation for the user
    column   - the column concerned, if any
    details  - numbers behind the message (counts, percentages, examples)

A `ValidationReport` collects issues; it is valid when there are no errors.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Severity = Literal["error", "warning", "info"]


@dataclass
class ValidationIssue:
    code: str
    severity: Severity
    message: str
    column: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationReport:
    subject: str                                  # e.g. "model", "reference dataset"
    issues: list[ValidationIssue] = field(default_factory=list)
    facts: dict[str, Any] = field(default_factory=dict)   # neutral information (row counts etc.)

    def add(self, code: str, severity: Severity, message: str,
            column: str | None = None, **details: Any) -> None:
        self.issues.append(ValidationIssue(code, severity, message, column, details))

    def extend(self, other: "ValidationReport") -> None:
        self.issues.extend(other.issues)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def is_valid(self) -> bool:
        return not self.errors

    @property
    def status(self) -> str:
        if self.errors:
            return "invalid"
        return "valid_with_warnings" if self.warnings else "valid"

    def codes(self) -> set[str]:
        return {i.code for i in self.issues}

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "status": self.status,
            "is_valid": self.is_valid,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "facts": self.facts,
            "issues": [asdict(i) for i in self.issues],
        }


class ValidationFailed(Exception):
    """Raised when an input is so broken that no report can be built (e.g. unreadable file)."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message
