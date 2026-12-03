"""
Model versions and the human approval workflow.

States of a model version:

    candidate ──approve──▶ active ──(replaced)──▶ archived ──rollback──▶ active
        │
        └──reject──▶ rejected

Rules (each enforced and tested):
  * Exactly one ACTIVE version per model at any time.
  * A candidate becomes active ONLY through `approve(...)` with `confirm=True`, a named
    approver and the comparison result. Nothing in DriftGuard calls this automatically.
  * Approving against the comparison's advice (decision != "Recommend Replacement")
    requires a written `override_reason`, which is recorded.
  * The previous active version is ARCHIVED, never deleted, so it stays available.
  * `rollback` re-activates an archived version.
  * Every transition is appended to an audit log.

This module holds the rules; Phase 8 stores the same records in SQLite.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

CANDIDATE, ACTIVE, ARCHIVED, REJECTED = "candidate", "active", "archived", "rejected"
ALLOWED = {
    CANDIDATE: {ACTIVE, REJECTED},
    ACTIVE: {ARCHIVED},
    ARCHIVED: {ACTIVE},
    REJECTED: set(),
}


class LifecycleError(Exception):
    """An invalid state change was requested; the message is safe to show to users."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class ModelVersion:
    version_id: str
    model_name: str
    version_number: int
    status: str
    parent_version_id: str | None = None
    created_at: str = field(default_factory=_now)
    approved_at: str | None = None
    approved_by: str | None = None
    override_reason: str | None = None
    comparison_decision: str | None = None
    notes: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def check_transition(current: str, target: str) -> None:
    if target not in ALLOWED.get(current, set()):
        raise LifecycleError(f"A '{current}' model version cannot become '{target}'.")


@dataclass
class ModelRegistry:
    """In-memory registry for one model family (Phase 8 persists the same data)."""
    model_name: str
    versions: list[ModelVersion] = field(default_factory=list)
    audit_log: list[dict] = field(default_factory=list)

    # ------------------------------------------------------------------ queries
    def get(self, version_id: str) -> ModelVersion:
        for v in self.versions:
            if v.version_id == version_id:
                return v
        raise LifecycleError(f"Unknown model version '{version_id}'.")

    @property
    def active(self) -> ModelVersion | None:
        act = [v for v in self.versions if v.status == ACTIVE]
        return act[0] if act else None

    def _log(self, action: str, version: ModelVersion, actor: str | None, **details) -> None:
        self.audit_log.append({"time": _now(), "action": action, "version_id": version.version_id,
                               "version_number": version.version_number, "actor": actor, **details})

    def _next_number(self) -> int:
        return max((v.version_number for v in self.versions), default=0) + 1

    # ------------------------------------------------------------------ actions
    def register_initial(self, version_id: str, notes: str | None = None) -> ModelVersion:
        """The first uploaded model becomes active directly (there is nothing to compare with)."""
        if self.versions:
            raise LifecycleError("This model already has versions; register a candidate instead.")
        v = ModelVersion(version_id, self.model_name, 1, ACTIVE, notes=notes, approved_at=_now(),
                         approved_by="initial upload")
        self.versions.append(v)
        self._log("registered_initial", v, "system")
        return v

    def register_candidate(self, version_id: str, comparison_decision: str, notes: str | None = None) -> ModelVersion:
        if self.active is None:
            raise LifecycleError("There is no active model to compare a candidate with.")
        v = ModelVersion(version_id, self.model_name, self._next_number(), CANDIDATE,
                         parent_version_id=self.active.version_id, comparison_decision=comparison_decision,
                         notes=notes)
        self.versions.append(v)
        self._log("registered_candidate", v, "system", comparison_decision=comparison_decision)
        return v

    def approve(self, version_id: str, approver: str, confirm: bool = False,
                override_reason: str | None = None) -> ModelVersion:
        cand = self.get(version_id)
        check_transition(cand.status, ACTIVE)
        if not confirm:
            raise LifecycleError("Replacing the active model requires explicit confirmation (confirm=True).")
        if not approver or not approver.strip():
            raise LifecycleError("The approver's name is required.")
        advised = cand.comparison_decision == "Recommend Replacement"
        if not advised and not (override_reason and override_reason.strip()):
            raise LifecycleError(f"The comparison decision was '{cand.comparison_decision}'. Approving anyway "
                                 "requires a written override reason.")
        old = self.active
        if old is not None:
            check_transition(old.status, ARCHIVED)
            old.status = ARCHIVED
            self._log("archived", old, approver, replaced_by=cand.version_id)
        cand.status = ACTIVE
        cand.approved_at, cand.approved_by = _now(), approver.strip()
        cand.override_reason = override_reason.strip() if override_reason else None
        self._log("approved", cand, approver, override=not advised, override_reason=cand.override_reason)
        return cand

    def reject(self, version_id: str, actor: str, reason: str | None = None) -> ModelVersion:
        cand = self.get(version_id)
        check_transition(cand.status, REJECTED)
        cand.status = REJECTED
        cand.notes = reason or cand.notes
        self._log("rejected", cand, actor, reason=reason)
        return cand

    def rollback(self, version_id: str, actor: str, reason: str) -> ModelVersion:
        target = self.get(version_id)
        check_transition(target.status, ACTIVE)
        if not reason or not reason.strip():
            raise LifecycleError("A reason is required for rollback.")
        current = self.active
        if current is not None:
            current.status = ARCHIVED
            self._log("archived", current, actor, replaced_by=target.version_id, rollback=True)
        target.status = ACTIVE
        self._log("rolled_back_to", target, actor, reason=reason.strip())
        return target
