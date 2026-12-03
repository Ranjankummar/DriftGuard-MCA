"""Phase 7: approval workflow — no automatic replacement, history kept, rollback possible."""
import pytest

from app.ml.model_lifecycle import ACTIVE, ARCHIVED, CANDIDATE, REJECTED, LifecycleError, ModelRegistry


@pytest.fixture
def reg():
    r = ModelRegistry("credit")
    r.register_initial("v1")
    return r


def test_initial_version_is_active(reg):
    assert reg.active.version_id == "v1" and reg.active.version_number == 1
    with pytest.raises(LifecycleError):
        reg.register_initial("again")


def test_candidate_does_not_replace_anything(reg):
    c = reg.register_candidate("v2", "Recommend Replacement")
    assert c.status == CANDIDATE and reg.active.version_id == "v1" and c.parent_version_id == "v1"


def test_approval_requires_explicit_confirmation_and_approver(reg):
    reg.register_candidate("v2", "Recommend Replacement")
    with pytest.raises(LifecycleError, match="confirmation"):
        reg.approve("v2", "Ranjan")
    with pytest.raises(LifecycleError, match="approver"):
        reg.approve("v2", "  ", confirm=True)
    assert reg.active.version_id == "v1"


def test_approval_archives_old_model(reg):
    reg.register_candidate("v2", "Recommend Replacement")
    reg.approve("v2", "Ranjan", confirm=True)
    assert reg.active.version_id == "v2" and reg.active.approved_by == "Ranjan"
    assert reg.get("v1").status == ARCHIVED                       # kept, not deleted
    assert [e["action"] for e in reg.audit_log][-2:] == ["archived", "approved"]


def test_approving_against_advice_needs_reason(reg):
    reg.register_candidate("v2", "Do Not Replace")
    with pytest.raises(LifecycleError, match="override reason"):
        reg.approve("v2", "Ranjan", confirm=True)
    reg.approve("v2", "Ranjan", confirm=True, override_reason="Business deadline; reviewed manually")
    assert reg.active.override_reason.startswith("Business")
    assert reg.audit_log[-1]["override"] is True


def test_reject_and_no_reuse(reg):
    reg.register_candidate("v2", "Inconclusive")
    reg.reject("v2", "Ranjan", "Not convincing")
    assert reg.get("v2").status == REJECTED and reg.active.version_id == "v1"
    with pytest.raises(LifecycleError):
        reg.approve("v2", "Ranjan", confirm=True, override_reason="x")


def test_rollback(reg):
    reg.register_candidate("v2", "Recommend Replacement")
    reg.approve("v2", "Ranjan", confirm=True)
    with pytest.raises(LifecycleError, match="reason"):
        reg.rollback("v1", "Ranjan", "")
    reg.rollback("v1", "Ranjan", "Old situation returned")
    assert reg.active.version_id == "v1" and reg.get("v2").status == ARCHIVED
    assert sum(v.status == ACTIVE for v in reg.versions) == 1


def test_invalid_transitions(reg):
    with pytest.raises(LifecycleError):
        reg.rollback("v1", "Ranjan", "already active")
    with pytest.raises(LifecycleError):
        reg.get("missing")


def test_exactly_one_active_through_many_steps(reg):
    for i in range(2, 7):
        reg.register_candidate(f"v{i}", "Recommend Replacement")
        reg.approve(f"v{i}", "Ranjan", confirm=True)
        assert sum(v.status == ACTIVE for v in reg.versions) == 1
    assert [v.version_number for v in reg.versions] == [1, 2, 3, 4, 5, 6]


def test_candidate_needs_active_model():
    with pytest.raises(LifecycleError):
        ModelRegistry("x").register_candidate("v1", "Recommend Replacement")
