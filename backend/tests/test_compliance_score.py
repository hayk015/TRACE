"""Unit tests for the dashboard overall compliance score calculation."""

from enum import Enum
import math
from types import SimpleNamespace

import pytest

from app.api.dashboard import _overview_with_database
from app.config import settings
from app.demo_runtime import (
    DEMO_DOCUMENTS,
    DEMO_FINDINGS,
    calculate_compliance_score,
    get_overview,
    reset_runtime,
    update_runtime_finding_status,
)


class _Status(str, Enum):
    DETECTED = "DETECTED"
    RESOLVED = "RESOLVED"
    DISMISSED = "DISMISSED"


class _Priority(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


def test_seeded_demo_compliance_score():
    # 4 seeded findings (88 + 76 + 72 + 64 = 300) across 12 seeded docs -> 100 - 25 = 75.0
    score = calculate_compliance_score(DEMO_FINDINGS, len(DEMO_DOCUMENTS))
    assert score == 75.0


def test_empty_and_inactive_datasets_return_100():
    assert calculate_compliance_score([], 0) == 100.0
    assert calculate_compliance_score(None, 0) == 100.0
    assert calculate_compliance_score(
        [
            {"status": "RESOLVED", "priority": "CRITICAL", "risk_score": 95},
            {"status": "DISMISSED", "priority": "HIGH", "risk_score": 80},
        ],
        total_documents=2,
    ) == 100.0


def test_missing_invalid_and_non_finite_risk_scores_fall_back_safely():
    findings = [
        {"status": "DETECTED", "priority": "CRITICAL", "risk_score": None},
        {"status": "DETECTED", "priority": "HIGH", "risk_score": float("nan")},
        {"status": "DETECTED", "priority": "MEDIUM", "risk_score": float("inf")},
        {"status": "DETECTED", "priority": "LOW", "risk_score": "not-a-number"},
        {"status": "DETECTED", "priority": "UNKNOWN", "risk_score": None},
    ]
    # Fallbacks: 85 + 70 + 50 + 25 + 0 = 230 across 5 findings -> 100 - 46 = 54.0
    score = calculate_compliance_score(findings, total_documents=5)
    assert math.isfinite(score)
    assert score == 54.0


def test_bounds_and_division_by_zero_safety():
    # Zero/negative/invalid document counts fall back to len(active_findings)
    high = [{"status": "DETECTED", "priority": "CRITICAL", "risk_score": 150.0}]
    assert calculate_compliance_score(high, total_documents=0) == 0.0
    assert calculate_compliance_score(high, total_documents=-5) == 0.0
    assert calculate_compliance_score(high, total_documents=None) == 0.0

    low = [{"status": "DETECTED", "priority": "LOW", "risk_score": -20.0}]
    assert calculate_compliance_score(low, total_documents=0) == 100.0


def test_resolving_finding_improves_score_and_new_finding_lowers_score(monkeypatch):
    monkeypatch.setattr(settings, "DEMO_MODE", True)
    monkeypatch.setattr(settings, "SECRET_KEY", "score-test-secret-key-32-chars-min")
    monkeypatch.setattr(settings, "DEMO_LOGIN_PASSWORD", "score-test-password-2026")
    reset_runtime()
    baseline = get_overview()["kpis"]["overall_compliance_score"]
    assert baseline == 75.0

    update_runtime_finding_status("FIND-1024", "RESOLVED")
    after_resolve = get_overview()["kpis"]["overall_compliance_score"]
    # (300 - 88) / 12 = 17.666... -> 82.3
    assert after_resolve == 82.3
    assert after_resolve > baseline

    reset_runtime()
    # Adding a new medium-risk finding (52) on a new doc (13th) strictly lowers score
    with_new_finding = calculate_compliance_score(
        DEMO_FINDINGS + [{"status": "DETECTED", "priority": "MEDIUM", "risk_score": 52.0}],
        total_documents=len(DEMO_DOCUMENTS) + 1,
    )
    assert with_new_finding < baseline
    assert with_new_finding == 72.9


def test_orm_objects_with_enums_match_dict_calculation():
    orm_findings = [
        SimpleNamespace(status=_Status.DETECTED, priority=_Priority.CRITICAL, risk_score=88.0),
        SimpleNamespace(status=_Status.DETECTED, priority=_Priority.HIGH, risk_score=76.0),
        SimpleNamespace(status=_Status.RESOLVED, priority=_Priority.HIGH, risk_score=72.0),
    ]
    dict_findings = [
        {"status": "DETECTED", "priority": "CRITICAL", "risk_score": 88.0},
        {"status": "DETECTED", "priority": "HIGH", "risk_score": 76.0},
        {"status": "RESOLVED", "priority": "HIGH", "risk_score": 72.0},
    ]
    assert calculate_compliance_score(orm_findings, 4) == calculate_compliance_score(dict_findings, 4)
    assert calculate_compliance_score(orm_findings, 4) == 59.0


def test_non_demo_mode_overview_includes_compliance_score(monkeypatch):
    try:
        monkeypatch.setattr(settings, "DEMO_MODE", False)
        reset_runtime()
        overview = get_overview()
        assert overview["kpis"]["overall_compliance_score"] == 100.0
    finally:
        monkeypatch.undo()
        reset_runtime()


@pytest.mark.asyncio
async def test_overview_with_database_recalculates_compliance_score(monkeypatch):
    try:
        monkeypatch.setattr(settings, "DEMO_MODE", False)
        reset_runtime()

        persisted_docs = [
            SimpleNamespace(id="doc-1", metadata_json={"obligations_extracted": 2}),
            SimpleNamespace(id="doc-2", metadata_json={"obligations_extracted": 1}),
        ]
        persisted_findings = [
            SimpleNamespace(
                id="f-1",
                finding_type="CONFLICT",
                priority=_Priority.CRITICAL,
                status=_Status.DETECTED,
                legal_domain="CYBERSECURITY",
                risk_score=90.0,
            ),
            SimpleNamespace(
                id="f-2",
                finding_type="GAP",
                priority=_Priority.HIGH,
                status=_Status.RESOLVED,
                legal_domain="DATA_PROTECTION",
                risk_score=70.0,
            ),
        ]

        class _FakeResult:
            def __init__(self, rows):
                self._rows = rows

            def scalars(self):
                return self

            def all(self):
                return self._rows

        class _FakeSession:
            def __init__(self):
                self._calls = 0

            async def execute(self, *_args, **_kwargs):
                self._calls += 1
                return _FakeResult(persisted_docs if self._calls == 1 else persisted_findings)

        overview = await _overview_with_database(_FakeSession())
        # 1 active finding (risk 90.0) across 2 persisted documents -> 100 - 45.0 = 55.0
        assert overview["kpis"]["total_documents"] == 2
        assert overview["kpis"]["overall_compliance_score"] == 55.0
    finally:
        monkeypatch.undo()
        reset_runtime()
