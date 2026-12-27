from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.database import get_db
from app.dependencies import get_current_user, require_role
from app.models.user import User, UserRole
from app.demo_runtime import (
    calculate_compliance_score,
    get_graph,
    get_overview,
    list_documents,
    list_findings,
    reset_runtime,
)
from app.models.document import Document
from app.models.finding import Finding
from app.config import settings

router = APIRouter()


async def _overview_with_database(db: AsyncSession | None) -> dict:
    overview = get_overview()
    if db is not None:
        try:
            documents = list((await db.execute(select(Document))).scalars().all())
            findings = list((await db.execute(
                select(Finding).options(selectinload(Finding.conflict))
            )).scalars().all())
            runtime_ids = {str(item["id"]) for item in list_documents()}
            persisted_not_runtime = [item for item in documents if str(item.id) not in runtime_ids]
            runtime_findings = list_findings()
            runtime_finding_ids = {str(item.get("id")) for item in runtime_findings}
            persisted_findings = [item for item in findings if str(item.id) not in runtime_finding_ids]
            combined_findings = runtime_findings + persisted_findings

            overview["kpis"]["total_documents"] += len(persisted_not_runtime)
            overview["kpis"]["total_obligations"] += sum(int((item.metadata_json or {}).get("obligations_extracted", 0)) for item in persisted_not_runtime)
            overview["kpis"]["total_conflicts"] = sum(
                1 for item in combined_findings if _value(item, "finding_type") == "CONFLICT"
            )
            priorities = {priority: 0 for priority in ("CRITICAL", "HIGH", "MEDIUM", "LOW")}
            areas = {name: 0 for name in (
                "Cybersecurity", "Data Protection", "Contracts", "Vendor Compliance",
                "IT Policies", "Regulatory Changes",
            )}
            for finding in combined_findings:
                priority = _value(finding, "priority")
                if priority in priorities:
                    priorities[priority] += 1
                domain = _value(finding, "legal_domain")
                area = {
                    "CYBERSECURITY": "Cybersecurity",
                    "DATA_PROTECTION": "Data Protection",
                    "TECH_CONTRACTS": "Contracts",
                    "VENDOR_COMPLIANCE": "Vendor Compliance",
                    "IT_POLICIES": "IT Policies",
                    "REGULATORY_CHANGES": "Regulatory Changes",
                }.get(domain)
                if area:
                    areas[area] += 1
            overview["kpis"]["high_risk_count"] = priorities["CRITICAL"] + priorities["HIGH"]
            overview["kpis"]["overall_compliance_score"] = calculate_compliance_score(
                combined_findings,
                overview["kpis"]["total_documents"],
            )
            overview["risk_distribution"] = priorities
            overview["compliance_areas"] = areas
            overview["priority_findings"] = sorted(
                combined_findings,
                key=lambda item: float(_value(item, "risk_score") or 0),
                reverse=True,
            )[:6]
        except Exception:
            import logging
            logging.getLogger(__name__).exception("Dashboard database aggregation failed")
    return overview


def _value(item: dict | Finding, key: str):
    value = item.get(key) if isinstance(item, dict) else getattr(item, key, None)
    return value.value if hasattr(value, "value") else value


@router.get("/overview")
async def get_overview_endpoint(db: AsyncSession = Depends(get_db), _user: User = Depends(get_current_user)):
    return await _overview_with_database(db)


@router.get("/kpis")
async def get_kpis(db: AsyncSession = Depends(get_db), _user: User = Depends(get_current_user)):
    return (await _overview_with_database(db))["kpis"]


@router.get("/compliance-areas")
async def get_compliance_areas(db: AsyncSession = Depends(get_db), _user: User = Depends(get_current_user)):
    return (await _overview_with_database(db))["compliance_areas"]


@router.get("/risk-distribution")
async def get_risk_distribution(db: AsyncSession = Depends(get_db), _user: User = Depends(get_current_user)):
    return (await _overview_with_database(db))["risk_distribution"]


@router.get("/conflict-overview")
async def get_conflict_overview(db: AsyncSession = Depends(get_db), _user: User = Depends(get_current_user)):
    return (await _overview_with_database(db))["conflict_overview"]


@router.get("/recent-activity")
@router.get("/activity")
async def get_recent_activity(db: AsyncSession = Depends(get_db), _user: User = Depends(get_current_user)):
    return (await _overview_with_database(db))["recent_activity"]


@router.get("/priority-findings")
async def get_priority_findings(db: AsyncSession = Depends(get_db), _user: User = Depends(get_current_user)):
    return (await _overview_with_database(db))["priority_findings"]


@router.post("/demo/reset")
async def reset_demo_workspace(_admin: User = Depends(require_role(UserRole.ADMIN))):
    if not settings.demo_mode_enabled:
        raise HTTPException(status_code=404, detail="Demo workspace is disabled.")
    reset_runtime()
    return {"status": "reset", "message": "The seeded demo workspace has been restored."}
