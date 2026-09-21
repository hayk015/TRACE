from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.demo_runtime import get_graph, get_overview, list_documents, list_findings, reset_runtime
from app.models.document import Document
from app.models.finding import Finding

router = APIRouter()


async def _overview_with_database(db: AsyncSession | None) -> dict:
    overview = get_overview()
    if db is not None:
        try:
            documents = list((await db.execute(select(Document))).scalars().all())
            runtime_ids = {str(item["id"]) for item in list_documents()}
            persisted_not_runtime = [item for item in documents if str(item.id) not in runtime_ids]
            overview["kpis"]["total_documents"] += len(persisted_not_runtime)
            overview["kpis"]["total_obligations"] += sum(int((item.metadata_json or {}).get("obligations_extracted", 0)) for item in persisted_not_runtime)
        except Exception:
            pass
    return overview


@router.get("/overview")
async def get_overview_endpoint(db: AsyncSession = Depends(get_db)):
    return await _overview_with_database(db)


@router.get("/kpis")
async def get_kpis(db: AsyncSession = Depends(get_db)):
    return (await _overview_with_database(db))["kpis"]


@router.get("/compliance-areas")
async def get_compliance_areas(db: AsyncSession = Depends(get_db)):
    return (await _overview_with_database(db))["compliance_areas"]


@router.get("/risk-distribution")
async def get_risk_distribution(db: AsyncSession = Depends(get_db)):
    return (await _overview_with_database(db))["risk_distribution"]


@router.get("/conflict-overview")
async def get_conflict_overview(db: AsyncSession = Depends(get_db)):
    return (await _overview_with_database(db))["conflict_overview"]


@router.get("/recent-activity")
@router.get("/activity")
async def get_recent_activity(db: AsyncSession = Depends(get_db)):
    return (await _overview_with_database(db))["recent_activity"]


@router.get("/priority-findings")
async def get_priority_findings(db: AsyncSession = Depends(get_db)):
    return (await _overview_with_database(db))["priority_findings"]


@router.post("/demo/reset")
async def reset_demo_workspace():
    reset_runtime()
    return {"status": "reset", "message": "The seeded demo workspace has been restored."}
