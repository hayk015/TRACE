from __future__ import annotations

from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.database import get_db
from app.dependencies import get_current_user, require_role
from app.models.user import User, UserRole
from app.demo_runtime import get_proof, list_findings as list_runtime_findings, update_runtime_finding_status
from app.models.finding import Finding, FindingStatus, FindingType
from app.schemas.finding import FindingListResponse, FindingResponse, ProofBundle

router = APIRouter()


@router.get("", response_model=FindingListResponse)
async def list_findings(
    skip: int = 0, limit: int = 20,
    status: Optional[FindingStatus] = None,
    finding_type: Optional[FindingType] = None,
    db: Optional[AsyncSession] = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    runtime_items = list_runtime_findings()
    db_items: list[Finding] = []
    if db is not None:
        try:
            query = select(Finding).order_by(Finding.created_at.desc())
            if status:
                query = query.where(Finding.status == status)
            if finding_type:
                query = query.where(Finding.finding_type == finding_type)
            result = await db.execute(query)
            db_items = list(result.scalars().all())
        except Exception:
            db_items = []
    merged: list[dict | Finding] = []
    seen: set[str] = set()
    seen_titles: set[str] = set()
    for item in runtime_items + db_items:
        item_id = str(item.id) if isinstance(item, Finding) else str(item["id"])
        item_title = item.title if isinstance(item, Finding) else item["title"]
        if item_id in seen or item_title in seen_titles:
            continue
        seen.add(item_id)
        seen_titles.add(item_title)
        if status and not isinstance(item, Finding) and item["status"] != status.value:
            continue
        if finding_type and not isinstance(item, Finding) and item["finding_type"] != finding_type.value:
            continue
        merged.append(item)
    return {"items": merged[skip:skip + limit], "total": len(merged)}


@router.get("/{id}")
async def get_finding(id: str, db: Optional[AsyncSession] = Depends(get_db), _user: User = Depends(get_current_user)):
    runtime_proof = get_proof(id)
    if runtime_proof:
        return runtime_proof
    finding = None
    if db is not None:
        try:
            uuid_value = UUID(id)
            query = select(Finding).options(
                selectinload(Finding.conflict), selectinload(Finding.evidence), selectinload(Finding.reasoning_traces),
                selectinload(Finding.verification_results), selectinload(Finding.authority_mechanism),
                selectinload(Finding.actions), selectinload(Finding.risk_assessment),
            ).where(Finding.id == uuid_value)
            result = await db.execute(query)
            finding = result.scalar_one_or_none()
        except Exception:
            finding = None
    if not finding:
        raise HTTPException(status_code=404, detail="Finding not found")
    return finding


@router.patch("/{id}/status", response_model=FindingResponse)
async def update_finding_status(
    id: str,
    status: FindingStatus,
    db: Optional[AsyncSession] = Depends(get_db),
    _user: User = Depends(require_role(UserRole.ANALYST)),
):
    runtime_finding = update_runtime_finding_status(id, status.value)
    if runtime_finding:
        return runtime_finding
    finding = None
    if db is not None:
        try:
            finding = await db.get(Finding, UUID(id))
            if finding:
                finding.status = status
                await db.commit()
                await db.refresh(finding)
                return finding
        except Exception:
            finding = None
    if not finding:
        raise HTTPException(status_code=404, detail="Finding not found")
    return finding
