from pydantic import BaseModel, ConfigDict
from typing import Optional, List
from uuid import UUID
from datetime import date, datetime
from app.models.obligation import TemporalAnchor, ObligationStatus

class ObligationExtracted(BaseModel):
    actor: str
    action: str
    object_description: Optional[str] = None
    recipient: Optional[str] = None
    trigger_event: Optional[str] = None
    condition_text: Optional[str] = None
    deadline_text: Optional[str] = None
    deadline_days: Optional[int] = None
    temporal_anchor: Optional[TemporalAnchor] = None
    exception_text: Optional[str] = None
    jurisdiction: Optional[str] = None
    source_text: str
    source_page: Optional[int] = None
    source_section: Optional[str] = None
    confidence: float

class DeadlineResponse(BaseModel):
    id: UUID
    deadline_type: str
    absolute_date: Optional[date] = None
    trigger_event: Optional[str] = None
    offset_days: Optional[int] = None
    offset_direction: Optional[str] = None
    business_days: bool
    calculated_date: Optional[date] = None
    status: str
    
    model_config = ConfigDict(from_attributes=True)

class ObligationResponse(BaseModel):
    id: UUID
    document_id: UUID
    clause_id: Optional[UUID] = None
    actor: str
    action: str
    object_description: Optional[str] = None
    recipient: Optional[str] = None
    trigger_event: Optional[str] = None
    condition_text: Optional[str] = None
    deadline_text: Optional[str] = None
    deadline_days: Optional[int] = None
    temporal_anchor: Optional[TemporalAnchor] = None
    exception_text: Optional[str] = None
    jurisdiction: Optional[str] = None
    source_text: str
    source_page: Optional[int] = None
    source_section: Optional[str] = None
    confidence: float
    requires_review: bool
    review_reason: Optional[str] = None
    status: ObligationStatus
    normalized_action: Optional[str] = None
    deadlines: List[DeadlineResponse] = []
    
    model_config = ConfigDict(from_attributes=True)

class ObligationListResponse(BaseModel):
    items: List[ObligationResponse]
    total: int
