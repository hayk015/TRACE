from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy import String, Text, ForeignKey, JSON, Boolean
from app.models.base import Base, UUIDMixin, TimestampMixin
from typing import Any
from datetime import datetime
import uuid

class Company(Base, UUIDMixin, TimestampMixin):
    __tablename__ = "companies"

    name: Mapped[str] = mapped_column(String(255))
    description: Mapped[str | None] = mapped_column(Text)
    
    # IT Company Regulatory Profile Attributes
    jurisdictions: Mapped[list[str] | None] = mapped_column(JSON)
    it_services: Mapped[list[str] | None] = mapped_column(JSON) # e.g. SaaS, Managed Cloud, Custom Dev
    software_products: Mapped[list[str] | None] = mapped_column(JSON)
    cloud_services: Mapped[list[str] | None] = mapped_column(JSON) # e.g. AWS ap-south-1, Azure
    data_processed: Mapped[list[str] | None] = mapped_column(JSON) # e.g. Telemetry, Financial, PII
    personal_data_handled: Mapped[bool] = mapped_column(Boolean, default=True)
    special_category_data: Mapped[list[str] | None] = mapped_column(JSON)
    customer_locations: Mapped[list[str] | None] = mapped_column(JSON)
    vendor_locations: Mapped[list[str] | None] = mapped_column(JSON)
    industries_served: Mapped[list[str] | None] = mapped_column(JSON) # Fintech, Healthtech, E-com
    critical_systems: Mapped[list[str] | None] = mapped_column(JSON) # Prod DB, Auth, Payments
    regulatory_registrations: Mapped[list[str] | None] = mapped_column(JSON) # CERT-In, DPBI, RBI
    data_fiduciary_classification: Mapped[str | None] = mapped_column(String(100), default="Significant Data Fiduciary")

    users = relationship("User", back_populates="company")
    regulatory_profiles = relationship("CompanyRegulatoryProfile", back_populates="company", cascade="all, delete-orphan")
    documents = relationship("Document", back_populates="company")

class CompanyRegulatoryProfile(Base, UUIDMixin):
    __tablename__ = "company_regulatory_profiles"

    company_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("companies.id"))
    profile_data: Mapped[dict[str, Any]] = mapped_column(JSON)
    last_updated: Mapped[datetime] = mapped_column(default=datetime.utcnow)

    company = relationship("Company", back_populates="regulatory_profiles")
