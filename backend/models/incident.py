
from datetime import datetime

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database import Base
from models.users import User


class Incident(Base):
    __tablename__ = "incidents"

    __table_args__ = (
        CheckConstraint(
            "affected_users BETWEEN 1 AND 5",
            name="ck_incident_affected_users",
        ),
        CheckConstraint(
            "data_sensitivity BETWEEN 1 AND 5",
            name="ck_incident_data_sensitivity",
        ),
        CheckConstraint(
            "system_criticality BETWEEN 1 AND 5",
            name="ck_incident_system_criticality",
        ),
        CheckConstraint(
            "business_impact BETWEEN 1 AND 5",
            name="ck_incident_business_impact",
        ),
        CheckConstraint(
            "severity_score BETWEEN 4 AND 20",
            name="ck_incident_severity_score",
        ),
        CheckConstraint(
            "status IN ('OPEN', 'INVESTIGATING', 'ON_HOLD', "
            "'RESOLVED', 'CLOSED')",
            name="ck_incident_status",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    incident_code: Mapped[str] = mapped_column(
        String(30), unique=True, nullable=False, index=True
    )
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    original_description: Mapped[str] = mapped_column(Text, nullable=False)
    incident_type: Mapped[str] = mapped_column(
        String(50), default="UNCLASSIFIED", nullable=False
    )

    affected_users: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    data_sensitivity: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    system_criticality: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    business_impact: Mapped[int] = mapped_column(Integer, default=1, nullable=False)

    severity_score: Mapped[int] = mapped_column(Integer, default=4, nullable=False)
    severity_level: Mapped[str] = mapped_column(
        String(20), default="LOW", nullable=False
    )
    status: Mapped[str] = mapped_column(
        String(20), default="OPEN", nullable=False, index=True
    )

    reporter_id: Mapped[int] = mapped_column(
        ForeignKey("users.id"), nullable=False, index=True
    )
    assigned_analyst_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id"), nullable=True, index=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )
    resolved_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    archived_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    is_archived: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default="0", nullable=False, index=True
    )

    reporter: Mapped["User"] = relationship(
        "User", foreign_keys=[reporter_id]
    )
    assigned_analyst: Mapped["User | None"] = relationship(
        "User", foreign_keys=[assigned_analyst_id]
    )
    messages: Mapped[list["IncidentMessage"]] = relationship(
        back_populates="incident",
        cascade="all, delete-orphan",
    )


class IncidentMessage(Base):
    __tablename__ = "incident_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    incident_id: Mapped[int] = mapped_column(
        ForeignKey("incidents.id"), nullable=False, index=True
    )
    user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id"), nullable=True
    )
    sender_type: Mapped[str] = mapped_column(String(20), nullable=False)
    message_type: Mapped[str] = mapped_column(
        String(30), default="COMMENT", nullable=False
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    incident: Mapped["Incident"] = relationship(back_populates="messages")
