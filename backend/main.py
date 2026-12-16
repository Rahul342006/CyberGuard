
import hashlib
import hmac
import json
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Literal
from severity import SeverityFactors, calculate_severity

from fastapi import (
    Depends,
    FastAPI,
    File,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from auth import router as auth_router
from routers.chat import router as chat_router
from database import get_db
from dependencies import get_current_user
from models import (
    AIAnalysis,
    AuditLog,
    Evidence,
    Incident,
    IncidentEvent,
    IncidentMessage,
    ResponseAction,
    User,
)
from ai_triage import (
    analyze_incident,
    OllamaUnavailableError,
    OllamaModelMissingError,
    OllamaTriageError,
)

app = FastAPI(
    title="CyberGuard API",
    description="AI-Assisted Cybersecurity Incident Reporting and Response System",
    version="1.0.0",
)

app.include_router(auth_router)
app.include_router(chat_router)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
EVIDENCE_DIR = BASE_DIR / "evidence_storage"
MAX_EVIDENCE_SIZE = 5 * 1024 * 1024  # 5 MB

ALLOWED_EXTENSIONS = {
    ".txt", ".log", ".csv", ".json",
    ".pdf", ".png", ".jpg", ".jpeg", ".eml",
}

ALLOWED_MIME_TYPES = {
    ".txt": {"text/plain"},
    ".log": {"text/plain", "application/octet-stream"},
    ".csv": {
        "text/csv",
        "text/plain",
        "application/vnd.ms-excel",
    },
    ".json": {
        "application/json",
        "text/json",
        "text/plain",
    },
    ".pdf": {"application/pdf"},
    ".png": {"image/png"},
    ".jpg": {"image/jpeg"},
    ".jpeg": {"image/jpeg"},
    ".eml": {
        "message/rfc822",
        "text/plain",
        "application/octet-stream",
    },
}


# --------------------------------------------------
# REQUEST AND RESPONSE SCHEMAS
# --------------------------------------------------

class IncidentReport(BaseModel):
    description: str = Field(min_length=10, max_length=5000)
    affected_users: int = Field(default=1, ge=1, le=5)
    data_sensitivity: int = Field(default=1, ge=1, le=5)
    system_criticality: int = Field(default=1, ge=1, le=5)
    business_impact: int = Field(default=1, ge=1, le=5)

class ResponseActionApprovalUpdate(BaseModel):
    approval_status: Literal["APPROVED", "REJECTED"]


class ResponseActionCompletionUpdate(BaseModel):
    completion_status: Literal["NOT_STARTED", "IN_PROGRESS", "COMPLETED"]


class ResponseActionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    incident_id: int
    ai_analysis_id: int | None
    title: str
    description: str
    priority: str
    source_reference: str | None
    approval_status: str
    reviewed_by: int | None
    completion_status: str
    created_at: datetime
    updated_at: datetime



class IncidentStatusUpdate(BaseModel):
    status: Literal["INVESTIGATING", "RESOLVED", "CLOSED"]


class IncidentMessageCreate(BaseModel):
    content: str = Field(min_length=1, max_length=5000)


class IncidentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    incident_code: str
    title: str
    incident_type: str
    affected_users: int
    data_sensitivity: int
    system_criticality: int
    business_impact: int
    severity_score: int
    severity_level: str
    status: str
    original_description: str
    is_archived: bool = False
    archived_at: datetime | None = None


class IncidentMessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    incident_id: int
    user_id: int | None
    sender_type: str
    message_type: str
    content: str
    created_at: datetime


class EvidenceResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    incident_id: int
    uploader_id: int
    original_filename: str
    mime_type: str
    file_size: int
    sha256_hash: str
    uploaded_at: datetime
    archived_at: datetime | None


class TimelineEventResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    incident_id: int
    actor_user_id: int | None
    actor_type: str
    event_type: str
    summary: str
    details: str | None
    created_at: datetime


class AuditLogResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    actor_user_id: int | None
    event_type: str
    target_type: str
    target_id: str | None
    result: str
    before_values: str | None
    after_values: str | None
    request_id: str | None
    created_at: datetime


class RAGSourceCitation(BaseModel):
    doc_id: str
    title: str
    heading: str
    url: str
    publisher: str
    score: float
    snippet: str = ""
    content: str = ""


class RAGQueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=10)
    category_filter: str | None = None
    provider: Literal["auto", "ollama", "gemini", "offline"] = "auto"


class RAGQueryResponse(BaseModel):
    question: str
    has_evidence: bool
    answer: str
    sources: list[RAGSourceCitation]
    provider_used: str
    thinking: str | None = None
    error: str | None = None
    knowledge_updated: bool = False
    online_sources: list[dict] = []


# --------------------------------------------------
# ACCESS CONTROL AND STATUS RULES
# --------------------------------------------------

ALLOWED_STATUS_TRANSITIONS = {
    "OPEN": {"INVESTIGATING"},
    "INVESTIGATING": {"RESOLVED"},
    "RESOLVED": {"CLOSED", "INVESTIGATING"},
    "CLOSED": set(),
}


def require_admin(current_user: User) -> None:
    if current_user.role.upper() != "ADMIN":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator access is required.",
        )


def check_incident_access(
    incident: Incident,
    current_user: User,
) -> None:
    if current_user.role.upper() == "REPORTER":
        if incident.reporter_id != current_user.id or incident.is_archived:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Incident not found.",
            )


def check_can_update_status(current_user: User) -> None:
    if current_user.role.upper() not in {"ANALYST", "ADMIN"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Analyst or administrator access is required to update status.",
        )


def get_accessible_incident(
    incident_id: int,
    current_user: User,
    db: Session,
) -> Incident:
    incident = db.get(Incident, incident_id)

    if incident is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Incident not found.",
        )

    check_incident_access(incident, current_user)
    return incident


def get_safe_evidence_path(evidence: Evidence) -> Path:
    """Resolve a stored evidence path without allowing path traversal."""
    storage_root = EVIDENCE_DIR.resolve()
    candidate = (BASE_DIR / evidence.relative_path).resolve()

    try:
        candidate.relative_to(storage_root)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Evidence storage path is invalid.",
        )

    return candidate


def get_verified_evidence_file(evidence: Evidence) -> Path:
    """Ensure the evidence exists and matches its stored integrity hash."""
    path = get_safe_evidence_path(evidence)

    if not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Evidence file is missing from storage.",
        )

    digest = hashlib.sha256()

    try:
        with path.open("rb") as stored_file:
            for chunk in iter(lambda: stored_file.read(64 * 1024), b""):
                digest.update(chunk)
    except OSError:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not read the evidence file.",
        )

    actual_hash = digest.hexdigest()

    if not hmac.compare_digest(actual_hash, evidence.sha256_hash):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Evidence integrity verification failed. Download blocked.",
        )

    return path


# --------------------------------------------------
# BASIC ENDPOINTS
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "application": "CyberGuard",
        "message": "CyberGuard backend is running!",
        "status": "success",
    }


@app.get("/health")
def health_check():
    return {
        "application": "CyberGuard",
        "status": "healthy",
    }


@app.get("/diagnostic/ai")
def diagnostic_ai(
    current_user: User = Depends(get_current_user),
):
    if current_user.role.upper() not in {"ANALYST", "ADMIN"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Analyst or administrator access is required.",
        )

    backend_dir = Path(__file__).resolve().parent
    env_file = backend_dir / ".env"

    raw_key = os.getenv("GEMINI_API_KEY")
    key_exists = bool(raw_key and raw_key.strip())
    is_placeholder = bool(
        raw_key and any(p in raw_key.lower() for p in ["your_key_here", "placeholder", "changeme"])
    )

    client_initialized = False
    client_error = None
    if key_exists and not is_placeholder:
        try:
            from google import genai
            client = genai.Client(api_key=raw_key.strip())
            client_initialized = True
        except Exception as e:
            import re
            client_error = re.sub(
                r"AIza[0-9A-Za-z-_]{35}|AQ\.[0-9A-Za-z-_]{40,}",
                "[REDACTED]",
                str(e),
            )

    return {
        "env_file_present": env_file.is_file(),
        "key_exists_and_non_empty": key_exists,
        "is_placeholder": is_placeholder,
        "client_initialized": client_initialized,
        "client_error": client_error,
    }



# --------------------------------------------------
# CREATE INCIDENT
# --------------------------------------------------

@app.post(
    "/incidents",
    response_model=IncidentResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_incident(
    report: IncidentReport,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    description = report.description.strip()

    if len(description) < 10:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Description must contain at least 10 non-whitespace characters.",
        )

    factors = SeverityFactors(
        affected_users=report.affected_users,
        data_sensitivity=report.data_sensitivity,
        system_criticality=report.system_criticality,
        business_impact=report.business_impact,
    )

    severity = calculate_severity(factors)

    incident = Incident(
        incident_code="TEMP",
        title=description[:100],
        original_description=description,
        incident_type="UNCLASSIFIED",
        affected_users=factors.affected_users,
        data_sensitivity=factors.data_sensitivity,
        system_criticality=factors.system_criticality,
        business_impact=factors.business_impact,
        severity_score=severity.severity_score,
        severity_level=severity.severity_level,
        status="OPEN",
        reporter_id=current_user.id,
    )

    try:
        db.add(incident)
        db.flush()

        incident.incident_code = f"CG-{incident.id:06d}"

        details = {
            "incident_code": incident.incident_code,
            "severity_score": severity.severity_score,
            "severity_level": severity.severity_level,
            "status": "OPEN",
        }

        db.add(
            IncidentEvent(
                incident_id=incident.id,
                actor_user_id=current_user.id,
                actor_type=current_user.role.upper(),
                event_type="INCIDENT_CREATED",
                summary="Incident created",
                details=json.dumps(details),
            )
        )

        db.add(
            AuditLog(
                actor_user_id=current_user.id,
                event_type="INCIDENT_CREATED",
                target_type="INCIDENT",
                target_id=str(incident.id),
                result="SUCCESS",
                after_values=json.dumps(details),
            )
        )

        db.commit()
        db.refresh(incident)

    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not save the incident and its log records.",
        )

    return incident


# --------------------------------------------------
# LIST, FILTER, AND PAGINATE INCIDENTS
# --------------------------------------------------

@app.get("/incidents", response_model=list[IncidentResponse])
def list_incidents(
    incident_status: Literal[
        "OPEN", "INVESTIGATING", "RESOLVED", "CLOSED"
    ] | None = Query(default=None, alias="status"),
    severity_level: Literal[
        "LOW", "MEDIUM", "HIGH", "CRITICAL"
    ] | None = Query(default=None),
    is_archived: bool = Query(default=False),
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=10, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if is_archived and current_user.role.upper() not in {"ANALYST", "ADMIN"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Analyst or administrator access is required to view archived incidents.",
        )

    query = select(Incident)

    if current_user.role.upper() == "REPORTER":
        query = query.where(Incident.reporter_id == current_user.id)

    query = query.where(Incident.is_archived == is_archived)

    if incident_status is not None:
        query = query.where(Incident.status == incident_status)

    if severity_level is not None:
        query = query.where(Incident.severity_level == severity_level)

    query = query.order_by(
        Incident.created_at.desc(),
        Incident.id.desc(),
    )

    return db.scalars(query.offset(skip).limit(limit)).all()


# --------------------------------------------------
# LIST ARCHIVED INCIDENTS
# --------------------------------------------------

@app.get("/incidents/archived", response_model=list[IncidentResponse])
def list_archived_incidents(
    incident_status: Literal[
        "OPEN", "INVESTIGATING", "RESOLVED", "CLOSED"
    ] | None = Query(default=None, alias="status"),
    severity_level: Literal[
        "LOW", "MEDIUM", "HIGH", "CRITICAL"
    ] | None = Query(default=None),
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if current_user.role.upper() not in {"ANALYST", "ADMIN"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Analyst or administrator access is required to view archived incidents.",
        )

    query = select(Incident).where(Incident.is_archived == True)

    if incident_status is not None:
        query = query.where(Incident.status == incident_status)

    if severity_level is not None:
        query = query.where(Incident.severity_level == severity_level)

    query = query.order_by(
        Incident.archived_at.desc(),
        Incident.created_at.desc(),
        Incident.id.desc(),
    )

    return db.scalars(query.offset(skip).limit(limit)).all()


# --------------------------------------------------
# GET ONE INCIDENT
# --------------------------------------------------

@app.get("/incidents/{incident_id}", response_model=IncidentResponse)
def get_incident(
    incident_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return get_accessible_incident(incident_id, current_user, db)


# --------------------------------------------------
# INCIDENT CONVERSATION: SEND MESSAGE
# --------------------------------------------------

@app.post(
    "/incidents/{incident_id}/messages",
    response_model=IncidentMessageResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_incident_message(
    incident_id: int,
    message: IncidentMessageCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    incident = get_accessible_incident(incident_id, current_user, db)
    content = message.content.strip()

    if not content:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Message cannot be empty or whitespace only.",
        )

    if incident.status.upper() in {"RESOLVED", "CLOSED"}:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This incident is resolved or closed and cannot accept messages.",
        )

    sender_type = (
        "ANALYST"
        if current_user.role.upper() in {"ANALYST", "ADMIN"}
        else "USER"
    )

    new_message = IncidentMessage(
        incident_id=incident.id,
        user_id=current_user.id,
        sender_type=sender_type,
        message_type="COMMENT",
        content=content,
    )

    try:
        db.add(new_message)
        db.flush()

        db.add(
            IncidentEvent(
                incident_id=incident.id,
                actor_user_id=current_user.id,
                actor_type=sender_type,
                event_type="MESSAGE_ADDED",
                summary=f"{sender_type.title()} added a message",
                details=json.dumps({
                    "message_id": new_message.id,
                    "message_type": "COMMENT",
                }),
            )
        )

        db.add(
            AuditLog(
                actor_user_id=current_user.id,
                event_type="INCIDENT_MESSAGE_CREATED",
                target_type="INCIDENT",
                target_id=str(incident.id),
                result="SUCCESS",
                after_values=json.dumps({
                    "message_id": new_message.id,
                    "sender_type": sender_type,
                }),
            )
        )

        db.commit()
        db.refresh(new_message)

    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not save the message and its log records.",
        )

    return new_message


# --------------------------------------------------
# INCIDENT CONVERSATION: LIST MESSAGES
# --------------------------------------------------

@app.get(
    "/incidents/{incident_id}/messages",
    response_model=list[IncidentMessageResponse],
)
def list_incident_messages(
    incident_id: int,
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    incident = get_accessible_incident(incident_id, current_user, db)

    return db.scalars(
        select(IncidentMessage)
        .where(IncidentMessage.incident_id == incident.id)
        .order_by(IncidentMessage.created_at, IncidentMessage.id)
        .offset(skip)
        .limit(limit)
    ).all()


# --------------------------------------------------
# UPLOAD INCIDENT EVIDENCE
# --------------------------------------------------

@app.post(
    "/incidents/{incident_id}/evidence",
    response_model=EvidenceResponse,
    status_code=status.HTTP_201_CREATED,
)
def upload_incident_evidence(
    incident_id: int,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    incident = get_accessible_incident(incident_id, current_user, db)

    if incident.status.upper() in {"RESOLVED", "CLOSED"}:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Evidence cannot be added to a resolved or closed incident.",
        )

    original_filename = Path(file.filename or "").name
    extension = Path(original_filename).suffix.lower()

    if not original_filename or extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Unsupported file extension.",
        )

    content_type = (file.content_type or "").split(";")[0].strip().lower()

    if content_type not in ALLOWED_MIME_TYPES[extension]:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="File content type does not match an allowed type for this extension.",
        )

    content = file.file.read(MAX_EVIDENCE_SIZE + 1)

    if not content:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Uploaded file is empty.",
        )

    if len(content) > MAX_EVIDENCE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Evidence files must not exceed 5 MB.",
        )

    # SEC-05: Reject disguised executable binaries (PE/MZ or ELF headers)
    disallowed_signatures = (b"MZ", b"\x7fELF")
    if content.startswith(disallowed_signatures):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Executable binary files are strictly prohibited.",
        )

    signatures = {
        ".pdf": b"%PDF-",
        ".png": b"\x89PNG\r\n\x1a\n",
        ".jpg": b"\xff\xd8\xff",
        ".jpeg": b"\xff\xd8\xff",
    }

    expected_signature = signatures.get(extension)

    if expected_signature and not content.startswith(expected_signature):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="File signature does not match the declared file type.",
        )

    sha256_hash = hashlib.sha256(content).hexdigest()
    storage_filename = f"{uuid.uuid4().hex}{extension}"

    incident_directory = EVIDENCE_DIR / str(incident.id)
    incident_directory.mkdir(parents=True, exist_ok=True)

    destination = incident_directory / storage_filename
    relative_path = str(
        Path("evidence_storage") / str(incident.id) / storage_filename
    )

    evidence = Evidence(
        incident_id=incident.id,
        uploader_id=current_user.id,
        original_filename=original_filename,
        storage_filename=storage_filename,
        relative_path=relative_path,
        mime_type=content_type,
        file_size=len(content),
        sha256_hash=sha256_hash,
    )

    file_created = False

    try:
        with destination.open("xb") as stored_file:
            stored_file.write(content)

        file_created = True

        db.add(evidence)
        db.flush()

        event_details = {
            "evidence_id": evidence.id,
            "filename": original_filename,
            "file_size": len(content),
            "sha256_hash": sha256_hash,
        }

        actor_type = (
            "ANALYST"
            if current_user.role.upper() in {"ANALYST", "ADMIN"}
            else "USER"
        )

        db.add(
            IncidentEvent(
                incident_id=incident.id,
                actor_user_id=current_user.id,
                actor_type=actor_type,
                event_type="EVIDENCE_UPLOADED",
                summary="Evidence file uploaded",
                details=json.dumps(event_details),
            )
        )

        db.add(
            AuditLog(
                actor_user_id=current_user.id,
                event_type="EVIDENCE_UPLOADED",
                target_type="EVIDENCE",
                target_id=str(evidence.id),
                result="SUCCESS",
                after_values=json.dumps(event_details),
            )
        )

        db.commit()
        db.refresh(evidence)

    except IntegrityError:
        db.rollback()

        if file_created:
            destination.unlink(missing_ok=True)

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not save evidence metadata and log records.",
        )

    except OSError:
        db.rollback()

        if file_created:
            destination.unlink(missing_ok=True)

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not write the evidence file to storage.",
        )

    finally:
        file.file.close()

    return evidence


# --------------------------------------------------
# LIST INCIDENT EVIDENCE
# --------------------------------------------------

@app.get(
    "/incidents/{incident_id}/evidence",
    response_model=list[EvidenceResponse],
)
def list_incident_evidence(
    incident_id: int,
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    incident = get_accessible_incident(incident_id, current_user, db)

    return db.scalars(
        select(Evidence)
        .where(
            Evidence.incident_id == incident.id,
            Evidence.archived_at.is_(None),
        )
        .order_by(Evidence.uploaded_at.desc(), Evidence.id.desc())
        .offset(skip)
        .limit(limit)
    ).all()


# --------------------------------------------------
# DOWNLOAD INCIDENT EVIDENCE
# --------------------------------------------------

@app.get("/incidents/{incident_id}/evidence/{evidence_id}/download")
def download_incident_evidence(
    incident_id: int,
    evidence_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    incident = get_accessible_incident(incident_id, current_user, db)

    evidence = db.scalar(
        select(Evidence).where(
            Evidence.id == evidence_id,
            Evidence.incident_id == incident.id,
            Evidence.archived_at.is_(None),
        )
    )

    if evidence is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Evidence not found.",
        )

   



   
    # Record the successful download before returning the file.

    try:
        verified_path = get_verified_evidence_file(evidence)
    except HTTPException as exc:
        if exc.status_code == status.HTTP_409_CONFLICT:
            try:
                db.add(
                    AuditLog(
                        actor_user_id=current_user.id,
                        event_type="EVIDENCE_DOWNLOAD_DENIED",
                        target_type="EVIDENCE",
                        target_id=str(evidence.id),
                        result="DENIED",
                        after_values=json.dumps({
                            "incident_id": incident.id,
                            "filename": evidence.original_filename,
                            "reason": "Evidence integrity verification failed",
                        }),
                    )
                )
                db.commit()
            except Exception:
                db.rollback()
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Could not record the denied evidence download.",
                )
        raise


       
    safe_mime_type = (
        evidence.mime_type
        if evidence.mime_type in {
            mime
            for types in ALLOWED_MIME_TYPES.values()
            for mime in types
        }
        else "application/octet-stream"
    )


    try:
        db.add(
            AuditLog(
                actor_user_id=current_user.id,
                event_type="EVIDENCE_DOWNLOADED",
                target_type="EVIDENCE",
                target_id=str(evidence.id),
                result="SUCCESS",
                after_values=json.dumps({
                    "incident_id": incident.id,
                    "filename": evidence.original_filename,
                    "sha256_hash": evidence.sha256_hash,
                }),
            )
        )
        db.commit()
    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not record the successful evidence download.",
        )





    return FileResponse(
        path=verified_path,
        media_type=safe_mime_type,
        filename=Path(evidence.original_filename).name,
        headers={"X-Content-Type-Options": "nosniff"},
    )




# --------------------------------------------------
# UPDATE INCIDENT STATUS
# --------------------------------------------------

@app.patch(
    "/incidents/{incident_id}/status",
    response_model=IncidentResponse,
)
def update_incident_status(
    incident_id: int,
    update: IncidentStatusUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    # Log unauthorized status-change attempts before rejecting them.
    if current_user.role.upper() not in {"ANALYST", "ADMIN"}:
        try:
            db.add(
                AuditLog(
                    actor_user_id=current_user.id,
                    event_type="INCIDENT_STATUS_CHANGE_DENIED",
                    target_type="INCIDENT",
                    target_id=str(incident_id),
                    result="DENIED",
                    after_values=json.dumps({
                        "attempted_status": update.status,
                        "reason": "Insufficient permissions",
                    }),
                )
            )
            db.commit()

        except Exception:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Could not record the denied status-change attempt.",
            )

        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "Analyst or administrator access is required "
                "to update status."
            ),
        )

    incident = get_accessible_incident(
        incident_id, current_user, db
    )

    if incident.is_archived:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot update status of an archived incident. Restore the incident first.",
        )

    old_status = incident.status.upper()
    new_status = update.status

   
    if new_status not in ALLOWED_STATUS_TRANSITIONS.get(old_status, set()):
        try:
            db.add(
                AuditLog(
                    actor_user_id=current_user.id,
                    event_type="INCIDENT_STATUS_TRANSITION_DENIED",
                    target_type="INCIDENT",
                    target_id=str(incident.id),
                    result="DENIED",
                    before_values=json.dumps({"status": old_status}),
                    after_values=json.dumps({
                        "attempted_status": new_status,
                        "reason": "Invalid status transition",
                    }),
                )
            )
            db.commit()
        except Exception:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Could not record the denied status transition.",
            )

        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Status transition from {old_status} to {new_status} "
                "is not allowed."
            ),
        )

    previous_values = {"status": old_status}
    new_values = {"status": new_status}

    try:
        incident.status = new_status

        if new_status == "RESOLVED":
            incident.resolved_at = datetime.utcnow()
        elif old_status == "RESOLVED" and new_status == "INVESTIGATING":
            incident.resolved_at = None

        db.add(
            IncidentEvent(
                incident_id=incident.id,
                actor_user_id=current_user.id,
                actor_type=current_user.role.upper(),
                event_type="INCIDENT_STATUS_CHANGED",
                summary=(
                    f"Incident status changed from "
                    f"{old_status} to {new_status}"
                ),
                details=json.dumps({
                    "before": previous_values,
                    "after": new_values,
                }),
            )
        )

        db.add(
            AuditLog(
                actor_user_id=current_user.id,
                event_type="INCIDENT_STATUS_CHANGED",
                target_type="INCIDENT",
                target_id=str(incident.id),
                result="SUCCESS",
                before_values=json.dumps(previous_values),
                after_values=json.dumps(new_values),
            )
        )

        db.commit()
        db.refresh(incident)

    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=(
                "Could not save the status change and its log records."
            ),
        )

    return incident


# --------------------------------------------------
# ARCHIVE INCIDENT
# --------------------------------------------------

@app.post(
    "/incidents/{incident_id}/archive",
    response_model=IncidentResponse,
)
@app.patch(
    "/incidents/{incident_id}/archive",
    response_model=IncidentResponse,
)
def archive_incident(
    incident_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if current_user.role.upper() not in {"ANALYST", "ADMIN"}:
        try:
            db.add(
                AuditLog(
                    actor_user_id=current_user.id,
                    event_type="INCIDENT_ARCHIVE_DENIED",
                    target_type="INCIDENT",
                    target_id=str(incident_id),
                    result="DENIED",
                    after_values=json.dumps({
                        "reason": "Insufficient permissions",
                    }),
                )
            )
            db.commit()
        except Exception:
            db.rollback()

        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Analyst or administrator access is required to archive incidents.",
        )

    incident = db.get(Incident, incident_id)
    if incident is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Incident not found.",
        )

    if incident.is_archived:
        try:
            db.add(
                AuditLog(
                    actor_user_id=current_user.id,
                    event_type="INCIDENT_ARCHIVE_DENIED",
                    target_type="INCIDENT",
                    target_id=str(incident_id),
                    result="DENIED",
                    after_values=json.dumps({
                        "reason": "Incident is already archived",
                    }),
                )
            )
            db.commit()
        except Exception:
            db.rollback()

        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Incident is already archived.",
        )

    if incident.status.upper() not in {"RESOLVED", "CLOSED"}:
        try:
            db.add(
                AuditLog(
                    actor_user_id=current_user.id,
                    event_type="INCIDENT_ARCHIVE_DENIED",
                    target_type="INCIDENT",
                    target_id=str(incident_id),
                    result="DENIED",
                    before_values=json.dumps({"status": incident.status}),
                    after_values=json.dumps({
                        "reason": "Only resolved or closed incidents can be archived",
                    }),
                )
            )
            db.commit()
        except Exception:
            db.rollback()

        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Only resolved or closed incidents can be archived.",
        )

    before_state = {
        "is_archived": False,
        "archived_at": None,
        "status": incident.status,
    }

    try:
        now_dt = datetime.utcnow()
        incident.is_archived = True
        incident.archived_at = now_dt

        after_state = {
            "is_archived": True,
            "archived_at": now_dt.isoformat(),
            "status": incident.status,
        }

        db.add(
            IncidentEvent(
                incident_id=incident.id,
                actor_user_id=current_user.id,
                actor_type=current_user.role.upper(),
                event_type="INCIDENT_ARCHIVED",
                summary=f"Incident {incident.incident_code} archived by {current_user.role.title()}",
                details=json.dumps(after_state),
            )
        )

        db.add(
            AuditLog(
                actor_user_id=current_user.id,
                event_type="INCIDENT_ARCHIVED",
                target_type="INCIDENT",
                target_id=str(incident.id),
                result="SUCCESS",
                before_values=json.dumps(before_state),
                after_values=json.dumps(after_state),
            )
        )

        db.commit()
        db.refresh(incident)

    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not save the incident archive status and its log records.",
        )

    return incident


# --------------------------------------------------
# RESTORE INCIDENT
# --------------------------------------------------

@app.post(
    "/incidents/{incident_id}/restore",
    response_model=IncidentResponse,
)
@app.patch(
    "/incidents/{incident_id}/restore",
    response_model=IncidentResponse,
)
def restore_incident(
    incident_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if current_user.role.upper() not in {"ANALYST", "ADMIN"}:
        try:
            db.add(
                AuditLog(
                    actor_user_id=current_user.id,
                    event_type="INCIDENT_RESTORE_DENIED",
                    target_type="INCIDENT",
                    target_id=str(incident_id),
                    result="DENIED",
                    after_values=json.dumps({
                        "reason": "Insufficient permissions",
                    }),
                )
            )
            db.commit()
        except Exception:
            db.rollback()

        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Analyst or administrator access is required to restore incidents.",
        )

    incident = db.get(Incident, incident_id)
    if incident is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Incident not found.",
        )

    if not incident.is_archived:
        try:
            db.add(
                AuditLog(
                    actor_user_id=current_user.id,
                    event_type="INCIDENT_RESTORE_DENIED",
                    target_type="INCIDENT",
                    target_id=str(incident_id),
                    result="DENIED",
                    after_values=json.dumps({
                        "reason": "Incident is not archived",
                    }),
                )
            )
            db.commit()
        except Exception:
            db.rollback()

        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Incident is not archived.",
        )

    before_state = {
        "is_archived": True,
        "archived_at": incident.archived_at.isoformat() if incident.archived_at else None,
        "status": incident.status,
    }

    try:
        incident.is_archived = False
        incident.archived_at = None

        after_state = {
            "is_archived": False,
            "archived_at": None,
            "status": incident.status,
        }

        db.add(
            IncidentEvent(
                incident_id=incident.id,
                actor_user_id=current_user.id,
                actor_type=current_user.role.upper(),
                event_type="INCIDENT_RESTORED",
                summary=f"Incident {incident.incident_code} restored from archive by {current_user.role.title()}",
                details=json.dumps(after_state),
            )
        )

        db.add(
            AuditLog(
                actor_user_id=current_user.id,
                event_type="INCIDENT_RESTORED",
                target_type="INCIDENT",
                target_id=str(incident.id),
                result="SUCCESS",
                before_values=json.dumps(before_state),
                after_values=json.dumps(after_state),
            )
        )

        db.commit()
        db.refresh(incident)

    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not save the incident restore status and its log records.",
        )

    return incident



# --------------------------------------------------
# INCIDENT TIMELINE
# --------------------------------------------------

@app.get(
    "/incidents/{incident_id}/timeline",
    response_model=list[TimelineEventResponse],
)
def get_incident_timeline(
    incident_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    incident = get_accessible_incident(incident_id, current_user, db)

    return db.scalars(
        select(IncidentEvent)
        .where(IncidentEvent.incident_id == incident.id)
        .order_by(IncidentEvent.created_at, IncidentEvent.id)
    ).all()


# --------------------------------------------------
# AI INCIDENT TRIAGE
# --------------------------------------------------

@app.post("/incidents/{incident_id}/triage")
def triage_incident(
    incident_id: int,
    provider: Literal["auto", "ollama", "gemini"] = Query(default="auto"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    incident = get_accessible_incident(incident_id, current_user, db)

    # AI triage authorized for all authenticated roles (Reporter, Analyst, Administrator)
    if current_user.role.upper() not in {"REPORTER", "ANALYST", "ADMIN"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Authenticated access is required to run AI triage.",
        )

    if incident.status.upper() in {"RESOLVED", "CLOSED"}:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Triage is unavailable for resolved or closed incidents.",
        )

    try:
        result, model_name, result_status = analyze_incident(
            description=incident.original_description,
            incident_code=incident.incident_code,
            severity_level=incident.severity_level,
            severity_score=incident.severity_score,
            provider=provider,
        )

        details = {
            "incident_id": incident.id,
            "incident_code": incident.incident_code,
            "result_status": result_status,
            "suspected_threat": result.threat_type,
            "triage_outcome": result.triage_outcome,
            "action_count": len(result.recommended_actions),
            "provider_requested": provider,
            "model_name": model_name,
        }

        analysis = AIAnalysis(
            incident_id=incident.id,
            model_name=model_name,
            suspected_threat=result.threat_type,
            confidence=result.confidence,
            explanation=result.explanation,
            triage_outcome=result.triage_outcome,
            missing_information=json.dumps(result.missing_information),
            structured_result=result.model_dump_json(),
            result_status=result_status,
            error_details=(
                "AI unavailable or response invalid; "
                "rule-based fallback was used."
                if result_status == "FALLBACK"
                else None
            ),
        )

        db.add(analysis)
        db.flush()

        # Preserve workflow state: check existing actions for this incident to avoid resetting approved or completed items
        existing_actions = (
            db.query(ResponseAction)
            .filter(ResponseAction.incident_id == incident.id)
            .all()
        )
        existing_by_title = {a.title.strip().lower(): a for a in existing_actions}

        actions = []
        for recommendation in result.recommended_actions:
            clean_title = recommendation.title.strip()
            key = clean_title.lower()
            if key in existing_by_title:
                existing = existing_by_title[key]
                existing.ai_analysis_id = analysis.id
                existing.description = recommendation.description
                existing.priority = recommendation.priority
                # Preserve existing approval_status and completion_status intact
                actions.append(existing)
            else:
                action = ResponseAction(
                    incident_id=incident.id,
                    ai_analysis_id=analysis.id,
                    title=clean_title,
                    description=recommendation.description,
                    priority=recommendation.priority,
                    source_reference="CyberGuard AI triage",
                    approval_status="PENDING",
                    completion_status="NOT_STARTED",
                )
                db.add(action)
                actions.append(action)

        summary = (
            "AI incident triage completed"
            if result_status == "SUCCESS"
            else "Incident triage completed using rule-based fallback"
        )

        db.add(
            IncidentEvent(
                incident_id=incident.id,
                actor_user_id=current_user.id,
                actor_type=current_user.role.upper(),
                event_type="AI_TRIAGE_COMPLETED",
                summary=summary,
                details=json.dumps({
                    **details,
                    "analysis_id": analysis.id,
                }),
            )
        )

        db.add(
            AuditLog(
                actor_user_id=current_user.id,
                event_type="AI_TRIAGE_COMPLETED",
                target_type="INCIDENT",
                target_id=str(incident.id),
                result=result_status,
                after_values=json.dumps({
                    **details,
                    "analysis_id": analysis.id,
                }),
            )
        )

        db.commit()
        db.refresh(analysis)

        for action in actions:
            db.refresh(action)

        return {
            "analysis_id": analysis.id,
            "incident_id": incident.id,
            "incident_code": incident.incident_code,
            "model_name": model_name,
            "result_status": result_status,
            "suspected_threat": result.threat_type,
            "confidence": result.confidence,
            "explanation": result.explanation,
            "triage_outcome": result.triage_outcome,
            "missing_information": result.missing_information,
            "recommended_actions": [
                {
                    "id": action.id,
                    "title": action.title,
                    "description": action.description,
                    "priority": action.priority,
                    "approval_status": action.approval_status,
                    "completion_status": action.completion_status,
                }
                for action in actions
            ],
            "human_review_required": True,
        }

    except (OllamaUnavailableError, OllamaModelMissingError) as e:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(e),
        )
    except OllamaTriageError as e:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(e),
        )
    except HTTPException:
        db.rollback()
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"Could not complete and save incident triage: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not complete and save incident triage: {str(e)}",
        )


@app.get("/incidents/{incident_id}/triage")
def get_incident_triage(
    incident_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    incident = get_accessible_incident(incident_id, current_user, db)

    # AI triage viewing authorized for all authenticated roles (Reporter, Analyst, Administrator)
    if current_user.role.upper() not in {"REPORTER", "ANALYST", "ADMIN"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Authenticated access is required to view AI triage.",
        )

    analysis = db.scalar(
        select(AIAnalysis)
        .where(AIAnalysis.incident_id == incident.id)
        .order_by(AIAnalysis.id.desc())
    )

    if analysis is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No AI triage analysis found for this incident.",
        )

    actions = db.scalars(
        select(ResponseAction)
        .where(ResponseAction.incident_id == incident.id)
        .order_by(ResponseAction.id.asc())
    ).all()

    missing_info = []
    if analysis.missing_information:
        try:
            missing_info = json.loads(analysis.missing_information)
        except Exception:
            missing_info = []

    return {
        "analysis_id": analysis.id,
        "incident_id": incident.id,
        "incident_code": incident.incident_code,
        "model_name": analysis.model_name,
        "result_status": analysis.result_status,
        "suspected_threat": analysis.suspected_threat,
        "confidence": analysis.confidence,
        "explanation": analysis.explanation,
        "triage_outcome": analysis.triage_outcome,
        "missing_information": missing_info,
        "recommended_actions": [
            {
                "id": action.id,
                "title": action.title,
                "description": action.description,
                "priority": action.priority,
                "approval_status": action.approval_status,
                "completion_status": action.completion_status,
            }
            for action in actions
        ],
        "human_review_required": True,
    }




# --------------------------------------------------
# RAG ASSISTANT AND KNOWLEDGE BASE ENDPOINTS
# --------------------------------------------------

@app.post("/incidents/{incident_id}/rag/query", response_model=RAGQueryResponse)
def query_incident_rag(
    incident_id: int,
    query: RAGQueryRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    incident = get_accessible_incident(incident_id, current_user, db)

    # RAG knowledge base query authorized for all authenticated roles (Reporter, Analyst, Administrator)
    if current_user.role.upper() not in {"REPORTER", "ANALYST", "ADMIN"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Authenticated access is required to query the knowledge base.",
        )

    incident_summary = (
        f"Incident: {incident.incident_code} - {incident.title}\n"
        f"Classification: {incident.incident_type} | Severity: {incident.severity_level} ({incident.severity_score}/20)\n"
        f"Description: {incident.original_description[:400]}"
    )

    try:
        from rag_service import rag_service
        result = rag_service.answer_question(
            question=query.question,
            top_k=query.top_k,
            category_filter=query.category_filter,
            provider=query.provider,
            incident_context=incident_summary,
        )

        db.add(
            AuditLog(
                actor_user_id=current_user.id,
                event_type="RAG_QUERY_EXECUTED",
                target_type="INCIDENT",
                target_id=str(incident.id),
                result="SUCCESS" if result.get("has_evidence") else "NO_EVIDENCE",
                after_values=json.dumps({
                    "incident_id": incident.id,
                    "incident_code": incident.incident_code,
                    "provider_used": result.get("provider_used"),
                    "has_evidence": result.get("has_evidence"),
                    "source_count": len(result.get("sources", [])),
                    "knowledge_updated": result.get("knowledge_updated", False),
                }),
            )
        )
        if result.get("knowledge_updated"):
            db.add(
                AuditLog(
                    actor_user_id=current_user.id,
                    event_type="KNOWLEDGE_AUTO_UPDATED",
                    target_type="INCIDENT",
                    target_id=str(incident.id),
                    result="SUCCESS",
                    after_values=json.dumps({
                        "query": query.question,
                        "incident_id": incident.id,
                        "online_sources": result.get("online_sources", []),
                    }),
                )
            )
        db.commit()

        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error executing incident RAG query: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Knowledge base query error: {str(e)}",
        )


@app.post("/rag/query", response_model=RAGQueryResponse)
def query_knowledge_base(
    query: RAGQueryRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    # Knowledge base queries authorized for all authenticated roles
    if current_user.role.upper() not in {"REPORTER", "ANALYST", "ADMIN"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Authenticated access is required to query the knowledge base.",
        )

    try:
        from rag_service import rag_service
        result = rag_service.answer_question(
            question=query.question,
            top_k=query.top_k,
            category_filter=query.category_filter,
            provider=query.provider,
        )

        db.add(
            AuditLog(
                actor_user_id=current_user.id,
                event_type="KNOWLEDGE_BASE_QUERIED",
                target_type="KNOWLEDGE_BASE",
                target_id="FTS5",
                result="SUCCESS" if result.get("has_evidence") else "NO_EVIDENCE",
                after_values=json.dumps({
                    "provider_used": result.get("provider_used"),
                    "has_evidence": result.get("has_evidence"),
                    "source_count": len(result.get("sources", [])),
                    "knowledge_updated": result.get("knowledge_updated", False),
                }),
            )
        )
        if result.get("knowledge_updated"):
            db.add(
                AuditLog(
                    actor_user_id=current_user.id,
                    event_type="KNOWLEDGE_AUTO_UPDATED",
                    target_type="KNOWLEDGE_BASE",
                    target_id="FTS5",
                    result="SUCCESS",
                    after_values=json.dumps({
                        "query": query.question,
                        "online_sources": result.get("online_sources", []),
                    }),
                )
            )
        db.commit()

        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error executing general RAG query: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Knowledge base query error: {str(e)}",
        )


@app.get("/rag/updates")
def get_knowledge_updates(
    limit: int = 20,
    current_user: User = Depends(get_current_user),
):
    """Retrieve history of automatic and manual knowledge base updates and rollbacks."""
    if current_user.role.upper() not in {"REPORTER", "ANALYST", "ADMIN"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Authenticated access is required to view knowledge update history.",
        )
    try:
        from rag_service import rag_service
        return {
            "stats": rag_service.retriever.get_stats(),
            "updates": rag_service.retriever.get_update_history(limit=limit),
        }
    except Exception as e:
        logger.error(f"Error retrieving RAG updates: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not retrieve update history: {str(e)}",
        )


@app.post("/incidents/{incident_id}/rag/query/stream")
def query_incident_rag_stream(
    incident_id: int,
    query: RAGQueryRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    incident = get_accessible_incident(incident_id, current_user, db)
    if current_user.role.upper() not in {"REPORTER", "ANALYST", "ADMIN"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Authenticated access is required to query the knowledge base.",
        )

    incident_summary = (
        f"Incident: {incident.incident_code} - {incident.title}\n"
        f"Classification: {incident.incident_type} | Severity: {incident.severity_level} ({incident.severity_score}/20)\n"
        f"Description: {incident.original_description[:400]}"
    )

    def event_stream():
        import time
        from rag_service import rag_service
        yield f"data: {json.dumps({'stage': 'INITIALIZING_ANALYSIS', 'label': '[*] INITIALIZING ANALYSIS'})}\n\n"
        time.sleep(0.04)
        yield f"data: {json.dumps({'stage': 'COLLECTING_CONTEXT', 'label': '[*] COLLECTING INCIDENT CONTEXT'})}\n\n"
        time.sleep(0.04)
        yield f"data: {json.dumps({'stage': 'RETRIEVING_KNOWLEDGE', 'label': '[*] RETRIEVING RELEVANT KNOWLEDGE'})}\n\n"

        result = rag_service.answer_question(
            question=query.question,
            top_k=query.top_k,
            category_filter=query.category_filter,
            provider=query.provider,
            incident_context=incident_summary,
        )

        yield f"data: {json.dumps({'stage': 'GENERATING_ASSESSMENT', 'label': '[*] GENERATING ASSESSMENT'})}\n\n"
        time.sleep(0.04)

        answer = result.get("answer", "")
        chunk_size = 48
        for i in range(0, len(answer), chunk_size):
            yield f"data: {json.dumps({'token': answer[i : i + chunk_size], 'done': False})}\n\n"
            time.sleep(0.015)

        yield f"data: {json.dumps({'done': True, 'result': result})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/rag/query/stream")
def query_knowledge_base_stream(
    query: RAGQueryRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if current_user.role.upper() not in {"REPORTER", "ANALYST", "ADMIN"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Authenticated access is required to query the knowledge base.",
        )

    def event_stream():
        import time
        from rag_service import rag_service
        yield f"data: {json.dumps({'stage': 'INITIALIZING_ANALYSIS', 'label': '[*] INITIALIZING ANALYSIS'})}\n\n"
        time.sleep(0.04)
        yield f"data: {json.dumps({'stage': 'RETRIEVING_KNOWLEDGE', 'label': '[*] RETRIEVING RELEVANT KNOWLEDGE'})}\n\n"

        result = rag_service.answer_question(
            question=query.question,
            top_k=query.top_k,
            category_filter=query.category_filter,
            provider=query.provider,
        )

        yield f"data: {json.dumps({'stage': 'GENERATING_ASSESSMENT', 'label': '[*] GENERATING ASSESSMENT'})}\n\n"
        time.sleep(0.04)

        answer = result.get("answer", "")
        chunk_size = 48
        for i in range(0, len(answer), chunk_size):
            yield f"data: {json.dumps({'token': answer[i : i + chunk_size], 'done': False})}\n\n"
            time.sleep(0.015)

        yield f"data: {json.dumps({'done': True, 'result': result})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/rag/documents")
def list_knowledge_documents(
    current_user: User = Depends(get_current_user),
):
    try:
        from rag_service import rag_service
        with rag_service.retriever._get_connection() as con:
            cur = con.execute("""
                SELECT doc_id, title, source_url, publisher, category, publication_date, chunk_count
                FROM indexed_documents
                ORDER BY title ASC;
            """)
            docs = [
                {
                    "doc_id": row[0],
                    "title": row[1],
                    "source_url": row[2],
                    "publisher": row[3],
                    "category": row[4],
                    "publication_date": row[5],
                    "chunk_count": row[6],
                }
                for row in cur.fetchall()
            ]
        return docs
    except Exception as e:
        logger.error(f"Error fetching knowledge documents: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to fetch knowledge documents.",
        )


@app.get("/rag/documents/{doc_id}")
def get_knowledge_document(
    doc_id: str,
    current_user: User = Depends(get_current_user),
):
    try:
        from rag_service import rag_service
        with rag_service.retriever._get_connection() as con:
            cur = con.execute("""
                SELECT doc_id, title, source_url, publisher, category, publication_date, raw_sha256, chunk_count
                FROM indexed_documents
                WHERE doc_id = ?;
            """, (doc_id,))
            row = cur.fetchone()
            if not row:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge document not found.")

            cur = con.execute("""
                SELECT chunk_id, chunk_index, heading, content, char_count
                FROM chunks
                WHERE doc_id = ?
                ORDER BY chunk_index ASC;
            """, (doc_id,))
            chunks = [
                {
                    "chunk_id": crow[0],
                    "chunk_index": crow[1],
                    "heading": crow[2],
                    "content": crow[3],
                    "char_count": crow[4],
                }
                for crow in cur.fetchall()
            ]

        return {
            "doc_id": row[0],
            "title": row[1],
            "source_url": row[2],
            "publisher": row[3],
            "category": row[4],
            "publication_date": row[5],
            "raw_sha256": row[6],
            "chunk_count": row[7],
            "chunks": chunks,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching knowledge document {doc_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to fetch knowledge document.",
        )


@app.get("/diagnostic/rag")
def diagnostic_rag(
    current_user: User = Depends(get_current_user),
):
    if current_user.role.upper() not in {"ANALYST", "ADMIN"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Analyst or administrator access is required.",
        )

    try:
        from rag_service import rag_service
        stats = rag_service.retriever.get_stats()
        ollama_status = rag_service.ollama.check_status()
        return {
            "knowledge_base": stats,
            "ollama": ollama_status,
            "gemini": {
                "available": rag_service.gemini.is_available(),
                "primary_model": rag_service.gemini.primary_model,
                "backup_model": rag_service.gemini.backup_model,
            },
        }
    except Exception as e:
        logger.error(f"Error getting RAG diagnostics: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to fetch knowledge base diagnostics.",
        )


# --------------------------------------------------
# RESPONSE ACTIONS
# --------------------------------------------------

@app.get(
    "/incidents/{incident_id}/actions",
    response_model=list[ResponseActionResponse],
)
def list_response_actions(
    incident_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    incident = get_accessible_incident(incident_id, current_user, db)

    return db.scalars(
        select(ResponseAction)
        .where(ResponseAction.incident_id == incident.id)
        .order_by(ResponseAction.id.asc())
    ).all()


@app.patch(
    "/incidents/{incident_id}/actions/{action_id}/approval",
    response_model=ResponseActionResponse,
)
def update_response_action_approval(
    incident_id: int,
    action_id: int,
    payload: ResponseActionApprovalUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    incident = get_accessible_incident(incident_id, current_user, db)
    check_can_update_status(current_user)

    action = db.scalar(
        select(ResponseAction).where(
            ResponseAction.id == action_id,
            ResponseAction.incident_id == incident.id,
        )
    )

    if action is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Response action not found.",
        )

    if action.approval_status != "PENDING":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Only pending actions can be approved or rejected.",
        )

    before_values = {
        "approval_status": action.approval_status,
        "reviewed_by": action.reviewed_by,
    }

    action.approval_status = payload.approval_status
    action.reviewed_by = current_user.id

    db.add(
        AuditLog(
            actor_user_id=current_user.id,
            event_type="RESPONSE_ACTION_REVIEWED",
            target_type="RESPONSE_ACTION",
            target_id=str(action.id),
            result="SUCCESS",
            before_values=json.dumps(before_values),
            after_values=json.dumps({
                "approval_status": action.approval_status,
                "reviewed_by": action.reviewed_by,
                "incident_id": incident.id,
            }),
        )
    )

    db.commit()
    db.refresh(action)
    return action


@app.patch(
    "/incidents/{incident_id}/actions/{action_id}/completion",
    response_model=ResponseActionResponse,
)
def update_response_action_completion(
    incident_id: int,
    action_id: int,
    payload: ResponseActionCompletionUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    incident = get_accessible_incident(incident_id, current_user, db)
    check_can_update_status(current_user)

    action = db.scalar(
        select(ResponseAction).where(
            ResponseAction.id == action_id,
            ResponseAction.incident_id == incident.id,
        )
    )

    if action is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Response action not found.",
        )

    if action.approval_status != "APPROVED":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Only approved actions can have their completion status updated.",
        )

    before_status = action.completion_status
    action.completion_status = payload.completion_status

    db.add(
        AuditLog(
            actor_user_id=current_user.id,
            event_type="RESPONSE_ACTION_COMPLETION_UPDATED",
            target_type="RESPONSE_ACTION",
            target_id=str(action.id),
            result="SUCCESS",
            before_values=json.dumps({
                "completion_status": before_status,
            }),
            after_values=json.dumps({
                "completion_status": action.completion_status,
                "incident_id": incident.id,
            }),
        )
    )

    db.commit()
    db.refresh(action)
    return action




# --------------------------------------------------
# ADMIN AUDIT LOGS
# --------------------------------------------------

@app.get(
    "/admin/audit-logs",
    response_model=list[AuditLogResponse],
)
def get_audit_logs(
    limit: int = Query(default=100, ge=1, le=200),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    require_admin(current_user)

    return db.scalars(
        select(AuditLog)
        .order_by(AuditLog.created_at.desc(), AuditLog.id.desc())
        .limit(limit)
    ).all()
