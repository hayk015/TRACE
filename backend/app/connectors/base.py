from abc import ABC, abstractmethod
from typing import List
from pathlib import Path
from pydantic import BaseModel
from datetime import datetime
from enum import Enum

class ChangeType(str, Enum):
    CREATED = "CREATED"
    MODIFIED = "MODIFIED"
    DELETED = "DELETED"

class DocumentMetadata(BaseModel):
    id: str
    title: str
    filename: str
    file_path: str
    file_hash: str
    created_at: datetime
    updated_at: datetime

class ChangeEvent(BaseModel):
    doc_id: str
    change_type: ChangeType
    timestamp: datetime
    metadata: DocumentMetadata | None = None

class DocumentConnector(ABC):
    @abstractmethod
    def list_documents(self, path: Path) -> List[DocumentMetadata]:
        pass

    @abstractmethod
    def get_document(self, doc_id: str) -> bytes:
        pass

    @abstractmethod
    def get_metadata(self, doc_id: str) -> DocumentMetadata:
        pass

    @abstractmethod
    def get_version(self, doc_id: str) -> str:
        pass

    @abstractmethod
    def detect_changes(self, since: datetime) -> List[ChangeEvent]:
        pass
