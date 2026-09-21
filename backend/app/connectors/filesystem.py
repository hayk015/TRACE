import os
import hashlib
from pathlib import Path
from typing import List, Dict
from datetime import datetime
from app.connectors.base import DocumentConnector, DocumentMetadata, ChangeEvent, ChangeType

class FileSystemConnector(DocumentConnector):
    SUPPORTED_EXTENSIONS = {'.pdf', '.docx', '.doc', '.txt', '.html'}

    def __init__(self, watch_dirs: List[Path]):
        self.watch_dirs = [Path(d) for d in watch_dirs]
        self.state_file = Path("filesystem_state.json")
        # In a real app, this state would be loaded from JSON or DB
        self._last_known_state: Dict[str, DocumentMetadata] = {}

    def _compute_hash(self, file_path: Path) -> str:
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()

    def _get_file_metadata(self, file_path: Path) -> DocumentMetadata:
        stat = file_path.stat()
        file_hash = self._compute_hash(file_path)
        return DocumentMetadata(
            id=str(file_path.absolute()),
            title=file_path.stem,
            filename=file_path.name,
            file_path=str(file_path.absolute()),
            file_hash=file_hash,
            created_at=datetime.fromtimestamp(stat.st_ctime),
            updated_at=datetime.fromtimestamp(stat.st_mtime)
        )

    def list_documents(self, path: Path) -> List[DocumentMetadata]:
        docs = []
        for root, _, files in os.walk(path):
            for file in files:
                file_path = Path(root) / file
                if file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                    docs.append(self._get_file_metadata(file_path))
        return docs

    def get_document(self, doc_id: str) -> bytes:
        with open(doc_id, "rb") as f:
            return f.read()

    def get_metadata(self, doc_id: str) -> DocumentMetadata:
        return self._get_file_metadata(Path(doc_id))

    def get_version(self, doc_id: str) -> str:
        return self._compute_hash(Path(doc_id))

    def detect_changes(self, since: datetime) -> List[ChangeEvent]:
        current_state: Dict[str, DocumentMetadata] = {}
        for directory in self.watch_dirs:
            if directory.exists():
                docs = self.list_documents(directory)
                for doc in docs:
                    current_state[doc.id] = doc

        changes: List[ChangeEvent] = []
        
        # Check for created and modified
        for doc_id, current_meta in current_state.items():
            if doc_id not in self._last_known_state:
                changes.append(ChangeEvent(
                    doc_id=doc_id, change_type=ChangeType.CREATED,
                    timestamp=datetime.utcnow(), metadata=current_meta
                ))
            else:
                last_meta = self._last_known_state[doc_id]
                if current_meta.file_hash != last_meta.file_hash:
                    changes.append(ChangeEvent(
                        doc_id=doc_id, change_type=ChangeType.MODIFIED,
                        timestamp=datetime.utcnow(), metadata=current_meta
                    ))

        # Check for deleted
        for doc_id, last_meta in self._last_known_state.items():
            if doc_id not in current_state:
                changes.append(ChangeEvent(
                    doc_id=doc_id, change_type=ChangeType.DELETED,
                    timestamp=datetime.utcnow(), metadata=last_meta
                ))

        self._last_known_state = current_state
        return changes
