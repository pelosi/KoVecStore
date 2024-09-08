from typing import TypedDict, List, Literal

class StoreMetadata(TypedDict):
    store_id: str
    merged_store_ids: List[str]
    chunked_document_ids: List[str]
    embedding_model_name: str | None
    store_name: Literal["faiss"]
    store_status: Literal["pending", "completed", "failed", "missing", "orphaned"] 
    is_locally_stored: bool
    error_message: str | None
    started_at: str
    finished_at: str | None
    stored_at: str | None
    retrieval_ids: List[str]