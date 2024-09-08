from typing import List, Dict, TypedDict

class RetrievalOptions(TypedDict, total=False):
    top_k: int
    similarity_threshold: float
    filters: Dict[str, str]

class Request(TypedDict):
    query: str
    options: RetrievalOptions

class Metadata(TypedDict):
    document_id: str
    file_name: str
    file_type: str
    page_number: int
    document_date: str
    retrieved_at: str
    source: str
    author: str

class Chunk(TypedDict):
    content: str
    score: float
    score_type: str
    metadata: Metadata

class Response(TypedDict):
    chunks: List[Chunk]

class RetrievalMetadata(TypedDict):
    retrieval_id: str
    store_id: str
    request: Request
    response: Response
